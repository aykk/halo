"""the kernel swarm's harness: parity on cpu through triton's interpreter, then parity and timing against vllm
0.32.0's stock kernels on one gpu. SWARM.md has the candidate contract and the rules.

usage, from this directory:
  python harness.py selftest [--device cpu|cuda]
  python harness.py check [--candidates STEM,STEM] [--target moe_decode|vocab_pass|dense_decode|dense_mlp] [--out f]
  python harness.py bench --candidates STEM,STEM [--m 8,30,32,64] [--configs first|all] [--seed N] [--out r.json]
  python harness.py tune-stock [--m 8,30,32,64] [--out stock_tuned.json]
  python harness.py roofline [--device cpu|cuda] [--m 8,30,32,64]

check runs on cpu at small shapes with TRITON_INTERPRET=1 and needs no gpu; it also runs every breaker case in cases/,
then compiles every kernel launch it saw for sm_90 in a process without the interpreter, since the interpreter never
type-checks a kernel.
bench needs a cuda gpu and vllm 0.32.0 (the stock server image): it times stock (with its default tiles and, when
stock_tuned.json exists, with tuned tiles) before and after the candidates, and runs each candidate in its own process
under a time limit, streaming one "ROW <json>" line per result as it lands. tune-stock searches stock's own tile table
for these shapes, the knob vllm reads from VLLM_TUNED_CONFIG_FOLDER. launch_round.py starts rounds on hf jobs and is not
for the swarm's agents. examples run only when named.
"""

import argparse
import ast
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import torch
from inputs import (
    dense_inputs,
    dense_mlp_inputs,
    dense_mlp_weights,
    dense_weights,
    moe_inputs,
    moe_weights,
    vocab_inputs,
)
from reference import (
    dense_mlp_ref,
    dense_mlp_stock_roundings,
    dense_ref,
    dense_stock_roundings,
    moe_decode_ref,
    moe_decode_stock_roundings,
    murmur3_uniform32,
    vocab_pass_ref,
)
from shapes import (
    CPU_DENSE,
    CPU_DENSE_MLP,
    CPU_MOE,
    CPU_VOCAB,
    H200_HBM_BYTES_PER_S,
    MAX_CONFIGS,
    MAX_M,
    PRIMARY_M,
    MoeShape,
    dense_mlp_shape,
    dense_shapes,
    hbm_bytes_per_s,
    moe_shape,
    vocab_shape,
)

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates"
CASES = HERE / "cases"
TARGETS = ("moe_decode", "vocab_pass", "dense_decode", "dense_mlp")
MOE_KEYS = ("x", "w13", "w2", "topk_weights", "topk_ids")
VOCAB_KEYS = ("logits", "idx_mapping", "temperature", "seed", "pos")
DENSE_KEYS = ("x", "w")
DENSE_MLP_KEYS = ("x", "w13", "w2")
KEYS = {"moe_decode": MOE_KEYS, "vocab_pass": VOCAB_KEYS, "dense_decode": DENSE_KEYS, "dense_mlp": DENSE_MLP_KEYS}
# the targets whose weights a step reads, which prepare() may view and a push rewrites in place; they replay as graphs
WEIGHT_KEYS = {"moe_decode": ("w13", "w2"), "dense_decode": ("w",), "dense_mlp": ("w13", "w2")}
# screening thresholds: a candidate's error against fp32 truth within these factors of stock's, or under the floor
MOE_REL_L2_FACTOR, MOE_REL_L2_FLOOR = 1.25, 1e-3
MOE_MAX_FACTOR, MOE_MAX_FLOOR = 2.0, 4e-3
LOGPROB_ATOL = 2e-5
# cpu only: the interpreter's transcendental functions may move a near-tie; on gpu every id must equal stock's
TIE_RTOL = 1e-5
CANDIDATE_TIMEOUT_S = 600
# prepare() may keep this much beyond the weights it views: 5% of the expert weights, or 16 mb for the vocab pass
STATE_CAP_FRACTION, VOCAB_STATE_CAP = 0.05, 16 * 2**20
STOCK_TUNED = HERE / "stock_tuned.json"
# the dense targets' weights per shape cycle through this many bytes of copies when timed, several times the h200's l2
COLD_BYTES = 256 * 2**20
COLD_TARGETS = ("dense_decode", "dense_mlp")
# sm_90's largest dynamic shared memory a block can take (227 kb)
SM90_SHARED_BYTES = 232448
TORCH_TO_TRITON = {"torch.float32": "fp32", "torch.bfloat16": "bf16", "torch.float16": "fp16", "torch.float64": "fp64",
                   "torch.int64": "i64", "torch.int32": "i32", "torch.int16": "i16", "torch.int8": "i8",
                   "torch.uint8": "u8", "torch.bool": "i1"}  # fmt: skip
# reasons that mean the candidate crashed rather than failed a judgement
CRASH_PREFIXES = ("raised:", "timed out", "exit ", "unparsable", "import failed", "sm_90 compile check did not")
LAUNCHES: list[dict] = []
RECORDING: dict = {}
# on gpu, whether each triton launch of the current run() call carried launch_pdl (watch_pdl_launches)
PDL_LAUNCHES: list[bool] = []


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "command", choices=("selftest", "check", "bench", "bench-one", "tune-stock", "compile-check", "roofline")
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--candidates", default="", help="comma-separated file stems; empty runs every contender")
    parser.add_argument("--target", default="", choices=("", *TARGETS))
    parser.add_argument("--m", default="8,30,32,64", help="comma-separated decode batch sizes for bench")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--configs", default="first", choices=("first", "all"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("ROUND_SEED", "0")))
    parser.add_argument("--timeout", type=int, default=CANDIDATE_TIMEOUT_S, help="seconds per candidate process")
    parser.add_argument("--controls", default="", help="comma-separated stems of controls, which must fail")
    parser.add_argument("--launches", default="", help="compile-check: the launches json that check recorded")
    parser.add_argument(
        "--config-index",
        type=int,
        default=None,
        help="check: only this config of each candidate (rows keep the real config_index and n_configs), so one "
        "candidate's configs can be checked in separate processes and their rows merged",
    )
    parser.add_argument("--out", default="")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_candidates(stems: list[str], target: str) -> list[dict]:
    """the selected files, chosen by stem before any of them is imported; with no selection, every file that is not
    private (_) or an example. a file that hides configs in triton.autotune or exceeds MAX_CONFIGS is refused."""
    if stems:
        paths = [CANDIDATES / f"{stem}.py" for stem in stems]
    else:
        paths = [p for p in sorted(CANDIDATES.glob("*.py")) if not p.name.startswith(("_", "example_"))]
    loaded = []
    for path in paths:
        entry = {"file": path.name, "stem": path.stem, "candidate": path.stem}
        if not path.exists():
            loaded.append(entry | {"error": "no such candidate file"})
            continue
        entry["sha256"] = sha256(path)
        if "autotune" in path.read_text(encoding="utf-8"):
            loaded.append(
                entry | {"error": "triton.autotune hides configs from the round's budget; list them in CONFIGS"}
            )
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"candidate_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception:
            loaded.append(entry | {"error": "import failed: " + traceback.format_exc(limit=3)})
            continue
        configs = list(getattr(module, "CONFIGS", [{}])) or [{}]
        problem = ""
        if [a for a in ("TARGET", "NAME", "run") if not hasattr(module, a)] or module.TARGET not in TARGETS:
            problem = f"contract: needs TARGET in {TARGETS}, NAME and run"
        elif len(configs) > MAX_CONFIGS or not all(isinstance(c, dict) for c in configs):
            problem = f"CONFIGS must be at most {MAX_CONFIGS} dicts"
        if problem:
            loaded.append(entry | {"error": problem})
            continue
        if target and target != module.TARGET:
            continue
        entry |= {"module": module, "candidate": module.NAME, "target": module.TARGET, "configs": configs}
        loaded.append(entry)
    return loaded


def validate(target: str, inputs: dict) -> None:
    """the contract's inputs, so a breaker case cannot fail a correct kernel with inputs the server never sends."""
    if target == "moe_decode":
        x, w13, w2, weights, ids = (inputs[k] for k in MOE_KEYS)
        m, k = x.shape
        experts, two_n, n = w13.shape[0], w13.shape[1], w2.shape[2]
        assert x.dtype == w13.dtype == w2.dtype == torch.bfloat16, "x, w13 and w2 are bf16"
        assert 1 <= m <= MAX_M and w13.shape[2] == k and two_n == 2 * n and w2.shape[:2] == (experts, k), "shapes"
        assert weights.dtype == torch.float32 and ids.dtype == torch.int32 and weights.shape == ids.shape, "routing"
        assert ids.shape[0] == m and ((ids >= 0) & (ids < experts)).all(), "expert ids in range"
        assert all(row.unique().numel() == ids.shape[1] for row in ids), "a row's top-k experts are distinct"
        assert torch.isfinite(weights).all() and torch.isfinite(x.float()).all(), "finite inputs"
    elif target == "dense_decode":
        x, w = inputs["x"], inputs["w"]
        assert x.dtype == w.dtype == torch.bfloat16 and x.dim() == w.dim() == 2, "x and w are bf16 matrices"
        assert 1 <= x.shape[0] <= MAX_M and w.shape[1] == x.shape[1], "x [m, k], w [n, k]"
        assert torch.isfinite(x.float()).all() and torch.isfinite(w.float()).all(), "finite inputs"
    elif target == "dense_mlp":
        x, w13, w2 = (inputs[k] for k in DENSE_MLP_KEYS)
        assert x.dtype == w13.dtype == w2.dtype == torch.bfloat16, "x, w13 and w2 are bf16"
        m, k = x.shape
        assert 1 <= m <= MAX_M and w13.shape == (2 * w2.shape[1], k) and w2.shape[0] == k, "w13 [2n, k], w2 [k, n]"
        assert torch.isfinite(x.float()).all(), "finite inputs"
    else:
        logits, mapping, temperature, seed, pos = (inputs[k] for k in VOCAB_KEYS)
        assert logits.dtype == torch.float32 and logits.dim() == 2 and 1 <= logits.shape[0] <= MAX_M, "fp32 [m, v]"
        assert not torch.isnan(logits).any() and (logits < float("inf")).all(), "no nan or +inf logits"
        assert (logits > float("-inf")).any(dim=1).all(), "every row keeps a token"
        assert mapping.dtype == torch.int32 and mapping.shape == (logits.shape[0],), "idx_mapping int32 [m]"
        assert ((mapping >= 0) & (mapping < seed.shape[0])).all() and mapping.unique().numel() == mapping.numel()
        assert temperature.dtype == torch.float32 and seed.dtype == torch.int64 and temperature.shape == seed.shape
        assert (
            (temperature >= 0).all() and pos.dtype == torch.int64 and pos.shape == mapping.shape and (pos >= 0).all()
        )


def load_cases(target: str, device: str) -> tuple[list[tuple[str, dict]], list[dict]]:
    """breaker cases: each cases/<file>.py has TARGET, NAME and build(device) returning contract inputs, or a list of
    them. a case that breaks the contract is reported against itself and never run against a candidate."""
    cases, errors = [], []
    for path in sorted(CASES.glob("*.py")) if CASES.exists() else []:
        if path.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"case_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if getattr(module, "TARGET", None) != target:
                continue
            built = module.build(device)
            for index, inputs in enumerate(built if isinstance(built, list) else [built]):
                validate(target, inputs)
                cases.append((f"case:{module.NAME}#{index}", inputs))
        except Exception:
            errors.append({"candidate": f"case:{path.stem}", "target": target, "pass": False,
                           "reason": "invalid case: " + traceback.format_exc(limit=2)})  # fmt: skip
    return cases, errors


def snapshot(inputs: dict) -> dict:
    return {key: value.clone() for key, value in inputs.items() if torch.is_tensor(value)}


def unchanged(inputs: dict, before: dict) -> bool:
    return all(torch.equal(inputs[key], value) for key, value in before.items())


def prepare_view(target: str, inputs: dict) -> dict:
    """what prepare() may see: the weights or the vocabulary size, never the step's activations, routes or logits."""
    if target in WEIGHT_KEYS:
        return {key: inputs[key] for key in WEIGHT_KEYS[target]}
    return {"vocab": inputs["logits"].shape[1]}


def peek_constant(path: Path, name: str):
    """a module-level constant read from a candidate's source without running it."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(getattr(target, "id", "") == name for target in targets):
            return node.value.value if isinstance(node.value, ast.Constant) else None
    return None


def peek_target(path: Path) -> str | None:
    return peek_constant(path, "TARGET")


def state_extra_bytes(state, view: dict) -> int:
    """bytes of tensors prepare() keeps that do not share storage with the weights it viewed."""
    owned = {v.untyped_storage().data_ptr() for v in view.values() if torch.is_tensor(v)}
    seen, total, stack = set(), 0, [state]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if torch.is_tensor(item):
            if item.untyped_storage().data_ptr() not in owned:
                total += item.untyped_storage().nbytes()
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set)):
            stack.extend(item)
        elif hasattr(item, "__dict__") and not isinstance(item, type):
            stack.extend(vars(item).values())
    return total


def state_cap(target: str, view: dict) -> int:
    if target in WEIGHT_KEYS:
        return int(STATE_CAP_FRACTION * sum(view[key].nbytes for key in WEIGHT_KEYS[target]))
    return VOCAB_STATE_CAP


def clone_out(out):
    if isinstance(out, dict):
        return {key: value.clone() if torch.is_tensor(value) else value for key, value in out.items()}
    return out.clone() if torch.is_tensor(out) else out


def outputs_equal(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and all(torch.equal(a[k], b[k]) for k in ("sampled", "logprob", "rank"))
    return torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b)


def moe_errors(out, ref) -> tuple[float, float]:
    diff = out.float() - ref
    rel_l2 = (diff.norm() / ref.norm().clamp_min(1e-30)).item()
    max_rel = (diff.abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return rel_l2, max_rel


def moe_verdict(out, ref, base: tuple[float, float], shape: MoeShape, stock=None) -> dict:
    return tensor_verdict(out, ref, base, (shape.m, shape.k), stock)


def tensor_verdict(out, ref, base: tuple[float, float], want: tuple[int, int], stock=None) -> dict:
    """a bf16 output of shape want, its error against fp32 truth within the bands of stock's own (base)."""
    if not torch.is_tensor(out) or tuple(out.shape) != want or out.dtype != torch.bfloat16:
        got = (tuple(out.shape), out.dtype) if torch.is_tensor(out) else type(out)
        return {"pass": False, "reason": f"output must be bf16 {list(want)}, got {got}"}
    if not torch.isfinite(out.float()).all():
        return {"pass": False, "reason": "non-finite output"}
    rel_l2, max_rel = moe_errors(out, ref)
    limit_l2 = max(MOE_REL_L2_FACTOR * base[0], MOE_REL_L2_FLOOR)
    limit_max = max(MOE_MAX_FACTOR * base[1], MOE_MAX_FLOOR)
    ok = rel_l2 <= limit_l2 and max_rel <= limit_max
    reason = "" if ok else f"rel_l2 {rel_l2:.2e} (limit {limit_l2:.2e}), max_rel {max_rel:.2e} (limit {limit_max:.2e})"
    verdict = {"pass": ok, "reason": reason, "rel_l2": rel_l2, "max_rel": max_rel, "stock_rel_l2": base[0],
               "stock_max_rel": base[1]}  # fmt: skip
    if stock is not None:
        scale = stock.float().abs().max().clamp_min(1e-30)
        verdict["vs_stock_max_rel"] = ((out.float() - stock.float()).abs().max() / scale).item()
    return verdict


def vocab_verdict(out, inputs: dict, ref: dict, stock: dict | None = None) -> dict:
    """with stock (gpu): every sampled id and rank equal to stock's, every log-prob within LOGPROB_ATOL of stock's and
    of the fp64 truth. without stock (cpu): ids equal to the reference's but for near-ties, which are counted."""
    logits = inputs["logits"]
    rows = logits.shape[0]
    if not isinstance(out, dict) or not {"sampled", "logprob", "rank"} <= set(out):
        return {"pass": False, "reason": "output must be a dict with sampled, logprob and rank"}
    want = {"sampled": torch.int64, "logprob": torch.float32, "rank": torch.int64}
    for key, dtype in want.items():
        value = out[key]
        if not torch.is_tensor(value) or tuple(value.shape) != (rows,) or value.dtype != dtype:
            return {"pass": False, "reason": f"{key} must be {dtype} [{rows}]"}
    sampled = out["sampled"]
    if ((sampled < 0) | (sampled >= logits.shape[1])).any():
        return {"pass": False, "reason": "sampled id out of range"}
    truth = logits.double()
    expected = truth.gather(1, sampled.unsqueeze(1)).squeeze(1) - torch.logsumexp(truth, dim=-1)
    truth_err = (out["logprob"].double() - expected).abs().max().item()
    rank = (logits >= logits.gather(1, sampled.unsqueeze(1))).sum(dim=-1)
    verdict = {"logprob_err": truth_err}
    if stock is not None:
        id_bad = int((sampled != stock["sampled"]).sum())
        rank_bad = int((out["rank"] != stock["rank"]).sum())
        stock_err = (out["logprob"].double() - stock["logprob"].double()).abs().max().item()
        ok = id_bad == 0 and rank_bad == 0 and stock_err <= LOGPROB_ATOL and truth_err <= LOGPROB_ATOL
        reason = "" if ok else (f"{id_bad} ids and {rank_bad} ranks differ from stock; logprob err {stock_err:.2e} "
                                f"to stock, {truth_err:.2e} to truth (limit {LOGPROB_ATOL:.0e})")  # fmt: skip
        return verdict | {"pass": ok, "reason": reason, "logprob_err_stock": stock_err}
    scores = ref["scores"]
    best = scores.gather(1, ref["sampled"].unsqueeze(1)).squeeze(1)
    mine = scores.gather(1, sampled.unsqueeze(1)).squeeze(1)
    tie = (best - mine).abs() <= TIE_RTOL * (1 + best.abs())
    differs = sampled != ref["sampled"]
    wrong = int((differs & ~tie).sum())
    rank_bad = int((out["rank"] != rank).sum())
    ok = wrong == 0 and rank_bad == 0 and truth_err <= LOGPROB_ATOL
    reason = "" if ok else (f"{wrong} of {rows} ids differ from the reference's noise, {rank_bad} wrong ranks, "
                            f"logprob err {truth_err:.2e} (limit {LOGPROB_ATOL:.0e})")  # fmt: skip
    return verdict | {"pass": ok, "reason": reason, "near_ties": int((differs & tie).sum())}


def reference_for(target: str, inputs: dict) -> dict:
    """fp32 truth and stock's cpu-stand-in error for one input set."""
    if target == "moe_decode":
        args = [inputs[k] for k in MOE_KEYS]
        ref = moe_decode_ref(*args)
        return {"ref": ref, "base": moe_errors(moe_decode_stock_roundings(*args), ref)}
    if target == "dense_decode":
        ref = dense_ref(inputs["x"], inputs["w"])
        return {"ref": ref, "base": moe_errors(dense_stock_roundings(inputs["x"], inputs["w"]), ref)}
    if target == "dense_mlp":
        args = [inputs[k] for k in DENSE_MLP_KEYS]
        ref = dense_mlp_ref(*args)
        return {"ref": ref, "base": moe_errors(dense_mlp_stock_roundings(*args), ref)}
    return {"ref": vocab_pass_ref(*(inputs[k] for k in VOCAB_KEYS))}


def judge(target: str, out, inputs: dict, truth: dict, stock=None) -> dict:
    if target == "moe_decode":
        x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
        shape = MoeShape(
            m=x.shape[0], k=x.shape[1], n=w2.shape[2], experts=w13.shape[0], top_k=inputs["topk_ids"].shape[1]
        )
        return moe_verdict(out, truth["ref"], truth["base"], shape, stock)
    if target == "dense_decode":
        want = (inputs["x"].shape[0], inputs["w"].shape[0])
        return tensor_verdict(out, truth["ref"], truth["base"], want, stock)
    if target == "dense_mlp":
        return tensor_verdict(out, truth["ref"], truth["base"], tuple(inputs["x"].shape), stock)
    return vocab_verdict(out, inputs, truth["ref"], stock)


def evaluate(entry: dict, config: dict, sets: list[dict]) -> dict:
    """parity on every input set, built fresh for this candidate and config. sets sharing a weights tensor share one
    prepare(), as the server keeps its state across decode steps. a set with a "push" writes new weights into those same
    tensors in place first, as the server's weight sync does, and keeps the state: state computed from weight values
    goes stale and fails. a set with a "refill" writes the next step into an earlier set's buffers in place, as the
    server reuses its input buffers: anything kept per buffer goes stale and fails. each set runs twice; both runs must
    agree bit for bit and leave the inputs untouched."""
    target, module = entry["target"], entry["module"]
    hook = getattr(module, "prepare", None)
    states: dict[int, object] = {}
    worst: dict = {"pass": True}
    for item in sets:
        inputs = item["inputs"]
        for key, value in item.get("push", {}).items() | item.get("refill", {}).items():
            inputs[key].copy_(value)
        key = id(inputs[WEIGHT_KEYS[target][0]]) if target in WEIGHT_KEYS else inputs["logits"].shape[1]
        before = snapshot(inputs)
        if key not in states:
            view = prepare_view(target, inputs)
            states[key] = hook(dict(view)) if hook else None
            extra, cap = state_extra_bytes(states[key], view), state_cap(target, view)
            worst["state_bytes"] = max(worst.get("state_bytes", 0), extra)
            if extra > cap:
                return {"pass": False, "reason": f"prepare() keeps {extra} bytes beyond the weights (cap {cap})",
                        "set": item["label"]}  # fmt: skip
        PDL_LAUNCHES.clear()
        out = clone_out(module.run(dict(inputs), states[key], **config))
        verdict = judge(target, out, inputs, item["truth"], item.get("stock"))
        if verdict["pass"] and PDL_LAUNCHES and PDL_LAUNCHES[0]:
            verdict = {"pass": False, "reason": "run()'s first triton launch carries launch_pdl; in the server its "
                       "predecessor is a stock kernel, so only a call's later launches may (watch_pdl_launches)"}  # fmt: skip
        again = clone_out(module.run(dict(inputs), states[key], **config))
        if verdict["pass"] and not outputs_equal(out, again):
            verdict = {"pass": False, "reason": "two runs on the same inputs differ"}
        if verdict["pass"] and not unchanged(inputs, before):
            verdict = {"pass": False, "reason": "the candidate wrote into its inputs or prepare() view"}
        verdict["set"] = item["label"]
        if not verdict["pass"]:
            return verdict | {"state_bytes": worst.get("state_bytes", 0)}
        for metric in ("rel_l2", "max_rel", "logprob_err", "vs_stock_max_rel", "stock_rel_l2", "stock_max_rel"):
            if metric in verdict:
                worst[metric] = max(worst.get(metric, 0.0), verdict[metric])
    return worst


def cpu_sets(target: str) -> tuple[list[dict], list[dict]]:
    """fresh input sets for one candidate config, so nothing one candidate does can reach another's."""
    sets = []
    if target == "moe_decode":
        for index, shape in enumerate(CPU_MOE):
            weights = moe_weights(shape, seed=100 + index, device="cpu")
            first = moe_inputs(shape, seed=10 * index, weights=weights)
            sets.append({"label": f"{shape} trained#0", "inputs": first})
            for step, routing in ((1, "trained"), (2, "concentrated"), (3, "tail")):
                inputs = moe_inputs(shape, seed=10 * index + step, weights=weights, routing=routing)
                sets.append({"label": f"{shape} {routing}#{step}", "inputs": inputs})
            refill = {k: v for k, v in moe_inputs(shape, 10 * index + 8, weights=weights).items() if k not in weights}
            sets.append({"label": f"{shape} refilled buffers", "inputs": first, "refill": refill,
                         "truth_inputs": first | refill})  # fmt: skip
            pushed = moe_weights(shape, 200 + index, "cpu")
            after = moe_inputs(shape, seed=10 * index + 9, weights=weights)
            sets.append({"label": f"{shape} after an in-place push", "inputs": after, "push": pushed,
                         "truth_inputs": after | pushed})  # fmt: skip
    elif target in ("dense_decode", "dense_mlp"):
        shapes, make_weights, make_inputs = (
            (CPU_DENSE, dense_weights, dense_inputs)
            if target == "dense_decode"
            else (CPU_DENSE_MLP, dense_mlp_weights, dense_mlp_inputs)
        )
        for index, shape in enumerate(shapes):
            weights = make_weights(shape, 300 + index, "cpu")
            first = make_inputs(shape, 40 + 10 * index, "cpu", weights)
            sets.append({"label": f"{shape} step", "inputs": first})
            sets.append({"label": f"{shape} next step", "inputs": make_inputs(shape, 41 + 10 * index, "cpu", weights)})
            refill = {"x": make_inputs(shape, 42 + 10 * index, "cpu", weights)["x"]}
            sets.append({"label": f"{shape} refilled buffers", "inputs": first, "refill": refill,
                         "truth_inputs": first | refill})  # fmt: skip
            pushed = make_weights(shape, 400 + index, "cpu")
            after = make_inputs(shape, 43 + 10 * index, "cpu", weights)
            sets.append({"label": f"{shape} after an in-place push", "inputs": after, "push": pushed,
                         "truth_inputs": after | pushed})  # fmt: skip
    else:
        for index, shape in enumerate(CPU_VOCAB):
            first = vocab_inputs(shape, seed=20 + 10 * index)
            sets.append({"label": f"{shape} #0", "inputs": first})
            sets.append({"label": f"{shape} #1", "inputs": vocab_inputs(shape, seed=21 + 10 * index, greedy=True)})
            refill = vocab_inputs(shape, seed=22 + 10 * index, greedy=True)
            sets.append(
                {"label": f"{shape} refilled buffers", "inputs": first, "refill": refill, "truth_inputs": refill}
            )
    cases, errors = load_cases(target, "cpu")
    sets += [{"label": label, "inputs": inputs} for label, inputs in cases]
    for item in sets:
        item["truth"] = reference_for(target, item.get("truth_inputs", item["inputs"]))
    return sets, errors


def describe(value) -> dict:
    if torch.is_tensor(value):
        return {"tensor": str(value.dtype)}
    if isinstance(value, bool):
        return {"bool": value}
    if isinstance(value, int):
        return {"int": value}
    if isinstance(value, float):
        return {"float": value}
    if value is None:
        return {"none": True}
    language = importlib.import_module("triton.language")
    if isinstance(value, language.dtype):
        return {"tl_dtype": str(value)}
    return {"unsupported": repr(value)[:80]}


def record_launches() -> None:
    """under the interpreter, note every kernel launch (its function, argument kinds and options) for compile_check."""
    interpreter = importlib.import_module("triton.runtime.interpreter")
    original = interpreter.InterpretedFunction.run

    def run(self, *args, grid, warmup, **kwargs):
        if RECORDING:
            names = self.arg_names
            bound = dict(zip(names, args, strict=False)) | {k: v for k, v in kwargs.items() if k in names}
            options = {k: v for k, v in kwargs.items() if k in ("num_warps", "num_stages", "num_ctas")}
            LAUNCHES.append(RECORDING | {"file": inspect.getsourcefile(self.fn), "qualname": self.fn.__qualname__,
                                         "args": {k: describe(v) for k, v in bound.items()}, "options": options})  # fmt: skip
        return original(self, *args, grid=grid, warmup=warmup, **kwargs)

    interpreter.InterpretedFunction.run = run


def watch_pdl_launches() -> None:
    """note, per triton launch, whether it carries launch_pdl. a call's first launch may not: in the harness its
    predecessor is the candidate's own previous call, but in the server it is a stock kernel that never signals
    launch_dependents, so an overlap timed here would not happen there."""
    jit = importlib.import_module("triton.runtime.jit")
    original = jit.JITFunction.run

    def run(self, *args, **kwargs):
        PDL_LAUNCHES.append(bool(kwargs.get("launch_pdl")))
        return original(self, *args, **kwargs)

    jit.JITFunction.run = run


def compile_check(launches_path: str) -> None:
    """compile every distinct recorded launch for sm_90 (no gpu needed) and print, per candidate config, the first
    compile error or shared-memory overflow. runs in a process without TRITON_INTERPRET."""
    triton = importlib.import_module("triton")
    language = importlib.import_module("triton.language")
    target = importlib.import_module("triton.backends.compiler").GPUTarget("cuda", 90, 32)
    source = importlib.import_module("triton.compiler").ASTSource
    modules, verdicts, results = {}, {}, {}
    for launch in json.loads(Path(launches_path).read_text(encoding="utf-8")):
        key = json.dumps({k: launch[k] for k in ("file", "qualname", "args", "options")}, sort_keys=True)
        if key not in verdicts:
            try:
                if launch["file"] not in modules:
                    spec = importlib.util.spec_from_file_location(f"compiled_{len(modules)}", launch["file"])
                    modules[launch["file"]] = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(modules[launch["file"]])
                jit = getattr(modules[launch["file"]], launch["qualname"])
                signature, constexprs = {}, {}
                for param in jit.params:
                    kind = launch["args"].get(param.name) or (
                        describe(param.default) if param.has_default else {"none": True}
                    )
                    if "unsupported" in kind:
                        raise TypeError(f"argument {param.name} is {kind['unsupported']}, which the check cannot pass")
                    value = (getattr(language, kind["tl_dtype"]) if "tl_dtype" in kind else
                             next((v for k, v in kind.items() if k in ("bool", "int", "float")), None))  # fmt: skip
                    if param.is_constexpr or "none" in kind or "tl_dtype" in kind:
                        signature[param.name], constexprs[param.name] = "constexpr", value
                    elif "tensor" in kind:
                        signature[param.name] = "*" + TORCH_TO_TRITON[kind["tensor"]]
                    elif "bool" in kind:
                        signature[param.name] = "i1"
                    elif "int" in kind:
                        signature[param.name] = "i32" if -(2**31) <= value < 2**31 else "i64"
                    else:
                        signature[param.name] = "fp32"
                compiled = triton.compile(source(jit, signature, constexprs), target=target, options=launch["options"])
                shared = compiled.metadata.shared
                verdicts[key] = (
                    None
                    if shared <= SM90_SHARED_BYTES
                    else (
                        f"{launch['qualname']} needs {shared} bytes of shared memory (sm_90 allows {SM90_SHARED_BYTES})"
                    )
                )
            except Exception as error:
                verdicts[key] = f"{launch['qualname']}: {type(error).__name__}: {str(error).strip()[-500:]}"
        slot = f"{launch['stem']}#{launch['config_index']}"
        results.setdefault(slot, {"kernels": 0, "error": None})
        results[slot]["kernels"] += 1
        results[slot]["error"] = results[slot]["error"] or verdicts[key]
    print("COMPILE " + json.dumps(results), flush=True)


def cpu_check(entries: list[dict], only_index: int | None = None) -> list[dict]:
    record_launches()
    rows, reported = [], set()
    case_hashes = {p.name: sha256(p) for p in sorted(CASES.glob("[!_]*.py"))} if CASES.exists() else {}
    for entry in entries:
        common = {"candidate": entry["candidate"], "file": entry["file"], "sha256": entry.get("sha256"),
                  "cases_sha256": case_hashes}  # fmt: skip
        if "error" in entry:
            rows.append(common | {"pass": False, "reason": entry["error"]})
            continue
        target = entry["target"]
        if only_index is not None and not 0 <= only_index < len(entry["configs"]):
            print(f"{entry['stem']} has {len(entry['configs'])} configs; --config-index {only_index} checks none of them",
                  file=sys.stderr)  # fmt: skip
        for index, config in enumerate(entry["configs"]):
            if only_index is not None and index != only_index:
                continue
            row = common | {
                "target": target,
                "config": config,
                "config_index": index,
                "n_configs": len(entry["configs"]),
            }
            try:
                sets, errors = cpu_sets(target)
                if target not in reported:
                    rows += errors
                    reported.add(target)
                RECORDING.update(stem=entry["stem"], config_index=index)
                row |= evaluate(entry, config, sets)
            except Exception:
                row |= {"pass": False, "reason": "raised: " + traceback.format_exc(limit=4)}
            finally:
                RECORDING.clear()
            rows.append(row)
    return compiled_rows(rows)


def compiled_rows(rows: list[dict]) -> list[dict]:
    """run compile_check on what the interpreter saw, one process per candidate so one compiler crash or hang costs only
    that candidate, and fail every config whose kernels do not build for sm_90."""
    if not LAUNCHES:
        return rows
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    results, failures = {}, {}
    for stem in sorted({launch["stem"] for launch in LAUNCHES}):
        launches = Path(os.environ.get("TMPDIR", "/tmp")) / f"launches-{os.getpid()}-{stem}.json"
        launches.write_text(json.dumps([x for x in LAUNCHES if x["stem"] == stem]), encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, str(HERE / "harness.py"), "compile-check", "--launches", str(launches)],
                                  capture_output=True, text=True, env=env, cwd=HERE, timeout=900)  # fmt: skip
            found = [json.loads(line[8:]) for line in done.stdout.splitlines() if line.startswith("COMPILE ")]
            if found:
                results |= found[0]
            else:
                failures[stem] = f"sm_90 compile check did not finish: {done.stderr.strip()[-400:]}"
        except subprocess.TimeoutExpired:
            failures[stem] = "sm_90 compile check timed out after 900 s"
        finally:
            launches.unlink(missing_ok=True)
    for row in rows:
        stem = row.get("file", "")[:-3]
        if stem in failures and row.get("pass"):
            row |= {"pass": False, "reason": failures[stem]}
        result = results.get(f"{stem}#{row.get('config_index')}")
        if result:
            row["sm90_kernels"] = result["kernels"]
            if result["error"] and row.get("pass"):
                row |= {"pass": False, "reason": "sm_90 compile: " + result["error"]}
    return rows


def timed(fn, graph: bool) -> dict:
    testing = importlib.import_module("triton.testing")
    result = {"us_flush": 1000 * testing.do_bench(fn, warmup=10, rep=60, return_mode="median")}
    if graph:
        try:
            result["us_graph"] = 1000 * testing.do_bench_cudagraph(fn, rep=60, return_mode="median")
        except Exception as error:
            result |= {"us_graph": None, "graph_error": repr(error)[:300]}
    return result


def cold_graph_us(calls: list) -> float:
    """one graph replay of the calls in turn, per call: each call reads its own copy of the weights, and together they
    outgrow l2, as a step's layers do; a hot replay of one call would keep a dense weight in l2 and flatter it."""
    testing = importlib.import_module("triton.testing")
    return (
        1000
        * testing.do_bench_cudagraph(lambda: [call() for call in calls], rep=60, return_mode="median")
        / len(calls)
    )


def weight_copies(target: str, inputs: dict) -> list[dict]:
    """inputs and enough copies of their weights (fresh tensors, same values) to hold COLD_BYTES."""
    size = sum(inputs[key].nbytes for key in WEIGHT_KEYS[target])
    extra = max(1, math.ceil(COLD_BYTES / size)) - 1
    return [inputs] + [inputs | {key: inputs[key].clone() for key in WEIGHT_KEYS[target]} for _ in range(extra)]


def wall_time(fn, flush: bool, reps: int = 60) -> float:
    """median host wall clock of one eager call, launches included: the sampler runs eager after the graphed forward,
    so its launch latency is part of its cost and an event-timed queue would hide it. with flush, l2 is cleared before
    each call and the clearing is not timed."""
    scratch = torch.empty(64 * 2**20, dtype=torch.int32, device="cuda") if flush else None
    for _ in range(5):
        fn()
    samples = []
    for _ in range(reps):
        if scratch is not None:
            scratch.zero_()
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(1e6 * (time.perf_counter() - start))
    return sorted(samples)[len(samples) // 2]


def gpu_sets(target: str, m: int, tp: int, seed: int, stock) -> list[dict]:
    """a step and the next on one weights object, the step after that refilled into the first step's buffers, then a
    step after new weights are written into the same tensors in place; stock's outputs on each. built fresh for every
    candidate config."""
    if target == "moe_decode":
        shape = moe_shape(m, tp)
        weights = moe_weights(shape, seed + 31 * m, "cuda")
        pushed = moe_weights(shape, seed + 31 * m + 1, "cuda")
        first = moe_inputs(shape, seed + 1000 + m, "cuda", weights)
        refill = {k: v for k, v in moe_inputs(shape, seed + 2500 + m, "cuda", weights).items() if k not in weights}
        after = moe_inputs(shape, seed + 3000 + m, "cuda", weights)
        sets = [{"label": f"m={m} step", "inputs": first},
                {"label": f"m={m} next step", "inputs": moe_inputs(shape, seed + 2000 + m, "cuda", weights)},
                {"label": f"m={m} refilled buffers", "inputs": first, "refill": refill, "truth_inputs": first | refill},
                {"label": f"m={m} after an in-place push", "inputs": after, "push": pushed,
                 "truth_inputs": after | pushed}]  # fmt: skip
    elif target in ("dense_decode", "dense_mlp"):
        groups = dense_shapes(m, tp) if target == "dense_decode" else (dense_mlp_shape(m, tp),)
        make_weights, make_inputs = (
            (dense_weights, dense_inputs) if target == "dense_decode" else (dense_mlp_weights, dense_mlp_inputs)
        )
        sets = []
        for index, shape in enumerate(groups):
            base = seed + 31 * m + 97 * index
            weights, pushed = make_weights(shape, base, "cuda"), make_weights(shape, base + 1, "cuda")
            first = make_inputs(shape, base + 1000, "cuda", weights)
            refill = {"x": make_inputs(shape, base + 2500, "cuda", weights)["x"]}
            after = make_inputs(shape, base + 3000, "cuda", weights)
            name, count = getattr(shape, "name", "mlp"), shape.count
            group = [{"label": f"m={m} {name} step", "inputs": first},
                     {"label": f"m={m} {name} next step", "inputs": make_inputs(shape, base + 2000, "cuda", weights)},
                     {"label": f"m={m} {name} refilled buffers", "inputs": first, "refill": refill,
                      "truth_inputs": first | refill},
                     {"label": f"m={m} {name} after an in-place push", "inputs": after, "push": pushed,
                      "truth_inputs": after | pushed}]  # fmt: skip
            sets += [item | {"group": name, "count": count} for item in group]
    else:
        shape = vocab_shape(m)
        first = vocab_inputs(shape, seed + 4000 + 10 * m, "cuda")
        refill = vocab_inputs(shape, seed + 4002 + 10 * m, "cuda", greedy=True)
        sets = [{"label": f"m={m} #0", "inputs": first},
                {"label": f"m={m} #1", "inputs": vocab_inputs(shape, seed + 4001 + 10 * m, "cuda", greedy=True)},
                {"label": f"m={m} refilled buffers", "inputs": first, "refill": refill, "truth_inputs": refill}]  # fmt: skip
    for item in sets:
        item["stock"] = stock_call(target, stock, item.get("truth_inputs", item["inputs"]))
        item["truth"] = reference_for(target, item.get("truth_inputs", item["inputs"]))
        if target in WEIGHT_KEYS:
            item["truth"]["base"] = moe_errors(item["stock"], item["truth"]["ref"])
    return sets


def stock_call(target: str, stock, inputs: dict):
    """stock's output on one input set."""
    functions = {"moe_decode": stock.stock_moe, "vocab_pass": stock.stock_vocab, "dense_decode": stock.stock_dense,
                 "dense_mlp": stock.stock_dense_mlp}  # fmt: skip
    return functions[target](*(inputs[k] for k in KEYS[target]))


@functools.cache
def peak_hbm() -> float:
    """the hbm bytes per second pct_hbm divides by: KERNEL_HBM_BYTES_PER_S, else the vendor figure of the gpu this
    process runs on (shapes.hbm_bytes_per_s), else the h200's. printed once, so a round's log names it."""
    override = os.environ.get("KERNEL_HBM_BYTES_PER_S")
    if override:
        peak, source = float(override), "KERNEL_HBM_BYTES_PER_S"
    elif torch.cuda.is_available():
        source = torch.cuda.get_device_name()
        peak = hbm_bytes_per_s(source)
    else:
        peak, source = H200_HBM_BYTES_PER_S, "no gpu"
    print(f"pct_hbm against {peak:.3g} bytes/s ({source})", file=sys.stderr, flush=True)
    return peak


def moved_bytes(target: str, inputs: dict) -> int:
    """the fewest bytes the work must read and write: each hit expert's weights once and the activations, a dense
    weight once with its input and output, or one read of the logits. a hot replay can beat this against hbm when the
    data sits in l2."""
    if target == "moe_decode":
        experts = torch.unique(inputs["topk_ids"]).numel()
        e, two_n, k = inputs["w13"].shape
        return experts * (two_n * k + k * inputs["w2"].shape[2]) * 2 + 2 * inputs["x"].numel() * 2
    if target == "dense_decode":
        m, n = inputs["x"].shape[0], inputs["w"].shape[0]
        return (inputs["w"].numel() + inputs["x"].numel() + m * n) * 2
    if target == "dense_mlp":
        return (inputs["w13"].numel() + inputs["w2"].numel() + 2 * inputs["x"].numel()) * 2
    return inputs["logits"].numel() * 4


def graph_replay_verdict(target: str, module, config, state, first: dict, second: dict, pushed: dict, stock) -> dict:
    """capture run() on buffers holding one step, write new weights into the same weight tensors in place and the next
    step into the activation buffers, replay, and judge the replay against stock and fp32 truth for what the buffers
    now hold; then against an eager run on the same buffers. a kernel that froze host-side values, data-dependent
    shapes, per-buffer caches or weight-derived state into the graph fails."""
    activations = [key for key in KEYS[target] if key not in WEIGHT_KEYS[target]]
    buffers = dict(first)
    for key in activations:
        buffers[key] = first[key].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        module.run(dict(buffers), state, **config)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module.run(dict(buffers), state, **config)
    for key in WEIGHT_KEYS[target]:
        buffers[key].copy_(pushed[key])
    for key in activations:
        buffers[key].copy_(second[key])
    graph.replay()
    torch.cuda.synchronize()
    replayed = captured.clone()
    truth = reference_for(target, buffers)
    stock_out = stock_call(target, stock, buffers)
    truth["base"] = moe_errors(stock_out, truth["ref"])
    verdict = judge(target, replayed, buffers, truth, stock_out)
    if not verdict["pass"]:
        return {
            "pass": False,
            "reason": "a graph replayed after a push and refilled buffers is wrong: " + verdict["reason"],
        }
    if not torch.equal(replayed, module.run(dict(buffers), state, **config)):
        return {"pass": False, "reason": "a graph replay differs from an eager run on the same buffers"}
    return {"pass": True}


def bench_one(stem: str, batch_sizes: list[int], tp: int, seed: int, configs_mode: str) -> None:
    """one candidate in this process: parity on every set and the cases, then timing; one ROW line per result."""
    stock = importlib.import_module("stock")
    stock.enter_vllm_config()
    watch_pdl_launches()
    entry = load_candidates([stem], "")[0]
    if "error" in entry:
        emit({"candidate": stem, "stem": stem, "pass": False, "reason": entry["error"]})
        return
    target = entry["target"]
    configs = entry["configs"][:1] if configs_mode == "first" else entry["configs"]
    for m in batch_sizes:
        for config in configs:
            row = {"candidate": entry["candidate"], "stem": stem, "target": target, "config": config, "m": m}
            try:
                sets = gpu_sets(target, m, tp, seed, stock)
                if m == batch_sizes[0]:
                    sets += gpu_cases(target, stock)
                verdict = evaluate(entry, config, sets)
                row |= verdict
                if verdict["pass"]:
                    row |= timing(entry, config, gpu_sets(target, m, tp, seed, stock), stock)
            except Exception:
                row |= {"pass": False, "reason": "raised: " + traceback.format_exc(limit=4)}
            emit(row)
            torch.cuda.empty_cache()


def gpu_cases(target: str, stock) -> list[dict]:
    loaded, errors = load_cases(target, "cuda")
    for row in errors:
        emit(row)
    cases = [{"label": label, "inputs": inputs} for label, inputs in loaded]
    for item in cases:
        item["truth"] = reference_for(target, item["inputs"])
        item["stock"] = stock_call(target, stock, item["inputs"])
        if target in WEIGHT_KEYS:
            item["truth"]["base"] = moe_errors(item["stock"], item["truth"]["ref"])
    return cases


def timing(entry: dict, config: dict, sets: list[dict], stock) -> dict:
    """the server's cost of one decode step's calls: a graph replay for the weight targets (each group of sets one
    shape, weighted by how many of it a step runs, its graph replay judged after a push), host wall clock for the
    vocab pass. the dense targets' primary time cycles through copies of the weights larger than l2 (cold_graph_us),
    as the server's layers do; us_graph_hot keeps the one-weight replay."""
    target, module = entry["target"], entry["module"]
    hook = getattr(module, "prepare", None)
    if target not in WEIGHT_KEYS:
        inputs = sets[0]["inputs"]
        torch.cuda.synchronize()
        start = time.perf_counter()
        state = hook(prepare_view(target, inputs)) if hook else None
        torch.cuda.synchronize()
        result = {"prepare_ms": 1000 * (time.perf_counter() - start)}
        result["us_wall_hot"] = wall_time(lambda: module.run(dict(inputs), state, **config), flush=False)
        result["us_wall_flush"] = wall_time(lambda: module.run(dict(inputs), state, **config), flush=True)
        result["us_primary"] = result["us_wall_hot"]
        result["pct_hbm"] = 100 * moved_bytes(target, inputs) / (result["us_primary"] * 1e-6) / peak_hbm()
        return result
    groups: dict[str, list[dict]] = {}
    for item in sets:
        groups.setdefault(item.get("group", "all"), []).append(item)
    result, shapes, total_us, total_bytes, total_flush, total_hot = {"prepare_ms": 0.0}, {}, 0.0, 0, 0.0, 0.0
    for name, items in groups.items():
        inputs, count = items[0]["inputs"], items[0].get("count", 1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        state = hook(prepare_view(target, inputs)) if hook else None
        torch.cuda.synchronize()
        result["prepare_ms"] += 1000 * (time.perf_counter() - start)
        timed_group = timed(lambda inputs=inputs, state=state: module.run(dict(inputs), state, **config), graph=True)
        if timed_group.get("us_graph") is None:
            return result | timed_group | {"pass": False, "set": name,
                                           "reason": "the server replays decode as cuda graphs; capture failed"}  # fmt: skip
        replay = graph_replay_verdict(
            target, module, config, state, inputs, items[1]["inputs"], items[3]["push"], stock
        )
        if not replay["pass"]:
            return result | replay | {"set": name}
        primary = timed_group["us_graph"]
        if target in COLD_TARGETS:
            copies = weight_copies(target, inputs)
            states = [state] + [hook(prepare_view(target, copy)) if hook else None for copy in copies[1:]]
            primary = cold_graph_us([lambda copy=copy, st=st: module.run(dict(copy), st, **config)
                                     for copy, st in zip(copies, states, strict=True)])  # fmt: skip
            total_hot += count * timed_group["us_graph"]
        shapes[name] = round(primary, 3)
        total_us += count * primary
        total_flush += count * timed_group["us_flush"]
        total_bytes += count * moved_bytes(target, inputs)
    result |= {"us_graph": total_us, "us_flush": total_flush, "us_primary": total_us}
    if target in COLD_TARGETS:
        result["us_graph_hot"] = total_hot
    result["pct_hbm"] = 100 * total_bytes / (total_us * 1e-6) / peak_hbm()
    if len(shapes) > 1:
        result["us_by_shape"] = shapes
    return result


def stock_timing(target: str, m: int, tp: int, seed: int, stock, tuned: dict | None = None) -> dict:
    """stock at its default tiles, or with tuned tiles (the table vllm would read from VLLM_TUNED_CONFIG_FOLDER). tuned
    tiles must give an output inside default stock's own error band against fp32, or they raise."""
    if target == "moe_decode":
        shape = moe_shape(m, tp)
        inputs = moe_inputs(shape, seed + 1000 + m, "cuda", moe_weights(shape, seed + 31 * m, "cuda"))
        args = [inputs[k] for k in MOE_KEYS]

        def call():
            if tuned is None:
                return stock.stock_moe(*args)
            with stock.tiles(tuned):
                return stock.stock_moe(*args)

        parity = {}
        if tuned is not None:
            ref = moe_decode_ref(*args)
            verdict = moe_verdict(call(), ref, moe_errors(stock.stock_moe(*args), ref), shape)
            if not verdict["pass"]:
                raise RuntimeError(f"tuned tiles {tuned} fail parity with default stock: {verdict['reason']}")
            parity = {"rel_l2": verdict["rel_l2"], "stock_rel_l2": verdict["stock_rel_l2"]}
        result = timed(call, graph=True) | parity
        if result.get("us_graph") is None:
            raise RuntimeError(f"stock fused_experts did not capture: {result.get('graph_error')}")
        result["us_primary"] = result["us_graph"]
        result["experts_hit"] = torch.unique(inputs["topk_ids"]).numel()
    elif target in ("dense_decode", "dense_mlp"):
        groups = dense_shapes(m, tp) if target == "dense_decode" else (dense_mlp_shape(m, tp),)
        make_weights, make_inputs = (
            (dense_weights, dense_inputs) if target == "dense_decode" else (dense_mlp_weights, dense_mlp_inputs)
        )
        shapes, total_us, total_flush, total_bytes, total_hot = {}, 0.0, 0.0, 0, 0.0
        for index, shape in enumerate(groups):
            base = seed + 31 * m + 97 * index
            group_inputs = make_inputs(shape, base + 1000, "cuda", make_weights(shape, base, "cuda"))
            timed_group = timed(lambda group_inputs=group_inputs: stock_call(target, stock, group_inputs), graph=True)
            if timed_group.get("us_graph") is None:
                raise RuntimeError(f"stock {target} did not capture: {timed_group.get('graph_error')}")
            cold = cold_graph_us([lambda copy=copy: stock_call(target, stock, copy)
                                  for copy in weight_copies(target, group_inputs)])  # fmt: skip
            shapes[getattr(shape, "name", "mlp")] = round(cold, 3)
            total_hot += shape.count * timed_group["us_graph"]
            total_us += shape.count * cold
            total_flush += shape.count * timed_group["us_flush"]
            total_bytes += shape.count * moved_bytes(target, group_inputs)
        result = {"us_graph": total_us, "us_flush": total_flush, "us_primary": total_us, "us_graph_hot": total_hot,
                  "pct_hbm": 100 * total_bytes / (total_us * 1e-6) / peak_hbm()}  # fmt: skip
        if len(shapes) > 1:
            result["us_by_shape"] = shapes
        return result
    else:
        inputs = vocab_inputs(vocab_shape(m), seed + 4000 + 10 * m, "cuda")
        args = [inputs[k] for k in VOCAB_KEYS]
        result = {"us_wall_hot": wall_time(lambda: stock.stock_vocab(*args), flush=False),
                  "us_wall_flush": wall_time(lambda: stock.stock_vocab(*args), flush=True)}  # fmt: skip
        result["us_primary"] = result["us_wall_hot"]
    result["pct_hbm"] = 100 * moved_bytes(target, inputs) / (result["us_primary"] * 1e-6) / peak_hbm()
    return result


def roofline(batch_sizes: list[int], tp: int, device: str) -> None:
    """the measured read ceiling for each batch size's hit experts (roofline.py). on cpu it only proves the kernel
    reads every byte, at a small shape through the interpreter."""
    probe = importlib.import_module("roofline")
    if device == "cpu":
        inputs = moe_inputs(CPU_MOE[1], seed=5)
        ids = torch.unique(inputs["topk_ids"]).to(torch.int32)
        ok = all(probe.check(inputs["w13"], inputs["w2"], ids, config) for config in probe.SWEEP[:3])
        emit({"candidate": "roofline", "device": "cpu", "pass": ok, "reason": "" if ok else "sums differ from torch"})
        return
    testing = importlib.import_module("triton.testing")
    for m in batch_sizes:
        shape = moe_shape(m, tp)
        inputs = moe_inputs(shape, 1000 + m, "cuda", moe_weights(shape, 31 * m, "cuda"))
        ids = torch.unique(inputs["topk_ids"]).to(torch.int32)
        w13, w2 = inputs["w13"], inputs["w2"]
        moved = ids.numel() * (w13[0].numel() + w2[0].numel()) * 2
        scored = []
        for config in probe.SWEEP:
            try:
                if probe.check(w13, w2, ids, config):
                    step = functools.partial(probe.read_step, w13, w2, ids, config)
                    scored.append((1000 * testing.do_bench_cudagraph(step, rep=60, return_mode="median"), config))
            except Exception as error:
                emit({"candidate": "roofline", "m": m, "config": config, "pass": False, "reason": repr(error)[:200]})
        if not scored:
            emit({"candidate": "roofline", "m": m, "pass": False, "reason": "no config ran"})
            continue
        us, config = min(scored, key=lambda item: item[0])
        n13, n2 = ids.numel() * w13[0].numel(), ids.numel() * w2[0].numel()
        flat = functools.partial(probe.read_step, w13.reshape(1, -1)[:, :n13], w2.reshape(1, -1)[:, :n2],
                                 torch.zeros(1, dtype=torch.int32, device="cuda"), config)  # fmt: skip
        contiguous = 1000 * testing.do_bench_cudagraph(flat, rep=60, return_mode="median")
        emit({"candidate": "roofline", "target": "moe_decode", "m": m, "pass": True, "experts_hit": ids.numel(),
              "bytes": moved, "us_graph": us, "pct_hbm": 100 * moved / (us * 1e-6) / peak_hbm(),
              "contiguous_pct_hbm": 100 * moved / (contiguous * 1e-6) / peak_hbm(), "config": config})  # fmt: skip


def tuned_tiles(m: int) -> dict | None:
    if not STOCK_TUNED.exists():
        return None
    table = {int(k): v for k, v in json.loads(STOCK_TUNED.read_text(encoding="utf-8")).items()}
    return table[min(table, key=lambda key: abs(key - m))]


def tune_stock(batch_sizes: list[int], tp: int, out: str) -> None:
    """search stock's own tile table for these decode shapes, as vllm's benchmark_moe would: the best graph time per m
    among tiles whose output stays inside default stock's error band. the table is rewritten after every m, so a
    failure keeps what finished. it covers decode batch sizes only: a table shipped to a server needs prefill rows too,
    since vllm takes the nearest key."""
    stock = importlib.import_module("stock")
    stock.enter_vllm_config()
    grid = [{"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 1, "SPLIT_K": 1,
             "num_warps": w, "num_stages": s}
            for bm in (16, 32) for bn in (32, 64, 128) for bk in (64, 128, 256) for w in (4, 8) for s in (3, 4, 5)]  # fmt: skip
    best, path = {}, Path(out or STOCK_TUNED)
    for m in batch_sizes:
        default = stock_timing("moe_decode", m, tp, 0, stock)
        scored = []
        for tiles in grid:
            try:
                timing = stock_timing("moe_decode", m, tp, 0, stock, tiles)
                scored.append((timing["us_primary"], tiles, timing.get("rel_l2"), timing.get("stock_rel_l2")))
            except Exception as error:
                emit({"candidate": "tune-stock", "m": m, "tiles": tiles, "pass": False, "reason": repr(error)[:300]})
        if not scored:
            emit({"candidate": "tune-stock", "target": "moe_decode", "m": m, "pass": False, "reason": "no tiles ran"})
            continue
        time_us, tiles, rel_l2, stock_rel_l2 = min(scored, key=lambda item: item[0])
        best[str(m)] = tiles
        path.write_text(json.dumps(best, indent=1), encoding="utf-8")
        emit({"candidate": "tune-stock", "target": "moe_decode", "m": m, "pass": True, "us_default": default["us_primary"],
              "us_tuned": time_us, "tiles": tiles, "rel_l2": rel_l2, "stock_rel_l2": stock_rel_l2,
              "configs_ok": len(scored), "configs_tried": len(grid)})  # fmt: skip


def emit(row: dict) -> None:
    print("ROW " + json.dumps(row, default=str), flush=True)


def gpu_bench(stems: list[str], args: argparse.Namespace) -> list[dict]:
    """stock timed before and after the candidates at every batch size (default tiles, and tuned tiles when
    stock_tuned.json exists); the cut is against the best stock row. each candidate runs in its own process under
    args.timeout; its rows are emitted as they arrive, and a timeout or crash adds a failing row."""
    stock = importlib.import_module("stock")
    stock.enter_vllm_config()
    batch_sizes = [int(m) for m in args.m.split(",") if m]
    targets = {}
    for stem in stems:
        path = CANDIDATES / f"{stem}.py"
        targets[stem] = peek_target(path) if path.exists() else None
    controls: dict = {}

    def time_stock(target: str, m: int) -> None:
        runs = controls.setdefault((target, m), {"default": [], "tuned": []})
        runs["default"].append(stock_timing(target, m, args.tp, args.seed, stock))
        tiles = tuned_tiles(m) if target == "moe_decode" else None
        if tiles:
            try:
                runs["tuned"].append(stock_timing(target, m, args.tp, args.seed, stock, tiles) | {"tiles": tiles})
            except Exception as error:
                failed = {
                    "candidate": "stock-tuned",
                    "target": target,
                    "m": m,
                    "pass": False,
                    "reason": repr(error)[:300],
                }
                emit(failed)
                rows.append(failed)

    rows = []
    wanted = sorted({t for t in targets.values() if t in TARGETS})
    for target in wanted:
        for m in batch_sizes:
            time_stock(target, m)
    for stem in stems:
        if targets[stem] not in TARGETS:
            row = {"candidate": stem, "stem": stem, "pass": False, "reason": "no such file or no TARGET"}
            emit(row)
            rows.append(row)
            continue
        for row in run_child(stem, args, batch_sizes):
            runs = controls.get((row.get("target"), row.get("m")))
            if runs and row.get("us_primary"):
                row["speedup_first_control"] = runs["default"][0]["us_primary"] / row["us_primary"]
            emit(row)
            rows.append(row)
    best = {}
    for target in wanted:
        for m in batch_sizes:
            time_stock(target, m)
            runs = controls[(target, m)]
            for kind in ("default", "tuned"):
                if len(runs[kind]) == 2:
                    first, second = (r["us_primary"] for r in runs[kind])
                    mean = (first + second) / 2
                    best[(target, m)] = min(best.get((target, m), mean), mean)
                    row = {"candidate": f"stock-{kind}", "target": target, "m": m, "pass": True, "us_primary": mean,
                           "stock_spread": abs(first - second) / mean, "runs": runs[kind]}  # fmt: skip
                    emit(row)
                    rows.append(row)
    for row in rows:
        mean = best.get((row.get("target"), row.get("m")))
        if mean and row.get("us_primary") and not str(row.get("candidate", "")).startswith("stock-"):
            row["speedup"] = mean / row["us_primary"]
    controls = [c for c in args.controls.split(",") if c]
    expected = {c: peek_constant(CANDIDATES / f"{c}.py", "EXPECTED_FAILURE") for c in controls}
    raises = {c for c in controls if peek_constant(CANDIDATES / f"{c}.py", "EXPECTS_RAISE")}
    return invert_controls(rows, expected, raises)


def invert_controls(rows: list[dict], expected: dict[str, str | None], raises: set[str] = frozenset()) -> list[dict]:
    """a control is built to fail for one reason (its EXPECTED_FAILURE, a substring of the row's set and reason): such a
    row counts as a pass. a passing control, or one failing for another reason (a timeout, an import error), fails the
    round, since the check it exists to show did not fire. a crash (a traceback, a timeout, an exit) counts only for a
    control that sets EXPECTS_RAISE, as a traceback can quote any word. control rows carry no speedup."""
    for row in rows:
        stem = row.get("stem") if row.get("stem") in expected else row.get("candidate")
        if stem not in expected:
            continue
        row["control"] = True
        for key in ("speedup", "speedup_first_control"):
            row.pop(key, None)
        said = f"{row.get('set', '')} {row.get('reason', '')}"
        crashed = str(row.get("reason", "")).startswith(CRASH_PREFIXES)
        if row.get("pass"):
            row |= {"pass": False, "reason": "a control passed: the harness does not catch what it was built to show"}
        elif expected[stem] and expected[stem] in said and (not crashed or stem in raises):
            row |= {"pass": True, "reason": f"control failed as designed: {row.get('reason', '')}"}
        else:
            row |= {
                "pass": False,
                "reason": f"control failed for another reason than {expected[stem]!r}: {said[:300]}",
            }
    return rows


def run_child(stem: str, args: argparse.Namespace, batch_sizes: list[int]) -> list[dict]:
    """one candidate's bench-one process; rows are yielded as they arrive, and the deadline covers the whole process."""
    command = [sys.executable, str(HERE / "harness.py"), "bench-one", "--candidates", stem, "--m", args.m,
               "--tp", str(args.tp), "--seed", str(args.seed), "--configs", args.configs]  # fmt: skip
    errors = Path(os.environ.get("TMPDIR", "/tmp")) / f"bench-one-{stem}.err"
    with errors.open("w", encoding="utf-8") as stderr:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, text=True, cwd=HERE)
        lines: queue.Queue = queue.Queue()
        reader = threading.Thread(target=lambda: [lines.put(line) for line in child.stdout] + [lines.put(None)])
        reader.start()
        deadline, found, ended = time.monotonic() + args.timeout, [], False
        while not ended:
            try:
                line = lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                child.kill()
                found.append({"candidate": stem, "stem": stem, "pass": False,
                              "reason": f"timed out after {args.timeout} s with {len(found)} rows finished"})  # fmt: skip
                break
            if line is None:
                ended = True
            elif line.startswith("ROW "):
                try:
                    row = json.loads(line[4:])
                except json.JSONDecodeError:
                    row = {"candidate": stem, "stem": stem, "pass": False, "reason": f"unparsable row: {line[:200]}"}
                found.append(row)
                yield row
        child.wait()
    if found and found[-1].get("reason", "").startswith("timed out"):
        yield found[-1]
    elif child.returncode != 0:
        tail = errors.read_text(encoding="utf-8", errors="replace")[-600:]
        yield {"candidate": stem, "stem": stem, "pass": False, "reason": f"exit {child.returncode}: {tail}"}


def selftest(device: str) -> list[str]:
    triton_uniform = importlib.import_module("selftest_kernels").triton_uniform
    failures = []
    seeds = torch.tensor([0, 1, 2**40 + 7, 2**62 - 3, -5, -(2**62)], dtype=torch.int64, device=device)
    pos = torch.tensor([0, 17, 4095, 8191, 3, 9], dtype=torch.int64, device=device)
    vocab = 3000
    got = triton_uniform(seeds, pos, vocab)
    keys = torch.arange(vocab, dtype=torch.int64, device=device).unsqueeze(0)
    want = murmur3_uniform32(seeds.unsqueeze(1), pos.unsqueeze(1), keys)
    if not torch.equal(got, want):
        failures.append(f"murmur3 noise: torch port and triton differ in {int((got != want).sum())} of {got.numel()}")
    shape = CPU_MOE[1] if device == "cpu" else moe_shape(30)
    inputs = moe_inputs(shape, seed=3, device=device)
    args = [inputs[k] for k in MOE_KEYS]
    ref = moe_decode_ref(*args)
    slow = torch.zeros_like(ref, dtype=torch.float64)
    for row in range(shape.m):
        for slot in range(shape.top_k):
            expert = int(args[4][row, slot])
            h = args[1][expert].double() @ args[0][row].double()
            a = torch.nn.functional.gelu(h[: shape.n], approximate="tanh") * h[shape.n :]
            slow[row] += args[3][row, slot].double() * (args[2][expert].double() @ a)
    rel = ((ref.double() - slow).norm() / slow.norm()).item()
    if rel > 1e-5:
        failures.append(f"moe reference against a per-slot fp64 loop: rel {rel:.2e}")
    stand_in = moe_decode_stock_roundings(*args)
    rel_l2, _ = moe_errors(stand_in, ref)
    if not 1e-5 < rel_l2 < 2e-2:
        failures.append(f"bf16 roundings far from fp32 truth: rel_l2 {rel_l2:.2e}")
    dense_shape = CPU_DENSE[1] if device == "cpu" else dense_shapes(30)[0]
    dense_in = dense_inputs(dense_shape, seed=5, device=device)
    dense_slow = dense_in["x"].double() @ dense_in["w"].double().t()
    dense_truth = dense_ref(dense_in["x"], dense_in["w"])
    mlp_shape = CPU_DENSE_MLP[1] if device == "cpu" else dense_mlp_shape(30)
    mlp_in = dense_mlp_inputs(mlp_shape, seed=6, device=device)
    x64, w13_64, w2_64 = (mlp_in[k].double() for k in DENSE_MLP_KEYS)
    h64 = x64 @ w13_64.t()
    mlp_slow = (
        torch.nn.functional.gelu(h64[:, : mlp_shape.n], approximate="tanh") * h64[:, mlp_shape.n :]
    ) @ w2_64.t()
    mlp_truth = dense_mlp_ref(*(mlp_in[k] for k in DENSE_MLP_KEYS))
    for label, truth, slow in (("dense", dense_truth, dense_slow), ("dense mlp", mlp_truth, mlp_slow)):
        rel = ((truth.double() - slow).norm() / slow.norm()).item()
        if rel > 1e-5:
            failures.append(f"{label} reference against fp64: rel {rel:.2e}")
    dense_stand_in = dense_stock_roundings(dense_in["x"], dense_in["w"])
    mlp_stand_in = dense_mlp_stock_roundings(*(mlp_in[k] for k in DENSE_MLP_KEYS))
    for label, stand, truth in (("dense", dense_stand_in, dense_truth), ("dense mlp", mlp_stand_in, mlp_truth)):
        rel_l2, _ = moe_errors(stand, truth)
        if not 1e-5 < rel_l2 < 2e-2:
            failures.append(f"{label} bf16 roundings far from fp32 truth: rel_l2 {rel_l2:.2e}")
    if device == "cuda":
        stock = importlib.import_module("stock")
        stock.enter_vllm_config()
        stock_out = stock.stock_moe(*args)
        stock_l2, _ = moe_errors(stock_out, ref)
        if stock_l2 > 2e-2:
            failures.append(f"stock fused_experts against the fp32 reference: rel_l2 {stock_l2:.2e}")
        apart = ((stock_out.float() - stand_in.float()).abs().max() / stock_out.float().abs().max()).item()
        print(f"selftest: stock against the cpu stand-in, max rel {apart:.2e}; against fp32, rel_l2 {stock_l2:.2e}")
        for label, out, stand, truth in (
            ("dense", stock.stock_dense(dense_in["x"], dense_in["w"]), dense_stand_in, dense_truth),
            ("dense mlp", stock.stock_dense_mlp(*(mlp_in[k] for k in DENSE_MLP_KEYS)), mlp_stand_in, mlp_truth),
        ):
            out_l2, _ = moe_errors(out, truth)
            gap = ((out.float() - stand.float()).abs().max() / out.float().abs().max()).item()
            print(
                f"selftest: stock {label} against the cpu stand-in, max rel {gap:.2e}; against fp32, rel_l2 {out_l2:.2e}"
            )
            if out_l2 > 2e-2:
                failures.append(f"stock {label} against the fp32 reference: rel_l2 {out_l2:.2e}")
        for greedy in (False, True):
            vocab_in = vocab_inputs(vocab_shape(30), seed=4 + greedy, device=device, greedy=greedy)
            vocab_ref = vocab_pass_ref(*(vocab_in[k] for k in VOCAB_KEYS))
            stock_vocab = stock.stock_vocab(*(vocab_in[k] for k in VOCAB_KEYS))
            verdict = vocab_verdict(stock_vocab, vocab_in, vocab_ref)
            if not verdict["pass"]:
                failures.append(f"stock sampler against the reference: {verdict['reason']}")
            elif verdict.get("near_ties"):
                print(f"selftest: stock and the torch reference split {verdict['near_ties']} near-ties")
    return failures


def print_rows(rows: list[dict]) -> None:
    for row in rows:
        status = "PASS" if row.get("pass") else "FAIL"
        parts = [status, str(row.get("candidate")), str(row.get("target", "")), json.dumps(row.get("config", {}))]
        if "m" in row:
            parts.append(f"m={row['m']}")
        for key in ("us_primary", "us_graph", "us_flush", "speedup", "pct_hbm", "stock_spread", "rel_l2",
                    "vs_stock_max_rel", "logprob_err", "near_ties", "prepare_ms"):  # fmt: skip
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value:
                parts.append(f"{key}={value:.4g}")
        if row.get("reason"):
            parts.append(f"[{row.get('set', '')}] " + str(row["reason"]).strip().splitlines()[-1][:300])
        print(" | ".join(parts))


def main() -> None:
    args = parse()
    if args.command == "check" or (args.command in ("selftest", "roofline") and args.device == "cpu"):
        if "triton" in sys.modules:
            raise SystemExit("triton was imported before TRITON_INTERPRET could be set")
        os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, str(HERE))
    stems = [stem.strip() for stem in args.candidates.split(",") if stem.strip()]
    if args.command == "selftest":
        failures = selftest(args.device)
        print("selftest " + ("passed" if not failures else "FAILED:\n  " + "\n  ".join(failures)))
        raise SystemExit(1 if failures else 0)
    if args.command == "bench-one":
        bench_one(stems[0], [int(m) for m in args.m.split(",") if m], args.tp, args.seed, args.configs)
        return
    if args.command == "tune-stock":
        tune_stock([int(m) for m in args.m.split(",") if m], args.tp, args.out)
        return
    if args.command == "compile-check":
        compile_check(args.launches)
        return
    if args.command == "roofline":
        roofline([int(m) for m in args.m.split(",") if m], args.tp, args.device)
        return
    if args.command == "bench":
        if not stems:
            raise SystemExit("bench needs --candidates: a paid round runs only what was named")
        rows = gpu_bench(stems + [c for c in args.controls.split(",") if c], args)
        rows.sort(key=lambda row: (row.get("target", ""), row.get("m", 0) not in PRIMARY_M, row.get("m", 0)))
        print_rows(rows)
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
        raise SystemExit(0 if all(row.get("pass") for row in rows) else 1)
    entries = load_candidates(stems, args.target)
    if not entries:
        raise SystemExit("no candidate matched")
    rows = cpu_check(entries, args.config_index)
    print_rows(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    raise SystemExit(0 if all(row.get("pass") for row in rows) else 1)


if __name__ == "__main__":
    main()
