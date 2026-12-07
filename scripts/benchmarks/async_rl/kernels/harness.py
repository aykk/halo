"""the kernel swarm's harness: parity on cpu through triton's interpreter, then parity and timing against vllm
0.32.0's stock kernels on one gpu. SWARM.md has the candidate contract and the rules.

usage, from this directory:
  python harness.py selftest [--device cpu|cuda]
  python harness.py check [--candidates STEM,STEM] [--target moe_decode|vocab_pass] [--out check.json]
  python harness.py bench --candidates STEM,STEM [--m 8,30,32,64] [--configs first|all] [--seed N] [--out r.json]

check runs on cpu at small shapes with TRITON_INTERPRET=1 and needs no gpu; it also runs every breaker case in cases/.
bench needs a cuda gpu and vllm 0.32.0 (the stock server image): it times stock twice per batch size and runs each
candidate in its own process under a time limit, streaming one "ROW <json>" line per result. launch_round.py starts it
on hf jobs and is not for the swarm's agents. examples run only when named.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
from inputs import moe_inputs, moe_weights, vocab_inputs
from reference import moe_decode_ref, moe_decode_stock_roundings, murmur3_uniform32, vocab_pass_ref
from shapes import (
    CPU_MOE,
    CPU_VOCAB,
    H200_HBM_BYTES_PER_S,
    MAX_CONFIGS,
    MAX_M,
    PRIMARY_M,
    MoeShape,
    moe_shape,
    vocab_shape,
)

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates"
CASES = HERE / "cases"
TARGETS = ("moe_decode", "vocab_pass")
MOE_KEYS = ("x", "w13", "w2", "topk_weights", "topk_ids")
VOCAB_KEYS = ("logits", "idx_mapping", "temperature", "seed", "pos")
# screening thresholds: a candidate's error against fp32 truth within these factors of stock's, or under the floor
MOE_REL_L2_FACTOR, MOE_REL_L2_FLOOR = 1.25, 1e-3
MOE_MAX_FACTOR, MOE_MAX_FLOOR = 2.0, 4e-3
LOGPROB_ATOL = 2e-5
# cpu only: the interpreter's transcendental functions may move a near-tie; on gpu every id must equal stock's
TIE_RTOL = 1e-5
CANDIDATE_TIMEOUT_S = 600


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("selftest", "check", "bench", "bench-one"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--candidates", default="", help="comma-separated file stems; empty runs every contender")
    parser.add_argument("--target", default="", choices=("", *TARGETS))
    parser.add_argument("--m", default="8,30,32,64", help="comma-separated decode batch sizes for bench")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--configs", default="first", choices=("first", "all"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("ROUND_SEED", "0")))
    parser.add_argument("--timeout", type=int, default=CANDIDATE_TIMEOUT_S, help="seconds per candidate process")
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
    if target == "moe_decode":
        return {"w13": inputs["w13"], "w2": inputs["w2"]}
    return {"vocab": inputs["logits"].shape[1]}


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
    if not torch.is_tensor(out) or tuple(out.shape) != (shape.m, shape.k) or out.dtype != torch.bfloat16:
        got = (tuple(out.shape), out.dtype) if torch.is_tensor(out) else type(out)
        return {"pass": False, "reason": f"output must be bf16 [{shape.m}, {shape.k}], got {got}"}
    if not torch.isfinite(out.float()).all():
        return {"pass": False, "reason": "non-finite output"}
    rel_l2, max_rel = moe_errors(out, ref)
    limit_l2 = max(MOE_REL_L2_FACTOR * base[0], MOE_REL_L2_FLOOR)
    limit_max = max(MOE_MAX_FACTOR * base[1], MOE_MAX_FLOOR)
    ok = rel_l2 <= limit_l2 and max_rel <= limit_max
    reason = "" if ok else f"rel_l2 {rel_l2:.2e} (limit {limit_l2:.2e}), max_rel {max_rel:.2e} (limit {limit_max:.2e})"
    verdict = {"pass": ok, "reason": reason, "rel_l2": rel_l2, "max_rel": max_rel, "stock_rel_l2": base[0]}
    if stock is not None:
        verdict["vs_stock_max_rel"] = ((out.float() - stock.float()).abs().max() / stock.float().abs().max()).item()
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
    return {"ref": vocab_pass_ref(*(inputs[k] for k in VOCAB_KEYS))}


def judge(target: str, out, inputs: dict, truth: dict, stock=None) -> dict:
    if target == "moe_decode":
        x, w13, w2 = inputs["x"], inputs["w13"], inputs["w2"]
        shape = MoeShape(
            m=x.shape[0], k=x.shape[1], n=w2.shape[2], experts=w13.shape[0], top_k=inputs["topk_ids"].shape[1]
        )
        return moe_verdict(out, truth["ref"], truth["base"], shape, stock)
    return vocab_verdict(out, inputs, truth["ref"], stock)


def evaluate(entry: dict, config: dict, sets: list[dict]) -> dict:
    """parity on every input set. sets sharing a weights object share one prepare(), as the server reuses its state
    across decode steps; a set with new weights (a push) gets a fresh prepare(). each set runs twice, and both runs must
    agree bit for bit and leave the inputs untouched."""
    target, module = entry["target"], entry["module"]
    hook = getattr(module, "prepare", None)
    states: dict[int, object] = {}
    worst: dict = {"pass": True}
    for item in sets:
        inputs = item["inputs"]
        key = id(inputs["w13"]) if target == "moe_decode" else inputs["logits"].shape[1]
        before = snapshot(inputs)
        if key not in states:
            states[key] = hook(prepare_view(target, inputs)) if hook else None
        out = clone_out(module.run(inputs, states[key], **config))
        verdict = judge(target, out, inputs, item["truth"], item.get("stock"))
        again = clone_out(module.run(inputs, states[key], **config))
        if verdict["pass"] and not outputs_equal(out, again):
            verdict = {"pass": False, "reason": "two runs on the same inputs differ"}
        if verdict["pass"] and not unchanged(inputs, before):
            verdict = {"pass": False, "reason": "the candidate wrote into its inputs or prepare() view"}
        verdict["set"] = item["label"]
        if not verdict["pass"]:
            return verdict
        for metric in ("rel_l2", "max_rel", "logprob_err", "vs_stock_max_rel"):
            if metric in verdict:
                worst[metric] = max(worst.get(metric, 0.0), verdict[metric])
        worst["stock_rel_l2"] = max(worst.get("stock_rel_l2", 0.0), verdict.get("stock_rel_l2", 0.0))
    return worst


def cpu_sets(target: str) -> list[dict]:
    sets = []
    if target == "moe_decode":
        for index, shape in enumerate(CPU_MOE):
            weights = moe_weights(shape, seed=100 + index, device="cpu")
            for step, routing in enumerate(("trained", "trained", "concentrated", "tail")):
                inputs = moe_inputs(shape, seed=10 * index + step, weights=weights, routing=routing)
                sets.append({"label": f"{shape} {routing}#{step}", "inputs": inputs})
            pushed = moe_inputs(shape, seed=10 * index + 9, weights=moe_weights(shape, 200 + index, "cpu"))
            sets.append({"label": f"{shape} after a push", "inputs": pushed})
    else:
        for index, shape in enumerate(CPU_VOCAB):
            for step in range(2):
                inputs = vocab_inputs(shape, seed=20 + 10 * index + step, greedy=step == 1)
                sets.append({"label": f"{shape} #{step}", "inputs": inputs})
    cases, errors = load_cases(target, "cpu")
    sets += [{"label": label, "inputs": inputs} for label, inputs in cases]
    for item in sets:
        item["truth"] = reference_for(target, item["inputs"])
    return sets, errors


def cpu_check(entries: list[dict]) -> list[dict]:
    rows, sets = [], {}
    for entry in entries:
        common = {"candidate": entry["candidate"], "file": entry["file"], "sha256": entry.get("sha256")}
        if "error" in entry:
            rows.append(common | {"pass": False, "reason": entry["error"]})
            continue
        target = entry["target"]
        if target not in sets:
            sets[target], errors = cpu_sets(target)
            rows += errors
        for config in entry["configs"]:
            row = common | {"target": target, "config": config, "n_configs": len(entry["configs"])}
            try:
                row |= evaluate(entry, config, sets[target])
            except Exception:
                row |= {"pass": False, "reason": "raised: " + traceback.format_exc(limit=4)}
            rows.append(row)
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


def gpu_sets(target: str, m: int, tp: int, seed: int, stock) -> list[dict]:
    """two input sets on one weights object (a step and the next), a third after a push; stock's outputs on each."""
    if target == "moe_decode":
        shape = moe_shape(m, tp)
        weights = moe_weights(shape, seed + 31 * m, "cuda")
        pushed = moe_weights(shape, seed + 31 * m + 1, "cuda")
        made = [moe_inputs(shape, seed + 1000 + m, "cuda", weights), moe_inputs(shape, seed + 2000 + m, "cuda", weights),
                moe_inputs(shape, seed + 3000 + m, "cuda", pushed)]  # fmt: skip
        sets = [{"label": f"m={m} step", "inputs": made[0]}, {"label": f"m={m} next step", "inputs": made[1]},
                {"label": f"m={m} after a push", "inputs": made[2]}]  # fmt: skip
        for item in sets:
            item["stock"] = stock.stock_moe(*(item["inputs"][k] for k in MOE_KEYS))
    else:
        shape = vocab_shape(m)
        sets = [
            {"label": f"m={m} #{i}", "inputs": vocab_inputs(shape, seed + 4000 + 10 * m + i, "cuda")} for i in range(2)
        ]
        for item in sets:
            item["stock"] = stock.stock_vocab(*(item["inputs"][k] for k in VOCAB_KEYS))
    for item in sets:
        item["truth"] = reference_for(target, item["inputs"])
        if target == "moe_decode":
            item["truth"]["base"] = moe_errors(item["stock"], item["truth"]["ref"])
    return sets


def moved_bytes(target: str, inputs: dict) -> int:
    """the fewest bytes the work must read and write: each hit expert's weights once and the activations, or one read
    of the logits. a hot replay can beat this against hbm when the data sits in l2."""
    if target == "moe_decode":
        experts = torch.unique(inputs["topk_ids"]).numel()
        e, two_n, k = inputs["w13"].shape
        return experts * (two_n * k + k * inputs["w2"].shape[2]) * 2 + 2 * inputs["x"].numel() * 2
    return inputs["logits"].numel() * 4


def graph_replay_ok(module, config, state, first: dict, second: dict) -> bool:
    """capture run() on buffers holding one step, refill the buffers with the next step, replay, and compare with an
    eager run on the next step: a kernel that froze host-side values or data-dependent shapes into the graph fails."""
    buffers = dict(first)
    for key in ("x", "topk_weights", "topk_ids"):
        buffers[key] = first[key].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        module.run(buffers, state, **config)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module.run(buffers, state, **config)
    for key in ("x", "topk_weights", "topk_ids"):
        buffers[key].copy_(second[key])
    graph.replay()
    torch.cuda.synchronize()
    replayed = captured.clone()
    return torch.equal(replayed, module.run(second, state, **config))


def bench_one(stem: str, batch_sizes: list[int], tp: int, seed: int, configs_mode: str) -> None:
    """one candidate in this process: parity on every set and the cases, then timing; one ROW line per result."""
    stock = importlib.import_module("stock")
    stock.enter_vllm_config()
    entry = load_candidates([stem], "")[0]
    if "error" in entry:
        emit({"candidate": stem, "pass": False, "reason": entry["error"]})
        return
    target = entry["target"]
    configs = entry["configs"][:1] if configs_mode == "first" else entry["configs"]
    loaded, errors = load_cases(target, "cuda")
    for row in errors:
        emit(row)
    cases = [{"label": label, "inputs": inputs} for label, inputs in loaded]
    for item in cases:
        item["truth"] = reference_for(target, item["inputs"])
        keys = MOE_KEYS if target == "moe_decode" else VOCAB_KEYS
        item["stock"] = (stock.stock_moe if target == "moe_decode" else stock.stock_vocab)(
            *(item["inputs"][k] for k in keys)
        )
        if target == "moe_decode":
            item["truth"]["base"] = moe_errors(item["stock"], item["truth"]["ref"])
    for m in batch_sizes:
        sets = gpu_sets(target, m, tp, seed, stock)
        for config in configs:
            row = {"candidate": entry["candidate"], "stem": stem, "target": target, "config": config, "m": m}
            try:
                verdict = evaluate(entry, config, sets + (cases if m == batch_sizes[0] else []))
                row |= verdict
                if verdict["pass"]:
                    row |= timing(entry, config, sets)
            except Exception:
                row |= {"pass": False, "reason": "raised: " + traceback.format_exc(limit=4)}
            emit(row)
        del sets
        torch.cuda.empty_cache()


def timing(entry: dict, config: dict, sets: list[dict]) -> dict:
    target, module = entry["target"], entry["module"]
    inputs = sets[0]["inputs"]
    hook = getattr(module, "prepare", None)
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated()
    start = time.perf_counter()
    state = hook(prepare_view(target, inputs)) if hook else None
    torch.cuda.synchronize()
    result = {
        "prepare_ms": 1000 * (time.perf_counter() - start),
        "prepare_bytes": torch.cuda.memory_allocated() - before_bytes,
    }
    moe = target == "moe_decode"
    result |= timed(lambda: module.run(inputs, state, **config), graph=moe)
    if moe and result.get("us_graph") is None:
        return result | {"pass": False, "reason": "the server replays decode as cuda graphs; capture failed"}
    if moe and not graph_replay_ok(module, config, state, inputs, sets[1]["inputs"]):
        return result | {"pass": False, "reason": "a graph replay on refilled buffers differs from an eager run"}
    primary = result["us_graph"] if moe else result["us_flush"]
    result["us_primary"] = primary
    result["pct_hbm"] = 100 * moved_bytes(target, inputs) / (primary * 1e-6) / H200_HBM_BYTES_PER_S
    return result


def stock_timing(target: str, m: int, tp: int, seed: int, stock) -> dict:
    inputs = gpu_sets(target, m, tp, seed, stock)[0]["inputs"]
    if target == "moe_decode":
        result = timed(lambda: stock.stock_moe(*(inputs[k] for k in MOE_KEYS)), graph=True)
        result["us_primary"] = result["us_graph"]
        result["experts_hit"] = torch.unique(inputs["topk_ids"]).numel()
    else:
        result = timed(lambda: stock.stock_vocab(*(inputs[k] for k in VOCAB_KEYS)), graph=False)
        result["us_primary"] = result["us_flush"]
    result["pct_hbm"] = 100 * moved_bytes(target, inputs) / (result["us_primary"] * 1e-6) / H200_HBM_BYTES_PER_S
    return result


def emit(row: dict) -> None:
    print("ROW " + json.dumps(row, default=str), flush=True)


def gpu_bench(entries: list[dict], args: argparse.Namespace) -> list[dict]:
    """stock timed before and after the candidates at every batch size (its spread is the noise the cut must clear);
    each candidate in its own process under args.timeout, so one hang or crash costs one candidate, not the round."""
    stock = importlib.import_module("stock")
    stock.enter_vllm_config()
    batch_sizes = [int(m) for m in args.m.split(",") if m]
    targets = sorted({e["target"] for e in entries if "error" not in e})
    rows = [{"candidate": e["stem"], "pass": False, "reason": e["error"]} for e in entries if "error" in e]
    for row in rows:
        emit(row)
    controls = {(t, m): [stock_timing(t, m, args.tp, args.seed, stock)] for t in targets for m in batch_sizes}
    for entry in entries:
        if "error" in entry:
            continue
        command = [sys.executable, str(HERE / "harness.py"), "bench-one", "--candidates", entry["stem"], "--m", args.m,
                   "--tp", str(args.tp), "--seed", str(args.seed), "--configs", args.configs]  # fmt: skip
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout, cwd=HERE)
            found = [json.loads(line[4:]) for line in done.stdout.splitlines() if line.startswith("ROW ")]
            if done.returncode != 0 and not found:
                found = [
                    {
                        "candidate": entry["stem"],
                        "pass": False,
                        "reason": f"exit {done.returncode}: {done.stderr[-600:]}",
                    }
                ]
        except subprocess.TimeoutExpired:
            found = [{"candidate": entry["stem"], "pass": False, "reason": f"timed out after {args.timeout} s"}]
        for row in found:
            control = controls.get((row.get("target"), row.get("m")))
            if control and row.get("us_primary"):
                row["speedup_first_control"] = control[0]["us_primary"] / row["us_primary"]
            emit(row)
            rows.append(row)
    means = {}
    for (target, m), runs in controls.items():
        runs.append(stock_timing(target, m, args.tp, args.seed, stock))
        first, second = runs[0]["us_primary"], runs[1]["us_primary"]
        means[(target, m)] = (first + second) / 2
        row = {"candidate": "stock", "target": target, "m": m, "pass": True, "us_primary": means[(target, m)],
               "stock_spread": abs(first - second) / means[(target, m)], "runs": runs}  # fmt: skip
        emit(row)
        rows.append(row)
    for row in rows:
        mean = means.get((row.get("target"), row.get("m")))
        if mean and row.get("us_primary") and row.get("candidate") != "stock":
            row["speedup"] = mean / row["us_primary"]
    return rows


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
    if device == "cuda":
        stock = importlib.import_module("stock")
        stock.enter_vllm_config()
        stock_out = stock.stock_moe(*args)
        stock_l2, _ = moe_errors(stock_out, ref)
        if stock_l2 > 2e-2:
            failures.append(f"stock fused_experts against the fp32 reference: rel_l2 {stock_l2:.2e}")
        apart = ((stock_out.float() - stand_in.float()).abs().max() / stock_out.float().abs().max()).item()
        print(f"selftest: stock against the cpu stand-in, max rel {apart:.2e}; against fp32, rel_l2 {stock_l2:.2e}")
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
    if args.command == "check" or (args.command == "selftest" and args.device == "cpu"):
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
    entries = load_candidates(stems, args.target)
    if not entries:
        raise SystemExit("no candidate matched")
    if args.command == "check":
        rows = cpu_check(entries)
    else:
        if not stems:
            raise SystemExit("bench needs --candidates: a paid round runs only what was named")
        rows = gpu_bench(entries, args)
        rows.sort(key=lambda row: (row.get("target", ""), row.get("m", 0) not in PRIMARY_M, row.get("m", 0)))
    print_rows(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    raise SystemExit(0 if all(row.get("pass") for row in rows) else 1)


if __name__ == "__main__":
    main()
