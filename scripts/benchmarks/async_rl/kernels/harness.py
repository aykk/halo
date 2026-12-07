"""the kernel swarm's harness: parity on cpu through triton's interpreter, then parity and timing against vllm
0.32.0's stock kernels on one gpu. SWARM.md has the candidate contract and the rules.

usage, from this directory:
  python harness.py selftest [--device cpu|cuda]
  python harness.py check [--candidates NAME,NAME] [--target moe_decode|vocab_pass]
  python harness.py bench [--candidates NAME,NAME] [--target ...] [--m 30,32] [--tp 2] [--out results.json]

check runs on cpu at small shapes with TRITON_INTERPRET=1 and needs no gpu. bench needs a cuda gpu and vllm 0.32.0 (the
stock server image); launch_round.py starts it on hf jobs and is not for the swarm's agents.
"""

import argparse
import functools
import importlib
import importlib.util
import json
import math
import os
import sys
import traceback
from pathlib import Path

import torch
from inputs import moe_inputs, vocab_inputs
from reference import moe_decode_ref, moe_decode_stock_roundings, murmur3_uniform32, vocab_pass_ref
from shapes import CPU_MOE, CPU_VOCAB, H200_HBM_BYTES_PER_S, PRIMARY_M, SWEEP_M, moe_shape, vocab_shape

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates"
TARGETS = ("moe_decode", "vocab_pass")
# a candidate may be no less exact than stock: its error against fp32 within these factors of stock's, or the floor
MOE_REL_L2_FACTOR, MOE_REL_L2_FLOOR = 1.25, 1e-3
MOE_MAX_FACTOR, MOE_MAX_FLOOR = 2.0, 4e-3
LOGPROB_ATOL = 2e-5
TIE_RTOL = 1e-5


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("selftest", "check", "bench"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--candidates", default="", help="comma-separated file stems or NAMEs; empty runs all")
    parser.add_argument("--target", default="", choices=("", *TARGETS))
    parser.add_argument("--m", default="", help="comma-separated decode batch sizes for bench")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--out", default="")
    return parser.parse_args()


def load_candidates(names: set[str], target: str) -> list[dict]:
    loaded = []
    for path in sorted(CANDIDATES.glob("*.py")):
        if path.name.startswith("_"):
            continue
        entry = {"file": path.name, "stem": path.stem}
        try:
            spec = importlib.util.spec_from_file_location(f"candidate_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception:
            entry["error"] = "import failed: " + traceback.format_exc(limit=3)
            if not names or path.stem in names:
                loaded.append(entry)
            continue
        name = getattr(module, "NAME", path.stem)
        if names and path.stem not in names and name not in names:
            continue
        missing = [attr for attr in ("TARGET", "NAME", "run") if not hasattr(module, attr)]
        if missing or module.TARGET not in TARGETS:
            entry["error"] = f"contract: missing {missing} or TARGET not in {TARGETS}"
            loaded.append(entry)
            continue
        if target and target != module.TARGET:
            continue
        entry |= {"module": module, "name": name, "target": module.TARGET}
        entry["configs"] = list(getattr(module, "CONFIGS", [{}])) or [{}]
        entry["consumes"] = getattr(module, "CONSUMES", "logits")
        loaded.append(entry)
    return loaded


def fingerprint(inputs: dict) -> dict:
    return {
        key: (tuple(value.shape), float(value.double().sum()), float(value.double().abs().sum()))
        for key, value in inputs.items()
        if torch.is_tensor(value)
    }


def prepare(entry: dict, inputs: dict):
    hook = getattr(entry["module"], "prepare", None)
    return hook(inputs) if hook else None


def moe_errors(out, ref) -> tuple[float, float]:
    diff = out.float() - ref
    rel_l2 = (diff.norm() / ref.norm().clamp_min(1e-30)).item()
    max_rel = (diff.abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return rel_l2, max_rel


def moe_verdict(out, ref, base: tuple[float, float], shape) -> dict:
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
    return {"pass": ok, "reason": reason, "rel_l2": rel_l2, "max_rel": max_rel, "stock_rel_l2": base[0]}


def vocab_verdict(out, inputs: dict, ref: dict, stock: dict | None = None) -> dict:
    rows = inputs["logits"].shape[0]
    if not isinstance(out, dict) or not {"sampled", "logprob", "rank"} <= set(out):
        return {"pass": False, "reason": "output must be a dict with sampled, logprob and rank"}
    want = {"sampled": torch.int64, "logprob": torch.float32, "rank": torch.int64}
    for key, dtype in want.items():
        value = out[key]
        if not torch.is_tensor(value) or tuple(value.shape) != (rows,) or value.dtype != dtype:
            return {"pass": False, "reason": f"{key} must be {dtype} [{rows}]"}
    logits, temperature = inputs["logits"], inputs["temperature"]
    sampled = out["sampled"]
    if ((sampled < 0) | (sampled >= logits.shape[1])).any():
        return {"pass": False, "reason": "sampled id out of range"}
    scores = ref["scores"]
    best = scores.gather(1, ref["sampled"].unsqueeze(1)).squeeze(1)
    mine = scores.gather(1, sampled.unsqueeze(1)).squeeze(1)
    tie = (best - mine).abs() <= TIE_RTOL * (1 + best.abs())
    wrong = (sampled != ref["sampled"]) & ~tie
    if wrong.any():
        return {"pass": False, "reason": f"{int(wrong.sum())} of {rows} rows sampled another token than stock's noise"}
    processed = logits.double() / temperature.double().unsqueeze(1)
    expected = processed.gather(1, sampled.unsqueeze(1)).squeeze(1) - torch.logsumexp(processed, dim=-1)
    logprob_err = (out["logprob"].double() - expected).abs().max().item()
    rank = (logits >= logits.gather(1, sampled.unsqueeze(1))).sum(dim=-1)
    rank_bad = int((out["rank"] != rank).sum())
    ok = logprob_err <= LOGPROB_ATOL and rank_bad == 0
    reason = "" if ok else f"logprob err {logprob_err:.2e} (limit {LOGPROB_ATOL:.0e}), {rank_bad} wrong ranks"
    near_ties = int(((sampled != ref["sampled"]) & tie).sum())
    verdict = {"pass": ok, "reason": reason, "logprob_err": logprob_err, "near_ties": near_ties}
    if stock is not None and ok:
        same = (sampled == stock["sampled"]) | tie
        if not same.all():
            verdict |= {"pass": False, "reason": f"{int((~same).sum())} rows differ from the stock sampler"}
    return verdict


def run_candidate(entry: dict, inputs: dict, config: dict):
    state = prepare(entry, inputs)
    return entry["module"].run(inputs, state, **config), state


def cpu_check(entries: list[dict]) -> list[dict]:
    rows = []
    for entry in entries:
        if "error" in entry:
            rows.append({"candidate": entry["stem"], "pass": False, "reason": entry["error"]})
            continue
        for config in entry["configs"]:
            shapes = CPU_MOE if entry["target"] == "moe_decode" else CPU_VOCAB
            for index, shape in enumerate(shapes):
                row = {"candidate": entry["name"], "target": entry["target"], "config": config, "shape": str(shape)}
                try:
                    if entry["target"] == "moe_decode":
                        inputs = moe_inputs(shape, seed=10 + index)
                        args = [inputs[k] for k in ("x", "w13", "w2", "topk_weights", "topk_ids")]
                        ref = moe_decode_ref(*args)
                        base = moe_errors(moe_decode_stock_roundings(*args), ref)
                        before = fingerprint(inputs)
                        out, _ = run_candidate(entry, inputs, config)
                        row |= moe_verdict(out, ref, base, shape)
                        again, _ = run_candidate(entry, inputs, config)
                        row["deterministic"] = bool(torch.equal(out, again))
                    else:
                        inputs = vocab_inputs(shape, seed=20 + index)
                        ref = vocab_pass_ref(inputs["logits"], inputs["seed"], inputs["pos"], inputs["temperature"])
                        before = fingerprint(inputs)
                        out, _ = run_candidate(entry, inputs, config)
                        row |= vocab_verdict(out, inputs, ref)
                        again, _ = run_candidate(entry, inputs, config)
                        row["deterministic"] = all(torch.equal(out[k], again[k]) for k in ("sampled", "rank"))
                    if fingerprint(inputs) != before:
                        row |= {"pass": False, "reason": "the candidate wrote into its inputs"}
                except Exception:
                    row |= {"pass": False, "reason": "raised: " + traceback.format_exc(limit=4)}
                rows.append(row)
    return rows


def timed(fn) -> dict:
    testing = importlib.import_module("triton.testing")
    result = {"us_flush": 1000 * testing.do_bench(fn, warmup=10, rep=60, return_mode="median")}
    try:
        result["us_graph"] = 1000 * testing.do_bench_cudagraph(fn, rep=60, return_mode="median")
    except Exception as error:
        result |= {"us_graph": None, "graph_error": repr(error)[:300]}
    return result


def gpu_bench(entries: list[dict], batch_sizes: list[int], tp: int) -> list[dict]:
    stock = importlib.import_module("stock")
    rows = []
    targets = {entry.get("target") for entry in entries if "error" not in entry}
    for entry in entries:
        if "error" in entry:
            rows.append({"candidate": entry["stem"], "pass": False, "reason": entry["error"]})
    for m in batch_sizes:
        if "moe_decode" in targets:
            shape = moe_shape(m, tp)
            inputs = moe_inputs(shape, seed=1000 + m, device="cuda")
            args = [inputs[k] for k in ("x", "w13", "w2", "topk_weights", "topk_ids")]
            ref = moe_decode_ref(*args)
            base = moe_errors(stock.stock_moe(*args), ref)
            experts = torch.unique(inputs["topk_ids"]).numel()
            moved = experts * 3 * shape.n * shape.k * 2 + 2 * shape.m * shape.k * 2
            stock_time = timed(functools.partial(stock.stock_moe, *args))
            rows.append(_timing_row("stock-fused-moe", "moe_decode", {}, m, stock_time, stock_time, moved,
                                    H200_HBM_BYTES_PER_S, {"pass": True, "rel_l2": base[0], "experts_hit": experts}))  # fmt: skip
            for entry in entries:
                if entry.get("target") != "moe_decode":
                    continue
                for config in entry["configs"]:
                    judge = functools.partial(moe_verdict, ref=ref, base=base, shape=shape)
                    rows.append(_bench_one(entry, config, m, inputs, stock_time, moved, H200_HBM_BYTES_PER_S, judge))
            del inputs, args, ref
            torch.cuda.empty_cache()
        if "vocab_pass" in targets:
            inputs = vocab_inputs(vocab_shape(m), seed=2000 + m, device="cuda")
            sampling = (inputs["seed"], inputs["pos"], inputs["temperature"])
            ref = vocab_pass_ref(inputs["logits"], *sampling)
            stock_out = stock.stock_vocab(inputs["logits"], *sampling)
            stock_check = vocab_verdict(stock_out, inputs, ref)
            moved = inputs["logits"].numel() * inputs["logits"].element_size()
            stock_time = timed(functools.partial(stock.stock_vocab, inputs["logits"], *sampling))
            capped_time = timed(
                functools.partial(stock.stock_softcap_vocab, inputs["logits_raw"], inputs["softcap"], *sampling)
            )
            rows.append(_timing_row("stock-sampler", "vocab_pass", {}, m, stock_time, stock_time, moved,
                                    H200_HBM_BYTES_PER_S, stock_check))  # fmt: skip
            rows.append(_timing_row("stock-softcap+sampler", "vocab_pass", {}, m, capped_time, capped_time, moved,
                                    H200_HBM_BYTES_PER_S, stock_check))  # fmt: skip
            for entry in entries:
                if entry.get("target") != "vocab_pass":
                    continue
                baseline = capped_time if entry["consumes"] == "logits_raw" else stock_time
                for config in entry["configs"]:
                    judge = functools.partial(vocab_verdict, inputs=inputs, ref=ref, stock=stock_out)
                    rows.append(_bench_one(entry, config, m, inputs, baseline, moved, H200_HBM_BYTES_PER_S, judge))
            del inputs, ref, stock_out
            torch.cuda.empty_cache()
    return rows


def _timing_row(name, target, config, m, own, stock, moved, peak, verdict) -> dict:
    row = {"candidate": name, "target": target, "config": config, "m": m} | verdict | own
    for mode in ("us_graph", "us_flush"):
        if own.get(mode) and stock.get(mode):
            row[f"speedup_{mode[3:]}"] = stock[mode] / own[mode]
    best = own.get("us_graph") or own.get("us_flush")
    if best:
        row["gb_per_s"] = moved / best / 1e3
        row["pct_hbm"] = 100 * moved / (best * 1e-6) / peak
    return row


def _bench_one(entry, config, m, inputs, stock_time, moved, peak, judge) -> dict:
    try:
        before = fingerprint(inputs)
        out, state = run_candidate(entry, inputs, config)
        torch.cuda.synchronize()
        verdict = judge(out)
        if fingerprint(inputs) != before:
            verdict = {"pass": False, "reason": "the candidate wrote into its inputs"}
        if not verdict["pass"]:
            return {"candidate": entry["name"], "target": entry["target"], "config": config, "m": m} | verdict
        own = timed(functools.partial(entry["module"].run, inputs, state, **config))
        return _timing_row(entry["name"], entry["target"], config, m, own, stock_time, moved, peak, verdict)
    except Exception:
        reason = "raised: " + traceback.format_exc(limit=4)
        return {"candidate": entry["name"], "target": entry["target"], "config": config, "m": m, "pass": False,
                "reason": reason}  # fmt: skip


def selftest(device: str) -> list[str]:
    triton_uniform = importlib.import_module("selftest_kernels").triton_uniform
    failures = []
    seeds = torch.tensor([0, 1, 2**40 + 7, 2**62 - 3, -5], dtype=torch.int64, device=device)
    pos = torch.tensor([0, 17, 4095, 8191, 3], dtype=torch.int64, device=device)
    vocab = 3000
    got = triton_uniform(seeds, pos, vocab)
    keys = torch.arange(vocab, dtype=torch.int64, device=device).unsqueeze(0)
    want = murmur3_uniform32(seeds.unsqueeze(1), pos.unsqueeze(1), keys)
    if not torch.equal(got, want):
        failures.append(f"murmur3 noise: torch port and triton differ in {int((got != want).sum())} of {got.numel()}")

    moe = CPU_MOE[1] if device == "cpu" else moe_shape(30)
    inputs = moe_inputs(moe, seed=3, device=device)
    args = [inputs[k] for k in ("x", "w13", "w2", "topk_weights", "topk_ids")]
    ref = moe_decode_ref(*args)
    slow = torch.zeros_like(ref, dtype=torch.float64)
    for row in range(moe.m):
        for slot in range(moe.top_k):
            expert = int(args[4][row, slot])
            h = args[1][expert].double() @ args[0][row].double()
            a = torch.nn.functional.gelu(h[: moe.n], approximate="tanh") * h[moe.n :]
            slow[row] += args[3][row, slot].double() * (args[2][expert].double() @ a)
    rel = ((ref.double() - slow).norm() / slow.norm()).item()
    if rel > 1e-5:
        failures.append(f"moe reference against a per-slot fp64 loop: rel {rel:.2e}")
    rel_l2, _ = moe_errors(moe_decode_stock_roundings(*args), ref)
    if not 1e-5 < rel_l2 < 2e-2:
        failures.append(f"bf16 roundings far from fp32 truth: rel_l2 {rel_l2:.2e}")

    if device == "cuda":
        stock = importlib.import_module("stock")
        stock_l2, _ = moe_errors(stock.stock_moe(*args), ref)
        if stock_l2 > 2e-2:
            failures.append(f"stock fused_experts against the fp32 reference: rel_l2 {stock_l2:.2e}")
        vocab_in = vocab_inputs(vocab_shape(30), seed=4, device=device)
        sampling = (vocab_in["seed"], vocab_in["pos"], vocab_in["temperature"])
        vocab_ref = vocab_pass_ref(vocab_in["logits"], *sampling)
        stock_out = stock.stock_vocab(vocab_in["logits"], *sampling)
        verdict = vocab_verdict(stock_out, vocab_in, vocab_ref)
        if not verdict["pass"]:
            failures.append(f"stock sampler against the reference: {verdict['reason']}")
    else:
        for shape in CPU_VOCAB:
            vocab_in = vocab_inputs(shape, seed=5)
            vocab_ref = vocab_pass_ref(vocab_in["logits"], vocab_in["seed"], vocab_in["pos"], vocab_in["temperature"])
            if not vocab_verdict({k: vocab_ref[k].to(d) for k, d in (("sampled", torch.int64),
                                  ("logprob", torch.float32), ("rank", torch.int64))}, vocab_in, vocab_ref)["pass"]:  # fmt: skip
                failures.append("the reference fails its own vocab check")
    return failures


def print_rows(rows: list[dict]) -> None:
    for row in rows:
        status = "PASS" if row.get("pass") else "FAIL"
        parts = [status, str(row.get("candidate")), str(row.get("target", "")), json.dumps(row.get("config", {}))]
        if "m" in row:
            parts.append(f"m={row['m']}")
        if "shape" in row:
            parts.append(row["shape"])
        for key in ("us_graph", "us_flush", "speedup_graph", "speedup_flush", "pct_hbm", "rel_l2", "logprob_err"):
            value = row.get(key)
            if isinstance(value, float) and math.isfinite(value):
                parts.append(f"{key}={value:.4g}")
        if row.get("reason"):
            parts.append("reason: " + str(row["reason"]).strip().splitlines()[-1][:300])
        print(" | ".join(parts))


def main() -> None:
    args = parse()
    if args.command == "check" or (args.command == "selftest" and args.device == "cpu"):
        if "triton" in sys.modules:
            raise SystemExit("triton was imported before TRITON_INTERPRET could be set")
        os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, str(HERE))
    names = {name.strip() for name in args.candidates.split(",") if name.strip()}
    if args.command == "selftest":
        failures = selftest(args.device)
        print("selftest " + ("passed" if not failures else "FAILED:\n  " + "\n  ".join(failures)))
        raise SystemExit(1 if failures else 0)
    entries = load_candidates(names, args.target)
    if not entries:
        raise SystemExit("no candidate matched")
    if args.command == "check":
        rows = cpu_check(entries)
    else:
        batch_sizes = [int(m) for m in args.m.split(",") if m] or list(SWEEP_M)
        rows = gpu_bench(entries, batch_sizes, args.tp)
        rows.sort(key=lambda row: (row.get("target", ""), row.get("m", 0) not in PRIMARY_M, row.get("m", 0)))
    print_rows(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    raise SystemExit(0 if all(row.get("pass") for row in rows) else 1)


if __name__ == "__main__":
    main()
