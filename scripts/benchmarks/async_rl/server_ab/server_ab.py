"""Server-level A/B of start-time patches on one Gemma 4 TP=2 rollout server inside the stock vLLM image.

Usage: python3 server_ab.py [--variants stock,tiles,fa4,both,stock] [--rounds 2] [--prompts 4] [--generations 8]
                            [--max-tokens 1024] [--thinking-budget 512] [--parity 4] [--profile stock,p-all]
"""

import argparse
import gzip
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHES = HERE / "start_patches"
sys.path.insert(0, str(PATCHES))
from halo_start_patches import fa4_file, fa4_fixed, fa4_status  # noqa: E402

PLUGIN_VARIANTS = {
    "p-fa4": "fa4", "p-vocab": "vocab", "p-vocab-tp": "vocab_tp", "p-all": "fa4,vocab",
    "p-mlp": "mlp", "p-all3": "fa4,vocab,mlp", "p-moe": "moe", "p-all4": "fa4,vocab,mlp,moe",
    "p-gemm": "gemm", "p-all5": "fa4,vocab,mlp,moe,gemm", "p-attn": "fa4,attn", "p-layer": "layer",
    "p-all8": "fa4,vocab,vocab_tp,gemm,attn,layer",
}  # fmt: skip
MODEL, REVISION = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATASET, CONFIG = "4yk/code-contests-codeforces-verifiable-rl", "r1500-2600"
FEEDBACK = "Your program failed on test 1 (wrong answer). Find the bug and send a corrected full solution."
PORT, EXPERTS, RANK_N = 8000, 128, 352
TILES_DIR, PROFILE_DIR = Path("/tmp/moe_tiles"), Path("/tmp/vllm-profile")
EXACT_PARITY, PARITY_GAP, REPRESENTATIVE_ROWS = ("stock", "p-vocab", "p-vocab-tp"), 2e-5, 16
SHADOW_FLAG = Path("/tmp/halo-vocab-shadow")
SCHEDULING = r"async_scheduling=\w+|[Aa]synchronous scheduling is \w+|cudagraph_mode=[\w.]+|max_num_seqs=\d+"
EFFORTS = ("low", "medium", "high")


def _rel_re(name: str) -> re.Pattern[str]:
    return re.compile(rf"pid (\d+) {name} shadow checks (\d+) bad (\d+) max_rel_l2 (\S+) rows (\d+)-(\d+)")


def _vocab_re(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"pid (\d+) {name} shadow checks (\d+) ids_differ (\d+) ranks_differ (\d+) bad_gaps (\d+) max_logprob_gap (\S+) rows (\d+)-(\d+)"
    )


FUSED_PATCHES = (
    ("mlp", "halo_dense_mlp_patch applied to vllm.model_executor.models.gemma4", _rel_re("mlp")),
    ("moe", "halo_moe_patch applied to vllm.model_executor.layers.fused_moe.experts.triton_moe", _rel_re("moe")),
    ("gemm", "halo_dense_gemm_patch applied to vllm.model_executor.models.gemma4", _rel_re("gemm")),
    ("attn", "halo_attn_patch applied to vllm.v1.attention.backends.flash_attn", _rel_re("attn")),
    ("layer", "halo_gemma4_layer_patch applied to vllm.model_executor.models.gemma4", _rel_re("layer")),
)
SHADOW_LINE, VOCAB_TP_SHADOW_LINE = _vocab_re("vocab"), _vocab_re("vocab_tp")
KINDS = (
    ("communication", ("nccl", "allreduce", "all_reduce", "allgather", "cross_device", "custom_ar", "mnnvl", "lamport")),
    ("sampler", ("gumbel", "log_softmax", "_ranks_kernel", "_s4_", "_p6v_", "_p9v_", "penalt", "argmax", "sampl", "thinking")),
    ("moe", ("fused_moe", "moe_align", "moe_sum", "_moe_", "moe_forward", "routing", "router_", "count_and_sort", "expert", "_p7m_", "_p9mf_", "_p10m_")),
    ("attention", ("flash_attn", "flash_fwd", "flashattention", "fmha", "attention", "rotary", "rope", "kv_cache", "_wb_", "_dot_simul", "_combine_chunked", "_qkv_norm_rope", "sliding_d256", "global_d512", "combine_cuda", "wb_sched", "_sliding_sc2p")),
    ("gemm", ("nvjet", "gemm_", "_gemm", "cutlass", "xmma", "wgmma", "matmul", "splitk", "_p7d_", "_p8d_", "_p9df_", "_p10d_", "_p7g_", "_p9g_", "_p9lm_")),
    ("norm and elementwise", ("norm", "elementwise", "vectorized", "act_and_mul", "gelu", "silu", "softcap", "tanh",
                              "copy", "cat", "fill", "index", "reduce", "memcpy", "memset", "triton_", "_gemma4_post_")),
)  # fmt: skip
SERVE = [
    "vllm", "serve", MODEL, "--revision", REVISION, "--dtype", "auto", "--port", str(PORT),
    "--tensor-parallel-size", "2", "--weight-transfer-config", '{"backend":"nccl"}', "--return-tokens-as-token-ids",
    "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--moe-backend", "triton",
    "--gpu-memory-utilization", "0.85", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
    "--reasoning-parser", "gemma4", "--chat-template", str(HERE / "gemma4-reasoning-effort.jinja"),
]  # fmt: skip
SERVER_ENV = {
    "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "VLLM_SERVER_DEV_MODE": "1",
    "NCCL_P2P_LEVEL": "NVL", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
}  # fmt: skip


def post(path: str, body: dict | None, timeout: float = 900):
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return None if body is None else json.loads(raw)


def codeforces_prompts(count: int) -> list[list[dict]]:
    url = f"https://datasets-server.huggingface.co/rows?dataset={DATASET}&config={CONFIG}&split=train&offset=0&length={count}"
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                rows = json.loads(resp.read())["rows"]
            return [[{"role": "user", "content": row["row"]["prompt"]}] for row in rows]
        except OSError as error:
            print(f"SERVER_AB_PROMPTS attempt {attempt + 1}: {error}", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("the rows api gave no prompts in 8 attempts")


def default_tiles(m: int) -> dict:
    return {
        "BLOCK_SIZE_M": 16 if m <= 32 else 32 if m <= 96 else 64 if m <= 512 else 128,
        "BLOCK_SIZE_N": 64 if m <= 64 else 128,
        "BLOCK_SIZE_K": 128 if m <= 64 else 64,
        "GROUP_SIZE_M": 16 if m // EXPERTS > 128 else 1,
        "SPLIT_K": 1,
        "num_warps": 4 if m <= 128 else 8,
        "num_stages": 4 if m <= 32 else 3,
    }


def write_tiles() -> Path:
    tuned = {int(k): v for k, v in json.loads((HERE / "stock_tuned.json").read_text(encoding="utf-8")).items()}
    table = {m: default_tiles(m) for m in (1, 2, 4, 16, 24, 48, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192)} | tuned  # fmt: skip
    name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    device = name.stdout.splitlines()[0].strip().replace(" ", "_")
    TILES_DIR.mkdir(parents=True, exist_ok=True)
    path = TILES_DIR / f"E={EXPERTS},N={RANK_N},device_name={device}.json"
    path.write_text(json.dumps({str(m): table[m] for m in sorted(table)}, indent=1), encoding="utf-8")
    return path


def serve(variant: str, tiles: Path | None, log: Path, profile: bool = False) -> subprocess.Popen:
    env, command = os.environ | SERVER_ENV, list(SERVE)
    base, _, extra = variant.partition("+")
    if base in ("tiles", "both"):
        env["VLLM_TUNED_CONFIG_FOLDER"] = str(tiles.parent)
    if base in PLUGIN_VARIANTS:
        env["HALO_START_PATCHES"] = PLUGIN_VARIANTS[base]
        if {"vocab", "vocab_tp", "mlp", "moe", "gemm", "attn", "layer"} & set(PLUGIN_VARIANTS[base].split(",")):
            env["HALO_START_SHADOW"] = str(SHADOW_FLAG)
            SHADOW_FLAG.touch()
        command += ["--reasoning-parser-plugin", str(PATCHES / "halo_start_plugin.py")]
    if extra == "async":
        command.append("--async-scheduling")
    if extra == "eager":
        command.append("--enforce-eager")
    if profile:
        profiler = {"profiler": "torch", "torch_profiler_dir": str(PROFILE_DIR / variant),
                    "torch_profiler_with_stack": False, "torch_profiler_dump_cuda_time_total": False}  # fmt: skip
        command += ["--profiler-config", json.dumps(profiler)]
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    start = time.time()
    while time.time() - start < 1500:
        if process.poll() is not None:
            full = log.read_text(encoding="utf-8", errors="replace")
            err = [ln for ln in full.splitlines() if any(k in ln for k in ("ERROR", "Traceback", "ValueError", "TypeError", "RuntimeError", "AttributeError", "KeyError", "AssertionError", 'File "/tmp/payload'))]  # fmt: skip
            raise RuntimeError(f"the {variant} server exited with {process.returncode} at start:\n" + ("\n".join(err[-40:]) if err else full[-2000:]))  # fmt: skip
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            print(f"SERVER_AB_READY {variant} {round(time.time() - start)} s", flush=True)
            return process
        except OSError:
            time.sleep(5)
    stop(process)
    raise RuntimeError(f"the {variant} server was not healthy in 1500 s")


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    time.sleep(10)


def episode(prompt: list[dict], effort: str, args: argparse.Namespace) -> int:
    fields = {
        "model": MODEL, "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
        "repetition_penalty": 1.0, "logprobs": True, "top_logprobs": 0, "return_token_ids": True,
        "thinking_token_budget": args.thinking_budget, "reasoning_effort": effort,
    }  # fmt: skip
    first = post("/v1/chat/completions", fields | {"messages": prompt})
    history = [*prompt, {"role": "assistant", "content": first["choices"][0]["message"].get("content") or ""}, {"role": "user", "content": FEEDBACK}]  # fmt: skip
    second = post("/v1/chat/completions", fields | {"messages": history})
    return first["usage"]["completion_tokens"] + second["usage"]["completion_tokens"]


def run_round(variant: str, label: str, prompts: list[list[dict]], args: argparse.Namespace) -> dict:
    work = [(prompt, EFFORTS[(i + j) % 3]) for i, prompt in enumerate(prompts) for j in range(args.generations)]
    start = time.time()
    with ThreadPoolExecutor(len(work)) as pool:
        tokens = sum(pool.map(lambda job: episode(job[0], job[1], args), work))
    wall = time.time() - start
    row = {"variant": variant, "round": label, "episodes": len(work), "wall_s": round(wall, 2), "tokens": tokens, "tokens_per_s": round(tokens / wall, 1)}  # fmt: skip
    print("SERVER_AB " + json.dumps(row), flush=True)
    return row


def moe_config_lines(log: Path) -> list[str]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return sorted({ln.strip()[-220:] for ln in text.splitlines() if "MoE config" in ln or "configuration from" in ln})


def kind(name: str) -> str:
    lowered = name.lower()
    return next((label for label, parts in KINDS if any(part in lowered for part in parts)), "other")


def summarize_trace(variant: str, folder: Path) -> None:
    deadline, traces = time.time() + 300, []
    while time.time() < deadline:
        traces = sorted(p for p in folder.rglob("*") if p.is_file() and ".json" in p.name)
        sizes = [p.stat().st_size for p in traces]
        time.sleep(15)
        if traces and sizes == [p.stat().st_size for p in traces]:
            break
    if not traces:
        print(f"SERVER_AB_PROFILE {variant} no trace in {folder}", flush=True)
        return
    path = traces[0]
    with gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8") as handle:
        events = json.load(handle).get("traceEvents", [])
    kernels = sorted(
        [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e],
        key=lambda e: e["ts"],
    )  # fmt: skip
    if not kernels:
        print(f"SERVER_AB_PROFILE {variant} no kernels in {path.name}", flush=True)
        return
    start, end = kernels[0]["ts"], max(e["ts"] + e["dur"] for e in kernels)
    busy, cursor = 0.0, start
    totals: dict[str, list[float]] = {}
    for e in kernels:
        begin, finish = max(e["ts"], cursor), e["ts"] + e["dur"]
        if finish > begin:
            busy, cursor = busy + finish - begin, finish
        entry = totals.setdefault(e["name"], [0.0, 0])
        entry[0] += e["dur"]
        entry[1] += 1
    summed = sum(v[0] for v in totals.values())
    groups: dict[str, float] = {}
    for name, (micros, _) in totals.items():
        groups[kind(name)] = groups.get(kind(name), 0.0) + micros
    print("SERVER_AB_PROFILE " + json.dumps({"variant": variant, "trace": path.name, "traces": len(traces), "window_us": round(end - start), "busy_us": round(busy), "busy_share": round(busy / (end - start), 4), "kernel_us": round(summed), "kernels": len(kernels)}), flush=True)  # fmt: skip
    print("SERVER_AB_GROUPS " + json.dumps({"variant": variant} | {lbl: round(us / summed, 4) for lbl, us in sorted(groups.items(), key=lambda item: -item[1])}), flush=True)  # fmt: skip
    for name, (us, calls) in sorted(totals.items(), key=lambda item: -item[1][0])[:40]:
        print("SERVER_AB_KERNEL " + json.dumps({"variant": variant, "kind": kind(name), "share": round(us / summed, 4), "us": round(us), "calls": calls, "us_per_call": round(us / calls, 2), "name": name[:200]}), flush=True)  # fmt: skip


def profiled_round(variant: str, prompts: list[list[dict]], args: argparse.Namespace) -> None:
    def window() -> None:
        time.sleep(args.profile_delay)
        post("/start_profile", None, 120)
        time.sleep(args.profile_seconds)
        post("/stop_profile", None, 900)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(window)
        run_round(variant, "profiled", prompts, args)
        future.result()
    summarize_trace(variant, PROFILE_DIR / variant)


def _vocab_gates(name: str, applied: str, matches: list[re.Match], lines: list[str], prefix: str) -> list[dict]:
    last = {m.group(1): m for m in matches}
    checks = sum(int(m.group(2)) for m in last.values())
    differ = max((int(m.group(3)) + int(m.group(4)) for m in matches), default=0)
    bad = max((int(m.group(5)) for m in matches), default=0)
    workers = {pid: f"{m.group(7)}-{m.group(8)}" for pid, m in last.items()}
    rep = any(int(m.group(8)) >= REPRESENTATIVE_ROWS for m in last.values())
    return [
        {"check": f"{name} patch applied in a worker", "pass": any(applied in ln for ln in lines)},
        {"check": f"{prefix}fused path in use", "pass": any(f"{name} fused path in use" in ln for ln in lines)},
        {"check": f"{prefix}shadow checks against stock", "pass": checks > 0 and differ == 0 and bad == 0 and rep,
         "checks_reported": checks, "ids_or_ranks_differ": differ, "bad_gaps": bad, "rows_by_worker": workers,
         "max_logprob_gap": max((float(m.group(6)) for m in matches), default=None)},
    ]  # fmt: skip


def patch_gates(variant: str, log: Path) -> list[dict]:
    base = variant.partition("+")[0]
    chosen = PLUGIN_VARIANTS.get(base, "").split(",") if base in PLUGIN_VARIANTS else []
    lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if "HALO_START_PATCH" in ln]
    shadows = [m for m in (SHADOW_LINE.search(ln) for ln in lines) if m]
    tp_shadows = [m for m in (VOCAB_TP_SHADOW_LINE.search(ln) for ln in lines) if m]
    fused_lines = [ln for p in ("mlp", "moe", "gemm", "attn", "layer") for ln in [x for x in lines if f"{p} shadow" in x][-4:]]  # fmt: skip
    for ln in [x for x in lines if " shadow " not in x] + [m.string for m in shadows[-4:]] + [m.string for m in tp_shadows[-4:]] + fused_lines:  # fmt: skip
        print(f"SERVER_AB_PATCH {variant} {ln.strip()[:400]}", flush=True)
    gates: list[dict] = []
    if "fa4" in chosen:
        gates.append({"check": "fa4 applied", "pass": any("fa4 applied to" in ln for ln in lines)})
    if "vocab" in chosen and "vocab_tp" not in chosen:
        gates += _vocab_gates("vocab", "halo_vocab_patch applied to vllm.v1.worker.gpu.sample.sampler", shadows, lines, "")  # fmt: skip
    if "vocab_tp" in chosen:
        gates += _vocab_gates("vocab_tp", "halo_vocab_tp_patch applied to vllm.v1.worker.gpu.model_runner", tp_shadows, lines, "vocab_tp ")  # fmt: skip
    for patch, applied, pattern in FUSED_PATCHES:
        if patch not in chosen:
            continue
        found = [m for m in (pattern.search(ln) for ln in lines) if m]
        last = {m.group(1): m for m in found}
        gates += [
            {"check": f"{patch} patch applied in a worker", "pass": any(applied in ln for ln in lines)},
            {"check": f"{patch} fused path in use", "pass": any(f"{patch} fused path in use" in ln for ln in lines)},
        ]
        if variant.partition("+")[2] == "eager":
            checks = sum(int(m.group(2)) for m in last.values())
            bad = max((int(m.group(3)) for m in found), default=0)
            rep = any(int(m.group(6)) >= REPRESENTATIVE_ROWS for m in last.values())
            gates.append({"check": f"{patch} shadow checks against stock", "pass": checks > 0 and bad == 0 and rep,
                          "checks_reported": checks, "bad": bad,
                          "rows_by_worker": {pid: f"{m.group(5)}-{m.group(6)}" for pid, m in last.items()},
                          "max_rel_l2": max((float(m.group(4)) for m in found), default=None)})  # fmt: skip
    for gate in gates:
        print("SERVER_AB_GATE " + json.dumps({"variant": variant} | gate), flush=True)
    return gates


def parity_gate(row: dict) -> dict:
    gate = {"check": "batch-of-one parity with stock", "pass": row["valid"] and row["all_identical"] and row["max_logprob_gap"] <= PARITY_GAP}  # fmt: skip
    print("SERVER_AB_GATE " + json.dumps({"variant": row["variant"]} | gate), flush=True)
    return gate


def parity_replies(prompts: list[list[dict]], args: argparse.Namespace) -> list[dict]:
    replies = []
    for index in range(args.parity):
        fields = {
            "model": MODEL, "max_tokens": args.parity_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
            "min_p": 0.0, "repetition_penalty": 1.0, "logprobs": True, "top_logprobs": 0, "return_token_ids": True,
            "thinking_token_budget": args.thinking_budget, "reasoning_effort": "low", "seed": 1234 + index,
            "messages": prompts[index % len(prompts)],
        }  # fmt: skip
        choice = post("/v1/chat/completions", fields)["choices"][0]
        content = (choice.get("logprobs") or {}).get("content") or []
        replies.append({"ids": choice.get("token_ids") or [x["token"] for x in content], "logprobs": [x["logprob"] for x in content]})  # fmt: skip
    return replies


def compare_parity(variant: str, replies: list[dict], reference: list[dict]) -> dict:
    same, tokens, gap = 0, 0, 0.0
    valid = all(r["ids"] and len(r["logprobs"]) == len(r["ids"]) and all(math.isfinite(x) for x in r["logprobs"]) for r in [*replies, *reference])  # fmt: skip
    for mine, theirs in zip(replies, reference, strict=True):
        prefix = 0
        while prefix < min(len(mine["ids"]), len(theirs["ids"])) and mine["ids"][prefix] == theirs["ids"][prefix]:
            prefix += 1
        same += mine["ids"] == theirs["ids"]
        tokens += prefix
        gap = max([gap, *(abs(a - b) for a, b in zip(mine["logprobs"][:prefix], theirs["logprobs"][:prefix], strict=True))])  # fmt: skip
    row = {"variant": variant, "identical_replies": f"{same}/{len(replies)}", "matching_prefix_tokens": tokens,
           "reference_tokens": sum(len(r["ids"]) for r in reference), "max_logprob_gap": gap,
           "valid": valid, "all_identical": same == len(replies)}  # fmt: skip
    print("SERVER_AB_PARITY " + json.dumps(row), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, default, typ in (("--variants", "stock,tiles,fa4,both,stock", str), ("--rounds", 2, int), ("--prompts", 4, int), ("--generations", 8, int), ("--max-tokens", 1024, int), ("--thinking-budget", 512, int), ("--parity", 4, int), ("--parity-tokens", 256, int), ("--profile", "", str), ("--profile-delay", 8.0, float), ("--profile-seconds", 2.0, float)):  # fmt: skip
        parser.add_argument(flag, default=default, type=typ)
    args = parser.parse_args()
    variants = [v for v in args.variants.split(",") if v]
    source = fa4_file()
    try:
        original = source.read_text(encoding="utf-8")
        status = fa4_status(original)
        if status == "unfixed":
            source.write_text(original, encoding="utf-8")
    except OSError as error:
        original, status = None, f"unreadable or read-only ({error})"
    print(f"SERVER_AB_FA4 {status} {source}", flush=True)
    if status != "unfixed":
        variants = [v if v not in ("fa4", "both") else ("stock" if v == "fa4" else "tiles") for v in variants]
        print(f"SERVER_AB_FA4 the fix cannot be applied ({status}); fa4 rounds run without it: {variants}", flush=True)
    tiles = write_tiles()
    print(f"SERVER_AB_TILES {tiles}", flush=True)
    prompts = codeforces_prompts(args.prompts)
    rows, reference, gates = [], None, []
    for index, variant in enumerate(variants):
        if status == "unfixed":
            source.write_text(fa4_fixed(original) if variant.partition("+")[0] in ("fa4", "both") else original, encoding="utf-8")  # fmt: skip
        log = Path(f"/tmp/server-{index}-{variant}.log")
        try:
            process = serve(variant, tiles, log, variant in args.profile.split(","))
        except RuntimeError as error:
            print(f"SERVER_AB_FAILED {variant}: {error}", flush=True)
            rows.append({"variant": variant, "failed": str(error)[:600]})
            continue
        try:
            for line in moe_config_lines(log):
                print(f"SERVER_AB_MOE {variant} {line}", flush=True)
            found = re.findall(SCHEDULING, log.read_text(encoding="utf-8", errors="replace"))
            print(f"SERVER_AB_CONFIG {variant} {sorted(set(found))}", flush=True)
            post("/v1/chat/completions", {"model": MODEL, "max_tokens": 16, "messages": prompts[0]})
            if args.parity:
                replies = parity_replies(prompts, args)
                if reference is None and variant == "stock":
                    reference = replies
                elif reference is not None:
                    rows.append(compare_parity(variant, replies, reference))
                    if variant.partition("+")[0] in EXACT_PARITY:
                        gates.append(parity_gate(rows[-1]))
            run_round(variant, "warm-up", prompts, args)
            SHADOW_FLAG.unlink(missing_ok=True)
            for r_idx in range(0 if variant.endswith("+eager") else args.rounds):
                rows.append(run_round(variant, f"measured-{r_idx + 1}", prompts, args) | {"position": index})
            if variant in args.profile.split(","):
                profiled_round(variant, prompts, args)
            gates += patch_gates(variant, log)
        except Exception as error:
            print(f"SERVER_AB_FAILED {variant} during rounds: {error!r}"[:800], flush=True)
            rows.append({"variant": variant, "failed": repr(error)[:600]})
        finally:
            stop(process)
    if status == "unfixed":
        source.write_text(original, encoding="utf-8")
    measured = [r for r in rows if "tokens_per_s" in r]
    print("SERVER_AB_PARITY_SUMMARY " + json.dumps({r["variant"]: r for r in rows if "identical_replies" in r}), flush=True)  # fmt: skip
    by_var: dict[str, list[float]] = {}
    for r in measured:
        by_var.setdefault(r["variant"], []).append(r["tokens_per_s"])
    means = {v: sum(vals) / len(vals) for v, vals in by_var.items()}
    stock = means.get("stock")
    summary = {v: {"tokens_per_s": round(m, 1), "over_stock": round(m / stock, 4) if stock else None, "rounds": by_var[v]} for v, m in means.items()}  # fmt: skip
    print("SERVER_AB_SUMMARY " + json.dumps(summary), flush=True)
    failed_gates = [g["check"] for g in gates if not g["pass"]]
    print(f"SERVER_AB_GATES {len(gates) - len(failed_gates)}/{len(gates)} passed; failed: {failed_gates}", flush=True)
    raise SystemExit(0 if measured and not failed_gates and not any("failed" in r for r in rows) else 1)


if __name__ == "__main__":
    main()
