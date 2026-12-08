"""server-level a/b of start-time patches on one gemma 4 rollout server, run inside the stock vllm server image.

one server at tensor-parallel 2 with the rerun's serve flags and environment (hf_jobs/launch_aa.py, job/one_node.sh),
a fresh server per variant, in the order given (default stock, tiles, fa4, both, stock):
  stock   the image as it is
  tiles   VLLM_TUNED_CONFIG_FOLDER pointing at a fused-moe tile table: kernels/stock_tuned.json's decode rows, and
          vllm's own default tiles for every larger batch, so prefill runs as stock
  fa4     the one-line fix of flash-attention#198 (vllm #59362): flash_fwd_sm90.py passes num_splits to BlockInfo, so
          hopper decode attention can split the kv; written into the image's file before the server starts and
          restored after
  both    tiles and fa4
  <variant>+async
          the variant with --async-scheduling
  <variant>+eager
          the variant with --enforce-eager, for the mlp patch's shadow checks (a cuda graph replays without python);
          parity and the warm-up round only, no timed rounds
  p-mlp, p-all3, p-moe, p-all4
          the bundle with the dense mlp patch alone, with fa4, vocab and mlp, with the moe patch alone, and with all four
  p-fa4, p-vocab, p-all
          the start-time patch bundle (docker/vllm/start_patches/, shipped as start_patches/) loaded as a
          reasoning-parser plugin with HALO_START_PATCHES fa4, vocab or both: the fa4 fix written by the plugin itself,
          and the sampler's three passes in two launches (halo_vocab_patch.py)
each variant first answers --parity seeded requests one at a time, a batch of one, so the forward is the same on every
server: SERVER_AB_PARITY compares its tokens and log-probs with the first stock server's, which a variant that leaves
the forward alone (stock, p-vocab) must match token for token, log-probs within 2e-5. a variant with the vocab patch
runs with HALO_VOCAB_SHADOW, so its workers check the fused path against stock on live batches (halo_vocab_patch.py).
SERVER_AB_GATE rows judge both and the patches' log lines; any failed gate fails the run. the shadow runs through the
parity requests and the warm-up round only, so the timed rounds run the patch as a judged server would. SERVER_AB_PATCH repeats the server log's
HALO_START_PATCH lines. a variant named in --profile runs one more round with vllm's torch profiler on for
--profile-seconds once decode is steady, and prints rank 0's kernels: SERVER_AB_PROFILE (the window, the gpu's busy
share), SERVER_AB_GROUPS (time by kind: moe, attention, gemm, sampler, communication, norm and elementwise, other) and
SERVER_AB_KERNEL rows (the top kernels by time). then each variant runs a warm-up round and --rounds measured rounds of rollout-like two-turn
episodes that carry the trainer's request fields (engine_wire.py: logprobs, top_logprobs 0, return_token_ids, top_k -1,
min_p 0, repetition_penalty 1, a thinking-token budget and a reasoning effort), and prints SERVER_AB rows, then a
SERVER_AB_SUMMARY of each variant's mean tokens/s over the mean of the stock variants.

usage: python3 server_ab.py [--variants stock,tiles,fa4,both,stock] [--rounds 2] [--prompts 4] [--generations 8]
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
    "p-fa4": "fa4",
    "p-vocab": "vocab",
    "p-vocab-tp": "vocab_tp",
    "p-all": "fa4,vocab",
    "p-mlp": "mlp",
    "p-all3": "fa4,vocab,mlp",
    "p-moe": "moe",
    "p-all4": "fa4,vocab,mlp,moe",
    "p-gemm": "gemm",
    "p-all5": "fa4,vocab,mlp,moe,gemm",
    "p-attn": "fa4,attn",
    "p-layer": "layer",
    "p-all8": "fa4,vocab,vocab_tp,gemm,attn,layer",
}
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATASET, CONFIG = "4yk/code-contests-codeforces-verifiable-rl", "r1500-2600"
FEEDBACK = "Your program failed on test 1 (wrong answer). Find the bug and send a corrected full solution."
PORT = 8000
EXPERTS, RANK_N = 128, 352
TILES_DIR = Path("/tmp/moe_tiles")
PROFILE_DIR = Path("/tmp/vllm-profile")
# variants whose batch-of-one replies must equal stock's token for token: the forward is stock's
EXACT_PARITY = ("stock", "p-vocab", "p-vocab-tp")
PARITY_GAP = 2e-5
MLP_SHADOW_LINE = re.compile(r"pid (\d+) mlp shadow checks (\d+) bad (\d+) max_rel_l2 (\S+) rows (\d+)-(\d+)")
MOE_SHADOW_LINE = re.compile(r"pid (\d+) moe shadow checks (\d+) bad (\d+) max_rel_l2 (\S+) rows (\d+)-(\d+)")
GEMM_SHADOW_LINE = re.compile(r"pid (\d+) gemm shadow checks (\d+) bad (\d+) max_rel_l2 (\S+) rows (\d+)-(\d+)")
ATTN_SHADOW_LINE = re.compile(r"pid (\d+) attn shadow checks (\d+) bad (\d+) max_rel_l2 (\S+) rows (\d+)-(\d+)")
LAYER_SHADOW_LINE = re.compile(r"pid (\d+) layer shadow checks (\d+) bad (\d+) max_rel_l2 (\S+) rows (\d+)-(\d+)")
# the patches whose numerics differ from stock's, checked by shadow only in an eager variant: (patch, module, line)
FUSED_PATCHES = (
    ("mlp", "halo_dense_mlp_patch applied to vllm.model_executor.models.gemma4", MLP_SHADOW_LINE),
    ("moe", "halo_moe_patch applied to vllm.model_executor.layers.fused_moe.experts.triton_moe", MOE_SHADOW_LINE),
    ("gemm", "halo_dense_gemm_patch applied to vllm.model_executor.models.gemma4", GEMM_SHADOW_LINE),
    ("attn", "halo_attn_patch applied to vllm.v1.attention.backends.flash_attn", ATTN_SHADOW_LINE),
    ("layer", "halo_gemma4_layer_patch applied to vllm.model_executor.models.gemma4", LAYER_SHADOW_LINE),
)
SHADOW_LINE = re.compile(
    r"pid (\d+) vocab shadow checks (\d+) ids_differ (\d+) ranks_differ (\d+) bad_gaps (\d+) max_logprob_gap (\S+) "
    r"rows (\d+)-(\d+)"
)
VOCAB_TP_SHADOW_LINE = re.compile(
    r"pid (\d+) vocab_tp shadow checks (\d+) ids_differ (\d+) ranks_differ (\d+) bad_gaps (\d+) max_logprob_gap (\S+) "
    r"rows (\d+)-(\d+)"
)
# the shadow file: while it exists the vocab patch checks its fused path against stock (parity and warm-up only)
SHADOW_FLAG = Path("/tmp/halo-vocab-shadow")
# a shadow check at a batch this large or larger stands for the decode batches a rollout round runs
REPRESENTATIVE_ROWS = 16
SCHEDULING = r"async_scheduling=\w+|[Aa]synchronous scheduling is \w+|cudagraph_mode=[\w.]+|max_num_seqs=\d+"
# kernel name fragments -> the kind SERVER_AB_GROUPS counts them as, first match wins
KINDS = (
    ("communication", ("nccl", "allreduce", "all_reduce", "allgather", "cross_device", "custom_ar", "mnnvl", "lamport")),
    ("sampler", ("gumbel", "log_softmax", "_ranks_kernel", "_s4_", "_p6v_", "_p9v_", "penalt", "argmax", "sampl", "thinking")),
    ("moe", ("fused_moe", "moe_align", "moe_sum", "_moe_", "moe_forward", "routing", "router_", "count_and_sort", "expert", "_p7m_", "_p9mf_", "_p10m_")),
    ("attention", ("flash_attn", "flash_fwd", "flashattention", "fmha", "attention", "rotary", "rope", "kv_cache", "_wb_", "_dot_simul", "_combine_chunked", "_qkv_norm_rope", "sliding_d256", "combine_cuda", "wb_sched", "_sliding_sc2p")),
    ("gemm", ("nvjet", "gemm_", "_gemm", "cutlass", "xmma", "wgmma", "matmul", "splitk", "_p7d_", "_p8d_", "_p9df_", "_p10d_", "_p7g_", "_p9g_", "_p9lm_")),
    ("norm and elementwise", ("norm", "elementwise", "vectorized", "act_and_mul", "gelu", "silu", "softcap", "tanh",
                              "copy", "cat", "fill", "index", "reduce", "memcpy", "memset", "triton_", "_gemma4_post_")),
)  # fmt: skip
EFFORTS = ("low", "medium", "high")
SERVE = [
    "vllm", "serve", MODEL, "--revision", REVISION, "--dtype", "auto", "--port", str(PORT),
    "--tensor-parallel-size", "2", "--weight-transfer-config", '{"backend":"nccl"}', "--return-tokens-as-token-ids",
    "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--moe-backend", "triton",
    "--gpu-memory-utilization", "0.85", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
    "--reasoning-parser", "gemma4", "--chat-template", str(HERE / "gemma4-reasoning-effort.jinja"),
]  # fmt: skip
SERVER_ENV = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "NCCL_P2P_LEVEL": "NVL",
    "OMP_NUM_THREADS": "8",
    "MKL_NUM_THREADS": "8",
}


def post(path: str, body: dict, timeout: float = 900) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def codeforces_prompts(count: int) -> list[list[dict]]:
    """the first rows' problems as one-message chats, through the hub's public rows api."""
    url = (
        f"https://datasets-server.huggingface.co/rows?dataset={DATASET}&config={CONFIG}&split=train"
        f"&offset=0&length={count}"
    )
    # the rows api answers 429 or 5xx now and then (two jobs at once met it)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                rows = json.loads(response.read())["rows"]
            return [[{"role": "user", "content": row["row"]["prompt"]}] for row in rows]
        except OSError as error:
            print(f"SERVER_AB_PROMPTS attempt {attempt + 1}: {error}", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("the rows api gave no prompts in 8 attempts")


def default_tiles(m: int) -> dict:
    """vllm 0.32.0's get_default_config for bf16 (fused_moe.py:1374-1415), so a batch the table does not tune runs as
    stock."""
    block_m = 16 if m <= 32 else 32 if m <= 96 else 64 if m <= 512 else 128
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": 64 if m <= 64 else 128,
        "BLOCK_SIZE_K": 128 if m <= 64 else 64,
        "GROUP_SIZE_M": 16 if m // EXPERTS > 128 else 1,
        "SPLIT_K": 1,
        "num_warps": 4 if m <= 128 else 8,
        "num_stages": 4 if m <= 32 else 3,
    }


def write_tiles() -> Path:
    """the tile table vllm reads from VLLM_TUNED_CONFIG_FOLDER, named as get_config_file_name names it."""
    tuned = {int(k): v for k, v in json.loads((HERE / "stock_tuned.json").read_text(encoding="utf-8")).items()}
    table = {m: default_tiles(m) for m in (1, 2, 4, 16, 24, 48, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192)}
    table |= tuned
    # the name torch.cuda.get_device_name gives, read without opening a cuda context the server would have to share
    name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    device = name.stdout.splitlines()[0].strip().replace(" ", "_")
    TILES_DIR.mkdir(parents=True, exist_ok=True)
    path = TILES_DIR / f"E={EXPERTS},N={RANK_N},device_name={device}.json"
    path.write_text(json.dumps({str(m): table[m] for m in sorted(table)}, indent=1), encoding="utf-8")
    return path


def serve(variant: str, tiles: Path | None, log: Path, profile: bool = False) -> subprocess.Popen:
    env = os.environ | SERVER_ENV
    command = list(SERVE)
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
        # no cuda graphs: the mlp patch's shadow checks run only in eager calls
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
            err_lines = [ln for ln in full.splitlines() if any(k in ln for k in ("ERROR", "Traceback", "ValueError", "TypeError", "RuntimeError", "AttributeError", "KeyError", "AssertionError", "File \"/tmp/payload"))]
            diag = "\n".join(err_lines[-40:]) if err_lines else full[-2000:]
            raise RuntimeError(f"the {variant} server exited with {process.returncode} at start:\n{diag}")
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
    # the workers hold the gpus a moment after the server exits
    time.sleep(10)


def episode(prompt: list[dict], effort: str, args: argparse.Namespace) -> int:
    """one two-turn episode with the trainer's request fields; the tokens it generated."""
    fields = {
        "model": MODEL, "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
        "repetition_penalty": 1.0, "logprobs": True, "top_logprobs": 0, "return_token_ids": True,
        "thinking_token_budget": args.thinking_budget, "reasoning_effort": effort,
    }  # fmt: skip
    first = post("/v1/chat/completions", fields | {"messages": prompt})
    reply = first["choices"][0]["message"].get("content") or ""
    history = [*prompt, {"role": "assistant", "content": reply}, {"role": "user", "content": FEEDBACK}]
    second = post("/v1/chat/completions", fields | {"messages": history})
    return first["usage"]["completion_tokens"] + second["usage"]["completion_tokens"]


def run_round(variant: str, label: str, prompts: list[list[dict]], args: argparse.Namespace) -> dict:
    work = [(prompt, EFFORTS[(i + j) % 3]) for i, prompt in enumerate(prompts) for j in range(args.generations)]
    start = time.time()
    with ThreadPoolExecutor(len(work)) as pool:
        tokens = sum(pool.map(lambda job: episode(job[0], job[1], args), work))
    wall = time.time() - start
    row = {"variant": variant, "round": label, "episodes": len(work), "wall_s": round(wall, 2), "tokens": tokens,
           "tokens_per_s": round(tokens / wall, 1)}  # fmt: skip
    print("SERVER_AB " + json.dumps(row), flush=True)
    return row


def moe_config_lines(log: Path) -> list[str]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return sorted(
        {line.strip()[-220:] for line in text.splitlines() if "MoE config" in line or "configuration from" in line}
    )


def bare_post(path: str, timeout: float) -> None:
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", b"", {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def kind(name: str) -> str:
    lowered = name.lower()
    return next((label for label, parts in KINDS if any(part in lowered for part in parts)), "other")


def summarize_trace(variant: str, folder: Path) -> None:
    """rank 0's kernels in the profiled window: the busy share, time by kind and the top kernels."""
    deadline = time.time() + 300
    traces: list[Path] = []
    while time.time() < deadline:
        traces = sorted(path for path in folder.rglob("*") if path.is_file() and ".json" in path.name)
        sizes = [path.stat().st_size for path in traces]
        time.sleep(15)
        if traces and sizes == [path.stat().st_size for path in traces]:
            break
    if not traces:
        print(f"SERVER_AB_PROFILE {variant} no trace in {folder}", flush=True)
        return
    path = traces[0]
    with gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8") as handle:
        events = json.load(handle).get("traceEvents", [])
    kernels = [event for event in events if event.get("ph") == "X" and event.get("cat") in
               ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in event]  # fmt: skip
    if not kernels:
        print(f"SERVER_AB_PROFILE {variant} no kernels in {path.name}", flush=True)
        return
    kernels.sort(key=lambda event: event["ts"])
    start, end = kernels[0]["ts"], max(event["ts"] + event["dur"] for event in kernels)
    busy, cursor = 0.0, start
    for event in kernels:
        begin, finish = max(event["ts"], cursor), event["ts"] + event["dur"]
        if finish > begin:
            busy += finish - begin
            cursor = finish
    totals: dict[str, list[float]] = {}
    for event in kernels:
        entry = totals.setdefault(event["name"], [0.0, 0])
        entry[0] += event["dur"]
        entry[1] += 1
    summed = sum(entry[0] for entry in totals.values())
    groups: dict[str, float] = {}
    for name, (micros, _) in totals.items():
        groups[kind(name)] = groups.get(kind(name), 0.0) + micros
    print("SERVER_AB_PROFILE " + json.dumps({"variant": variant, "trace": path.name, "traces": len(traces),
          "window_us": round(end - start), "busy_us": round(busy), "busy_share": round(busy / (end - start), 4),
          "kernel_us": round(summed), "kernels": len(kernels)}), flush=True)  # fmt: skip
    print("SERVER_AB_GROUPS " + json.dumps({"variant": variant} | {label: round(micros / summed, 4) for label, micros in
          sorted(groups.items(), key=lambda item: -item[1])}), flush=True)  # fmt: skip
    for name, (micros, calls) in sorted(totals.items(), key=lambda item: -item[1][0])[:40]:
        print("SERVER_AB_KERNEL " + json.dumps({"variant": variant, "kind": kind(name), "share": round(micros / summed, 4),
              "us": round(micros), "calls": calls, "us_per_call": round(micros / calls, 2), "name": name[:200]}),
              flush=True)  # fmt: skip


def profiled_round(variant: str, prompts: list[list[dict]], args: argparse.Namespace) -> None:
    def window() -> None:
        time.sleep(args.profile_delay)
        bare_post("/start_profile", 120)
        time.sleep(args.profile_seconds)
        bare_post("/stop_profile", 900)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(window)
        run_round(variant, "profiled", prompts, args)
        future.result()
    summarize_trace(variant, PROFILE_DIR / variant)


def patch_gates(variant: str, log: Path) -> list[dict]:
    """what the server log shows of the bundle: every chosen patch applied, the fused sampler path in use in a worker,
    and its shadow checks against stock all equal."""
    base = variant.partition("+")[0]
    chosen = PLUGIN_VARIANTS.get(base, "").split(",") if base in PLUGIN_VARIANTS else []
    lines = [
        line for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if "HALO_START_PATCH" in line
    ]
    shadows = [SHADOW_LINE.search(line) for line in lines]
    shadows = [match for match in shadows if match]
    tp_shadows = [VOCAB_TP_SHADOW_LINE.search(line) for line in lines]
    tp_shadows = [match for match in tp_shadows if match]
    fused_lines = [line for patch in ("mlp", "moe", "gemm", "attn", "layer") for line in [x for x in lines if f"{patch} shadow" in x][-4:]]
    for line in (
        [line for line in lines if " shadow " not in line]
        + [m.string for m in shadows[-4:]]
        + [m.string for m in tp_shadows[-4:]]
        + fused_lines
    ):
        print(f"SERVER_AB_PATCH {variant} {line.strip()[:400]}", flush=True)
    gates = []
    if "fa4" in chosen:
        gates.append({"check": "fa4 applied", "pass": any("fa4 applied to" in line for line in lines)})
    if "vocab" in chosen and "vocab_tp" not in chosen:
        last = {match.group(1): match for match in shadows}
        checks = sum(int(match.group(2)) for match in last.values())
        differ = max((int(match.group(3)) + int(match.group(4)) for match in shadows), default=0)
        bad = max((int(match.group(5)) for match in shadows), default=0)
        workers = {pid: f"{match.group(7)}-{match.group(8)}" for pid, match in last.items()}
        representative = any(int(match.group(8)) >= REPRESENTATIVE_ROWS for match in last.values())
        gates += [
            {"check": "vocab patch applied in a worker",
             "pass": any("halo_vocab_patch applied to vllm.v1.worker.gpu.sample.sampler" in line for line in lines)},
            {"check": "fused path in use", "pass": any("vocab fused path in use" in line for line in lines)},
            {"check": "shadow checks against stock",
             "pass": checks > 0 and differ == 0 and bad == 0 and representative,
             "checks_reported": checks, "ids_or_ranks_differ": differ, "bad_gaps": bad, "rows_by_worker": workers,
             "max_logprob_gap": max((float(match.group(6)) for match in shadows), default=None)},
        ]  # fmt: skip
    if "vocab_tp" in chosen:
        last = {match.group(1): match for match in tp_shadows}
        checks = sum(int(match.group(2)) for match in last.values())
        differ = max((int(match.group(3)) + int(match.group(4)) for match in tp_shadows), default=0)
        bad = max((int(match.group(5)) for match in tp_shadows), default=0)
        workers = {pid: f"{match.group(7)}-{match.group(8)}" for pid, match in last.items()}
        representative = any(int(match.group(8)) >= REPRESENTATIVE_ROWS for match in last.values())
        gates += [
            {"check": "vocab_tp patch applied in a worker",
             "pass": any("halo_vocab_tp_patch applied to vllm.v1.worker.gpu.model_runner" in line for line in lines)},
            {"check": "vocab_tp fused path in use", "pass": any("vocab_tp fused path in use" in line for line in lines)},
            {"check": "vocab_tp shadow checks against stock",
             "pass": checks > 0 and differ == 0 and bad == 0 and representative,
             "checks_reported": checks, "ids_or_ranks_differ": differ, "bad_gaps": bad, "rows_by_worker": workers,
             "max_logprob_gap": max((float(match.group(6)) for match in tp_shadows), default=None)},
        ]  # fmt: skip
    for patch, applied, pattern in FUSED_PATCHES:
        if patch not in chosen:
            continue
        found = [match for match in (pattern.search(line) for line in lines) if match]
        last = {match.group(1): match for match in found}
        gates += [
            {"check": f"{patch} patch applied in a worker", "pass": any(applied in line for line in lines)},
            {"check": f"{patch} fused path in use", "pass": any(f"{patch} fused path in use" in line for line in lines)},
        ]  # fmt: skip
        if variant.partition("+")[2] == "eager":
            checks = sum(int(match.group(2)) for match in last.values())
            bad = max((int(match.group(3)) for match in found), default=0)
            representative = any(int(match.group(6)) >= REPRESENTATIVE_ROWS for match in last.values())
            gates.append({"check": f"{patch} shadow checks against stock",
                          "pass": checks > 0 and bad == 0 and representative, "checks_reported": checks, "bad": bad,
                          "rows_by_worker": {pid: f"{m.group(5)}-{m.group(6)}" for pid, m in last.items()},
                          "max_rel_l2": max((float(match.group(4)) for match in found), default=None)})  # fmt: skip
    for gate in gates:
        print("SERVER_AB_GATE " + json.dumps({"variant": variant} | gate), flush=True)
    return gates


def parity_gate(row: dict) -> dict:
    gate = {"check": "batch-of-one parity with stock", "pass": row["valid"] and row["all_identical"]
            and row["max_logprob_gap"] <= PARITY_GAP}  # fmt: skip
    print("SERVER_AB_GATE " + json.dumps({"variant": row["variant"]} | gate), flush=True)
    return gate


def parity_replies(prompts: list[list[dict]], args: argparse.Namespace) -> list[dict]:
    """each prompt alone, seeded, with the trainer's fields: the sampled token ids and their log-probs."""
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
        replies.append({"ids": choice.get("token_ids") or [item["token"] for item in content],
                        "logprobs": [item["logprob"] for item in content]})  # fmt: skip
    return replies


def compare_parity(variant: str, replies: list[dict], reference: list[dict]) -> dict:
    same, tokens, gap = 0, 0, 0.0
    valid = all(
        reply["ids"]
        and len(reply["logprobs"]) == len(reply["ids"])
        and all(math.isfinite(x) for x in reply["logprobs"])
        for reply in [*replies, *reference]
    )
    for mine, theirs in zip(replies, reference, strict=True):
        prefix = 0
        while prefix < min(len(mine["ids"]), len(theirs["ids"])) and mine["ids"][prefix] == theirs["ids"][prefix]:
            prefix += 1
        same += mine["ids"] == theirs["ids"]
        tokens += prefix
        pairs = list(zip(mine["logprobs"][:prefix], theirs["logprobs"][:prefix], strict=True))
        gap = max([gap, *(abs(a - b) for a, b in pairs)])
    row = {"variant": variant, "identical_replies": f"{same}/{len(replies)}", "matching_prefix_tokens": tokens,
           "reference_tokens": sum(len(reply["ids"]) for reply in reference), "max_logprob_gap": gap,
           "valid": valid, "all_identical": same == len(replies)}  # fmt: skip
    print("SERVER_AB_PARITY " + json.dumps(row), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", default="stock,tiles,fa4,both,stock")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking-budget", type=int, default=512)
    parser.add_argument("--parity", type=int, default=4)
    parser.add_argument("--parity-tokens", type=int, default=256)
    parser.add_argument("--profile", default="", help="comma-separated variants to profile")
    parser.add_argument("--profile-delay", type=float, default=8.0)
    parser.add_argument("--profile-seconds", type=float, default=2.0)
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
            patched = variant.partition("+")[0] in ("fa4", "both")
            source.write_text(fa4_fixed(original) if patched else original, encoding="utf-8")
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
            # the shadow checks stop before the timed rounds
            SHADOW_FLAG.unlink(missing_ok=True)
            # an eager variant exists for the mlp shadow, not for its speed
            for round_index in range(0 if variant.endswith("+eager") else args.rounds):
                rows.append(run_round(variant, f"measured-{round_index + 1}", prompts, args) | {"position": index})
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
    measured = [row for row in rows if "tokens_per_s" in row]
    parity = {row["variant"]: row for row in rows if "identical_replies" in row}
    print("SERVER_AB_PARITY_SUMMARY " + json.dumps(parity), flush=True)
    by_variant: dict[str, list[float]] = {}
    for row in measured:
        by_variant.setdefault(row["variant"], []).append(row["tokens_per_s"])
    means = {variant: sum(values) / len(values) for variant, values in by_variant.items()}
    stock = means.get("stock")
    summary = {variant: {"tokens_per_s": round(mean, 1), "over_stock": round(mean / stock, 4) if stock else None,
                         "rounds": by_variant[variant]} for variant, mean in means.items()}  # fmt: skip
    print("SERVER_AB_SUMMARY " + json.dumps(summary), flush=True)
    failed_gates = [gate["check"] for gate in gates if not gate["pass"]]
    print(f"SERVER_AB_GATES {len(gates) - len(failed_gates)}/{len(gates)} passed; failed: {failed_gates}", flush=True)
    raise SystemExit(0 if measured and not failed_gates and not any("failed" in row for row in rows) else 1)


if __name__ == "__main__":
    main()
