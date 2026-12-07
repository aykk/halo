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
each variant runs a warm-up round and --rounds measured rounds of rollout-like two-turn episodes that carry the
trainer's request fields (engine_wire.py: logprobs, top_logprobs 0, return_token_ids, top_k -1, min_p 0,
repetition_penalty 1, a thinking-token budget and a reasoning effort), and prints SERVER_AB rows, then a
SERVER_AB_SUMMARY of each variant's mean tokens/s over the mean of the stock variants.

usage: python3 server_ab.py [--variants stock,tiles,fa4,both,stock] [--rounds 2] [--prompts 4] [--generations 8]
                            [--max-tokens 1024] [--thinking-budget 512]
"""

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATASET, CONFIG = "4yk/code-contests-codeforces-verifiable-rl", "r1500-2600"
FEEDBACK = "Your program failed on test 1 (wrong answer). Find the bug and send a corrected full solution."
PORT = 8000
EXPERTS, RANK_N = 128, 352
TILES_DIR = Path("/tmp/moe_tiles")
EFFORTS = ("low", "medium", "high")
FA4_ANCHOR = "qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,"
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
    with urllib.request.urlopen(url, timeout=60) as response:
        rows = json.loads(response.read())["rows"]
    return [[{"role": "user", "content": row["row"]["prompt"]}] for row in rows]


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


def fa4_file() -> Path:
    return Path(importlib.util.find_spec("vllm").origin).parent / "vllm_flash_attn" / "cute" / "flash_fwd_sm90.py"


def fa4_status(text: str) -> str:
    """unfixed when kernel()'s BlockInfo call lacks num_splits and kernel() has num_splits to pass; fixed when the
    call has it; unknown when the file does not look like the one flash-attention#198 changed."""
    start = text.find("def kernel(")
    call = text.find("BlockInfo(", start)
    anchor = text.find(FA4_ANCHOR, call)
    if min(start, call, anchor) < 0:
        return "unknown"
    line_end = text.find("\n", anchor)
    if "num_splits=" in text[line_end : text.find("\n", line_end + 1)]:
        return "fixed"
    return "unfixed" if "num_splits" in text[start:call] else "unknown"


def fa4_fixed(text: str) -> str:
    anchor = text.find(FA4_ANCHOR, text.find("BlockInfo(", text.find("def kernel(")))
    line_start = text.rfind("\n", 0, anchor) + 1
    indent = text[line_start:anchor]
    end = anchor + len(FA4_ANCHOR)
    return text[:end] + "\n" + indent + "num_splits=num_splits," + text[end:]


def serve(variant: str, tiles: Path | None, log: Path) -> subprocess.Popen:
    env = os.environ | SERVER_ENV
    if variant in ("tiles", "both"):
        env["VLLM_TUNED_CONFIG_FOLDER"] = str(tiles.parent)
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(SERVE, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    start = time.time()
    while time.time() - start < 1500:
        if process.poll() is not None:
            tail = log.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"the {variant} server exited with {process.returncode} at start: {tail}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", default="stock,tiles,fa4,both,stock")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking-budget", type=int, default=512)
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
    rows = []
    for index, variant in enumerate(variants):
        if status == "unfixed":
            patched = variant in ("fa4", "both")
            source.write_text(fa4_fixed(original) if patched else original, encoding="utf-8")
        log = Path(f"/tmp/server-{index}-{variant}.log")
        try:
            process = serve(variant, tiles, log)
        except RuntimeError as error:
            print(f"SERVER_AB_FAILED {variant}: {error}", flush=True)
            rows.append({"variant": variant, "failed": str(error)[:600]})
            continue
        try:
            for line in moe_config_lines(log):
                print(f"SERVER_AB_MOE {variant} {line}", flush=True)
            post("/v1/chat/completions", {"model": MODEL, "max_tokens": 16, "messages": prompts[0]})
            run_round(variant, "warm-up", prompts, args)
            for round_index in range(args.rounds):
                rows.append(run_round(variant, f"measured-{round_index + 1}", prompts, args) | {"position": index})
        except Exception as error:
            print(f"SERVER_AB_FAILED {variant} during rounds: {error!r}"[:800], flush=True)
            rows.append({"variant": variant, "failed": repr(error)[:600]})
        finally:
            stop(process)
    if status == "unfixed":
        source.write_text(original, encoding="utf-8")
    measured = [row for row in rows if "tokens_per_s" in row]
    by_variant: dict[str, list[float]] = {}
    for row in measured:
        by_variant.setdefault(row["variant"], []).append(row["tokens_per_s"])
    means = {variant: sum(values) / len(values) for variant, values in by_variant.items()}
    stock = means.get("stock")
    summary = {variant: {"tokens_per_s": round(mean, 1), "over_stock": round(mean / stock, 4) if stock else None,
                         "rounds": by_variant[variant]} for variant, mean in means.items()}  # fmt: skip
    print("SERVER_AB_SUMMARY " + json.dumps(summary), flush=True)
    raise SystemExit(0 if measured and not any("failed" in row for row in rows) else 1)


if __name__ == "__main__":
    main()
