"""screen gemma 4 speculative decoding on one rollout server before a trainer run pays for it: one modal container
with the server image's files, run as one_node.sh runs them, on 2 h200s (the rerun's tp 2 server), the same
`vllm serve` flags as launch_aa.py's gemma servers, and rounds of two-turn episodes at the rollouts' sampling, in
the order plain, draft, plain.

usage: python modal_spec_bench.py [--prompts 4] [--generations 8] [--draft-tokens 3] [--max-tokens 1024]
                                  [--extra "<more vllm serve flags, every round>"] [--timeout 25]

a round is prompts x generations episodes at once (4 x 8 = 32, about what each rerun engine holds), every
episode a first turn on a codeforces prompt and a second after a fixed failing-test reply, at temperature 1.0 and
top_p 1.0. plain keeps prefix caching on, as the rerun does; the draft round turns it off, as speculation needs
(agent-docs/infrastructure/rollout-servers.md, "Prefix caching"), so the lost cache counts against the draft.
each round prints SPEC_BENCH with its wall seconds, generated tokens, tokens/s and, under the draft, the accepted
share of drafted tokens. the container's timeout caps the spend: 2 h200s for --timeout minutes at most.

--cpu-probe runs probes/decode_cpu_probe.py beside one plain server instead, in 32 cores as a modal_aa.py job
gets, and prints the container's cpu quota and throttling around it; --probe-args "..." passes flags to the probe.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CRANE = (
    "https://github.com/google/go-containerregistry/releases/latest/download/go-containerregistry_Linux_x86_64.tar.gz"
)
# the server image's files, unpacked as one_node.sh runs them: modal reads no python version from the server image
ROOT = "/opt/vllm-root"
PACKAGES = f"{ROOT}/usr/local/lib/python3.12/dist-packages"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DRAFT = "google/gemma-4-26B-A4B-it-assistant"
DATASET, CONFIG = "4yk/code-contests-codeforces-verifiable-rl", "r1500-2600"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
FEEDBACK = "Your program failed on test 1 (wrong answer). Find the bug and send a corrected full solution."
PORT = 8000

# modal_aa.py's image, so modal reuses its build: the trainer image with the server image's files under ROOT
image = modal.Image.from_registry(TRAINER_IMAGE).run_commands(
    "mkdir -p /opt/vllm-root /tmp/crane",
    f"curl -fsSL {CRANE} | tar -xz -C /tmp/crane crane",
    f"/tmp/crane/crane export {SERVER_IMAGE} - | tar -x -C /opt/vllm-root; test -x /opt/vllm-root/usr/bin/python3.12",
    "rm -rf /tmp/crane",
)
app = modal.App("halo-spec-bench", image=image)


def option(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def post(path: str, body: dict, timeout: float = 900) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def spec_counters() -> tuple[float, float]:
    """accepted and drafted tokens so far, from the server's prometheus page; zeros without a draft."""
    text = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30).read().decode()
    totals = {"accepted": 0.0, "drafted": 0.0}
    for line in text.splitlines():
        if line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            totals["accepted"] += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total"):
            totals["drafted"] += float(line.rsplit(" ", 1)[1])
    return totals["accepted"], totals["drafted"]


def serve(flags: list[str]) -> subprocess.Popen:
    command = [
        f"{ROOT}/usr/bin/python3.12", f"{ROOT}/usr/local/bin/vllm", "serve", MODEL, "--revision", REVISION,
        "--port", str(PORT), "--tensor-parallel-size", "2",
        "--dtype", "auto", "--weight-transfer-config", '{"backend":"nccl"}', "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs", "--moe-backend", "triton", "--gpu-memory-utilization", "0.85",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--chat-template", "/tmp/gemma4.jinja", *flags,
    ]  # fmt: skip
    # one_node.sh's SERVER_ENV: the server image's interpreter and packages by their real paths
    env = os.environ | {
        "PYTHONHOME": f"{ROOT}/usr",
        "PYTHONPATH": f"{ROOT}/opt/vllm_patches:{ROOT}/opt/nccl_compat:{PACKAGES}",
        "PATH": f"{PACKAGES}/vllm:{ROOT}/usr/local/cuda/bin:{os.environ['PATH']}",
        "CUDA_HOME": f"{ROOT}/usr/local/cuda",
        "LD_LIBRARY_PATH": f"{ROOT}/usr/local/cuda/lib64",
        "VLLM_NCCL_SO_PATH": f"{PACKAGES}/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "NCCL_P2P_LEVEL": "NVL",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
    }
    process = subprocess.Popen(command, env=env, start_new_session=True)
    start = time.time()
    while time.time() - start < 900:
        if process.poll() is not None:
            raise SystemExit(f"SPEC_BENCH_FAILED the server exited with {process.returncode} at start")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            print(f"SPEC_BENCH_READY {round(time.time() - start)} s {' '.join(flags)}", flush=True)
            return process
        except OSError:
            time.sleep(5)
    raise SystemExit("SPEC_BENCH_FAILED the server was not healthy in 900 s")


def episode(prompt: list[dict], max_tokens: int) -> int:
    """one two-turn episode; the tokens it generated."""
    sampling = {"model": MODEL, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 1.0}
    first = post("/v1/chat/completions", sampling | {"messages": prompt})
    reply = first["choices"][0]["message"].get("content") or ""
    history = [*prompt, {"role": "assistant", "content": reply}, {"role": "user", "content": FEEDBACK}]
    second = post("/v1/chat/completions", sampling | {"messages": history})
    return first["usage"]["completion_tokens"] + second["usage"]["completion_tokens"]


def run_round(label: str, prompts: list[list[dict]], generations: int, max_tokens: int) -> dict:
    # a short request first, so the round times decode, not the first call's warm-up
    post("/v1/chat/completions", {"model": MODEL, "max_tokens": 16, "messages": prompts[0]})
    work = [prompt for prompt in prompts for _ in range(generations)]
    accepted0, drafted0 = spec_counters()
    start = time.time()
    with ThreadPoolExecutor(len(work)) as pool:
        tokens = sum(pool.map(lambda prompt: episode(prompt, max_tokens), work))
    wall = time.time() - start
    accepted, drafted = spec_counters()
    result = {
        "round": label,
        "episodes": len(work),
        "wall_s": round(wall, 1),
        "tokens": tokens,
        "tokens_per_s": round(tokens / wall, 1),
        "accepted_share": round((accepted - accepted0) / (drafted - drafted0), 3) if drafted > drafted0 else None,
    }
    print("SPEC_BENCH " + json.dumps(result), flush=True)
    return result


@app.function(gpu="H200:2", cpu=16, memory=131072, timeout=60 * 60)
def bench(template: str, prompts: list, generations: int, draft_tokens: int, max_tokens: int, extra: list) -> list:
    Path("/tmp/gemma4.jinja").write_text(template, encoding="utf-8")
    draft = json.dumps({"method": "mtp", "model": DRAFT, "num_speculative_tokens": draft_tokens})
    rounds = [
        ("plain", ["--enable-prefix-caching", *extra]),
        ("draft", ["--no-enable-prefix-caching", "--speculative-config", draft, *extra]),
        ("plain-again", ["--enable-prefix-caching", *extra]),
    ]
    results = []
    for label, flags in rounds:
        process = serve(flags)
        try:
            results.append(run_round(label, prompts, generations, max_tokens))
        finally:
            os.killpg(process.pid, 15)
            process.wait(timeout=120)
            # the workers hold the gpus a moment after the server exits
            time.sleep(10)
    plain = (results[0]["tokens_per_s"] + results[2]["tokens_per_s"]) / 2
    print(f"SPEC_BENCH_RATIO {results[1]['tokens_per_s'] / plain:.3f} draft over mean plain", flush=True)
    return results


def cgroup_cpu() -> str:
    """the container's cpu quota and throttling so far, which core affinity alone does not bound."""
    parts = []
    for name in ("cpu.max", "cpu.stat"):
        try:
            parts.append(f"{name}: " + " ".join(Path(f"/sys/fs/cgroup/{name}").read_text().split()))
        except OSError:
            parts.append(f"{name}: unreadable")
    return f"affinity {len(os.sched_getaffinity(0))} cores, " + "; ".join(parts)


@app.function(gpu="H200:2", cpu=32, memory=131072, timeout=60 * 60)
def cpu_probe(template: str, probe: str, prompts: list, max_tokens: int, extra: list, probe_args: list) -> int:
    """probes/decode_cpu_probe.py beside one plain server, in the 32 cores a modal_aa.py job is granted."""
    Path("/tmp/gemma4.jinja").write_text(template, encoding="utf-8")
    Path("/tmp/decode_cpu_probe.py").write_text(probe, encoding="utf-8")
    Path("/tmp/chats.json").write_text(json.dumps(prompts), encoding="utf-8")
    process = serve(["--enable-prefix-caching", *extra])
    try:
        print(f"CPU_PROBE_CGROUP before {cgroup_cpu()}", flush=True)
        command = [sys.executable, "/tmp/decode_cpu_probe.py", "--port", str(PORT), "--server-pid", str(process.pid)]
        code = subprocess.run(
            [*command, "--prompts-file", "/tmp/chats.json", "--max-tokens", str(max_tokens), *probe_args], check=False
        ).returncode
        print(f"CPU_PROBE_CGROUP after {cgroup_cpu()}", flush=True)
        return code
    finally:
        os.killpg(process.pid, 15)
        process.wait(timeout=120)


def codeforces_prompts(count: int) -> list[list[dict]]:
    """the first rows' problems as one-message chats, through the hub's public rows api: no token, no datasets install."""
    url = (
        f"https://datasets-server.huggingface.co/rows?dataset={DATASET}&config={CONFIG}&split=train"
        f"&offset=0&length={count}"
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        rows = json.loads(response.read())["rows"]
    return [[{"role": "user", "content": row["row"]["prompt"]}] for row in rows]


def main() -> None:
    repo = Path(__file__).resolve().parents[4]
    prompts = codeforces_prompts(int(option("--prompts", "4")))
    timeout = int(option("--timeout", "25")) * 60
    if "--cpu-probe" in sys.argv:
        probe = (Path(__file__).resolve().parents[1] / "probes" / "decode_cpu_probe.py").read_text(encoding="utf-8")
        template = (repo / TEMPLATE).read_text(encoding="utf-8")
        extra = option("--extra", "").split()
        print(f"cpu probe: {len(prompts)} prompts, cap {timeout // 60} min")
        with modal.enable_output(), app.run():
            code = cpu_probe.with_options(timeout=timeout).remote(
                template, probe, prompts, int(option("--max-tokens", "1024")), extra, option("--probe-args", "").split()
            )
        print(f"CPU_PROBE_EXIT {code}")
        raise SystemExit(code)
    args = (
        (repo / TEMPLATE).read_text(encoding="utf-8"),
        prompts,
        int(option("--generations", "8")),
        int(option("--draft-tokens", "3")),
        int(option("--max-tokens", "1024")),
        option("--extra", "").split(),
    )
    print(
        f"spec bench: {len(prompts)} prompts x {args[2]} generations, {args[3]} draft tokens, cap {timeout // 60} min"
    )
    with modal.enable_output(), app.run():
        results = bench.with_options(timeout=timeout).remote(*args)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
