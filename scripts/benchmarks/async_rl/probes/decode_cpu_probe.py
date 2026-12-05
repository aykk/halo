"""what slows a rollout server's decode: the host's load, or the log-probs the trainer asks for. runs beside a healthy
vllm server, in its container, on the standard library alone, so any harness can ship it as one file.

usage: python decode_cpu_probe.py [--port 8000] [--server-pid PID] [--prompts-file chats.json] [--episodes 32]
                                  [--max-tokens 1024] [--server-cores 4] [--burners N] [--no-load]

each round is one wave of two-turn episodes at temperature 1.0 and top_p 1.0 (modal_spec_bench.py's episode) and
prints DECODE_CPU with its tokens/s, the cores each server process used and the gpus' mean utilization:
  warm-up       left out of the summary
  alone         the server and nothing else
  logprobs      every episode asks a log-prob for each sampled token
  logprobs-one  one episode asks: a cost the engine pays per batch stays, a cost it pays per request goes
  trainer       the trainer's capture fields (logprobs, top_logprobs 0, return_token_ids)
  contended     a busy process on every core, as a trainer sharing the host (not under --no-load)
  pinned        the same busy processes kept off the server's own cores (not under --no-load)
  alone-again   the spread between identical rounds
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET, CONFIG = "4yk/code-contests-codeforces-verifiable-rl", "r1500-2600"
FEEDBACK = "Your program failed on test 1 (wrong answer). Find the bug and send a corrected full solution."
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"]


def post(port: int, path: str, body: dict, timeout: float = 900) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def codeforces_prompts(count: int) -> list[list[dict]]:
    """the first rows' problems as one-message chats, through the hub's public rows api: no token, no install."""
    url = (
        f"https://datasets-server.huggingface.co/rows?dataset={DATASET}&config={CONFIG}&split=train"
        f"&offset=0&length={count}"
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        rows = json.loads(response.read())["rows"]
    return [[{"role": "user", "content": row["row"]["prompt"]}] for row in rows]


def stat_fields(pid: int) -> list[str]:
    """/proc/<pid>/stat from the state field on: the command name before it may hold spaces and parentheses."""
    text = Path(f"/proc/{pid}/stat").read_text()
    return text[text.rindex(")") + 2 :].split()


def find_server() -> int:
    """the oldest process whose command line runs `vllm serve`."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            words = Path(f"/proc/{entry}/cmdline").read_bytes().split(b"\0")
        except OSError:
            # a process that ended between the listing and the read
            continue
        if b"serve" in words and any(word.endswith(b"vllm") for word in words):
            found.append(int(entry))
    if not found:
        raise SystemExit("DECODE_CPU_FAILED no `vllm serve` process in this container: pass --server-pid")
    return min(found)


def server_processes(root: int) -> dict[int, str]:
    """the server's process and every descendant (api server, engine core, tp workers), each with its command name."""
    parents, names = {}, {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            parents[int(entry)] = int(stat_fields(int(entry))[1])
            names[int(entry)] = Path(f"/proc/{entry}/comm").read_text().strip()
        except OSError:
            # a process that ended between the listing and the read
            continue
    if root not in names:
        raise SystemExit(f"DECODE_CPU_FAILED no process {root} in this container")
    family = {root}
    while True:
        children = {pid for pid, parent in parents.items() if parent in family} - family
        if not children:
            return {pid: names[pid] for pid in sorted(family)}
        family |= children


def cpu_seconds(pids: dict[int, str]) -> dict[int, float]:
    """user plus system time of each process so far, every thread of it included."""
    ticks = os.sysconf("SC_CLK_TCK")
    used = {}
    for pid in pids:
        fields = stat_fields(pid)
        used[pid] = (int(fields[11]) + int(fields[12])) / ticks
    return used


def set_affinity(pids: dict[int, str], cores: set[int]) -> None:
    """every thread of every process: a thread started later inherits its creator's cores."""
    for pid in pids:
        for thread in os.listdir(f"/proc/{pid}/task"):
            os.sched_setaffinity(int(thread), cores)


def mean_gpu_utilization(sampler: subprocess.Popen | None) -> dict[str, int] | None:
    """each gpu's mean utilization over the sampler's life, which this ends; None without a sampler or a sample."""
    if sampler is None:
        return None
    sampler.terminate()
    samples: dict[str, list[float]] = {}
    for line in sampler.communicate()[0].splitlines():
        index, _, value = line.partition(",")
        if value.strip().isdigit():
            samples.setdefault(index.strip(), []).append(float(value))
    return {index: round(sum(values) / len(values)) for index, values in samples.items()} or None


def episode(port: int, model: str, prompt: list[dict], max_tokens: int, capture: dict) -> int:
    """one two-turn episode, `capture` added to both requests; the tokens it generated."""
    sampling = {"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 1.0} | capture
    first = post(port, "/v1/chat/completions", sampling | {"messages": prompt})
    reply = first["choices"][0]["message"].get("content") or ""
    history = [*prompt, {"role": "assistant", "content": reply}, {"role": "user", "content": FEEDBACK}]
    second = post(port, "/v1/chat/completions", sampling | {"messages": history})
    return first["usage"]["completion_tokens"] + second["usage"]["completion_tokens"]


def run_round(
    label: str, args: argparse.Namespace, work: list[list[dict]], pids: dict[int, str], capture: list[dict]
) -> dict:
    """one wave of `work`; `capture` holds each episode's extra request fields, the last one repeated."""
    captures = [capture[min(index, len(capture) - 1)] for index in range(len(work))]
    # one sampler process for the round: a new nvidia-smi each second would load a core of its own
    sampler = subprocess.Popen(GPU_QUERY, stdout=subprocess.PIPE, text=True) if shutil.which(GPU_QUERY[0]) else None
    before, start = cpu_seconds(pids), time.time()
    with ThreadPoolExecutor(len(work)) as pool:
        jobs = zip(work, captures, strict=True)
        tokens = sum(pool.map(lambda job: episode(args.port, args.model, job[0], args.max_tokens, job[1]), jobs))
    wall = time.time() - start
    after = cpu_seconds(pids)
    result = {
        "round": label,
        "episodes": len(work),
        "wall_s": round(wall, 1),
        "tokens": tokens,
        "tokens_per_s": round(tokens / wall, 1),
        "server_cores": {f"{pids[pid]}:{pid}": round((after[pid] - before[pid]) / wall, 2) for pid in pids},
        "gpu_util": mean_gpu_utilization(sampler),
    }
    print("DECODE_CPU " + json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="cpu contention probe for one rollout server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--server-pid", type=int, default=0, help="default: the oldest `vllm serve` process")
    parser.add_argument("--prompts-file", default="", help="a json list of chats; default: codeforces rows")
    parser.add_argument("--prompts", type=int, default=4, help="codeforces rows to fetch without --prompts-file")
    parser.add_argument("--episodes", type=int, default=32, help="episodes at once, about what one rerun engine holds")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--server-cores", type=int, default=4, help="cores the pinned round gives the server")
    parser.add_argument("--burners", type=int, default=0, help="busy processes; default: one per core")
    parser.add_argument("--no-load", action="store_true", help="leave the contended and pinned rounds out")
    args = parser.parse_args()

    cores = sorted(os.sched_getaffinity(0))
    if not 0 < args.server_cores < len(cores):
        raise SystemExit(f"DECODE_CPU_FAILED --server-cores {args.server_cores} leaves no core of {len(cores)} free")
    own, rest = set(cores[-args.server_cores :]), set(cores[: -args.server_cores])
    if args.prompts_file:
        prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    else:
        prompts = codeforces_prompts(args.prompts)
    work = [prompts[index % len(prompts)] for index in range(args.episodes)]
    pids = server_processes(args.server_pid or find_server())
    burner_count = args.burners or len(cores)
    print(
        f"DECODE_CPU_SETUP cores {len(cores)} server_cores {sorted(own)} burners {burner_count} "
        f"gpu_sampling {bool(shutil.which(GPU_QUERY[0]))} server {json.dumps(pids)}",
        flush=True,
    )

    plain, logprobs = {}, {"logprobs": True}
    run_round("warm-up", args, work, pids, [plain])
    results = [
        run_round("alone", args, work, pids, [plain]),
        run_round("logprobs", args, work, pids, [logprobs]),
        run_round("logprobs-one", args, work, pids, [logprobs, plain]),
        run_round("trainer", args, work, pids, [logprobs | {"top_logprobs": 0, "return_token_ids": True}]),
    ]
    if not args.no_load:
        burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(burner_count)]
        try:
            results.append(run_round("contended", args, work, pids, [plain]))
            set_affinity(pids, own)
            for burner in burners:
                os.sched_setaffinity(burner.pid, rest)
            results.append(run_round("pinned", args, work, pids, [plain]))
        finally:
            for burner in burners:
                burner.kill()
            set_affinity(pids, set(cores))
    results.append(run_round("alone-again", args, work, pids, [plain]))
    alone = (results[0]["tokens_per_s"] + results[-1]["tokens_per_s"]) / 2
    summary = {result["round"]: round(result["tokens_per_s"] / alone, 3) for result in results}
    print(f"DECODE_CPU_SUMMARY {json.dumps(summary)} of the mean alone round", flush=True)


if __name__ == "__main__":
    main()
