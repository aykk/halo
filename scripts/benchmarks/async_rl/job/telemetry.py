"""a launch's timing beside its log: the startup phases a fixed cost hides in, and how loaded the engines run.

usage: python3 telemetry.py stamp < log > log.ts              (each line behind its arrival time)
       python3 telemetry.py startup <log.ts> <launch start>    (seconds from the start to each phase's first line)
       python3 telemetry.py sample <host> <servers> > trace    (every 5 s: each engine's running, waiting, kv, tokens)
       python3 telemetry.py engines <trace> [from] [to]        (the trace summed up over a window of epoch seconds)
"""

import re
import sys
import time
import urllib.request
from pathlib import Path

# the first line of each phase, in the order a launch reaches them
PHASES = {
    "python": r".",
    "engines_up": r"server is up",
    "training": r"Starting .* training",
    "prefetch": r"Prefetch thread started",
    "step_1": r"'loss'",
}
METRICS = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv": "vllm:kv_cache_usage_perc",
    "tokens": "vllm:generation_tokens_total",
}


def stamp() -> None:
    for line in sys.stdin:
        sys.stdout.write(f"{time.time():.1f} {line}")
        sys.stdout.flush()


def startup(path: str, start: float) -> None:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    found = {}
    for line in lines:
        stamp_text, _, text = line.partition(" ")
        for name, pattern in PHASES.items():
            if name not in found and re.search(pattern, text):
                found[name] = float(stamp_text) - start
    end = float(lines[-1].partition(" ")[0]) - start if lines else 0.0
    print(" ".join(f"{name}={found[name]:.0f}" for name in PHASES if name in found) + f" end={end:.0f}")


def scrape(url: str) -> dict[str, float]:
    values = dict.fromkeys(METRICS, 0.0)
    try:
        text = urllib.request.urlopen(url, timeout=3).read().decode()
    except OSError:
        return values
    for line in text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        for key, metric in METRICS.items():
            if name == metric:
                values[key] += float(line.rsplit(" ", 1)[1])
    return values


def sample(host: str, servers: int) -> None:
    while True:
        engines = [scrape(f"http://{host}:{8000 + n}/metrics") for n in range(servers)]
        row = " ".join(f"{e['running']:.0f}/{e['waiting']:.0f}/{e['kv']:.3f}/{e['tokens']:.0f}" for e in engines)
        print(f"{time.time():.1f} {row}", flush=True)
        time.sleep(5)


def engines(path: str, start: float = 0.0, end: float = float("inf")) -> None:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stamp_text, *cells = line.split()
        if start <= float(stamp_text) <= end:
            rows.append((float(stamp_text), [[float(v) for v in cell.split("/")] for cell in cells]))
    busy = [(t, cells) for t, cells in rows if any(cell[0] > 0 for cell in cells)]
    if len(busy) < 2:
        print("samples 0")
        return
    running = [cell[0] for _, cells in busy for cell in cells]
    seconds = busy[-1][0] - busy[0][0]
    tokens = sum(last[3] - first[3] for first, last in zip(busy[0][1], busy[-1][1], strict=True))
    print(
        f"samples {len(busy)} busy_s {seconds:.0f} running_mean {sum(running) / len(running):.1f} "
        f"running_max {max(running):.0f} waiting_max {max(cell[1] for _, cells in busy for cell in cells):.0f} "
        f"kv_max {max(cell[2] for _, cells in busy for cell in cells):.3f} tokens_per_s {tokens / seconds:.0f}"
    )


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "stamp":
        stamp()
    elif command == "startup":
        startup(args[0], float(args[1]))
    elif command == "sample":
        sample(args[0], int(args[1]))
    else:
        engines(args[0], *(float(arg) for arg in args[1:3]))
