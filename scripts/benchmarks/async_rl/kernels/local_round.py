"""run one round of the kernel swarm on one local nvidia gpu with docker: the h100 rounds of H100_CALIBRATION.md, or
any round launch_round.py would start on hf jobs, with no hf, bucket or cloud. a real round needs linux, python3, docker
and the nvidia container toolkit, and refuses any gpu but an h100 sxm (80 gb hbm3) or an h200 without
--allow-any-gpu; --dry-run runs anywhere (windows too, without docker or a gpu) and starts nothing.

usage: python3 local_round.py <name> --candidates a,b --check-json check.json[,more.json] [--controls c,d]
    [--gpu-controls e] [--m 8,30,32,64] [--configs first|all] [--round0] [--roofline] [--candidate-timeout 600]
    [--timeout 60m] [--gpu 0] [--image IMAGE] [--out-dir DIR] [--stock-tuned TABLE.json] [--seed N]
    [--allow-any-gpu] [--dry-run]

the gates are launch_round.checked's, on the rows of every --check-json concatenated unmodified: every named
candidate's rows pass with its current sha256 and cover each config index, every control fails with its
EXPECTED_FAILURE, the breaker cases are the ones checked, at most 6 configs a candidate and 72 a round. the payload is
launch_round.HARNESS, the named files and the cases, copied into a fresh payload/ under the out dir and mounted at
/tmp/payload. stock_tuned.json is not shipped: it holds h200 tiles. --stock-tuned ships the table it names (the h200's
to time stock as the h200 rounds did, or an h100 table from --round0); --round0 runs the tile search on this gpu and
copies its table out as stock_tuned_h100.json. the container runs launch_round's sequence: the cuda selftest, then
with --round0 the tile search, with --round0 or --roofline the read ceiling, then the bench with the seed. its output
streams to the console and round.log. KERNEL_HBM_BYTES_PER_S, when set here, is passed to the harness (pct_hbm's
peak); else the harness divides by this gpu's vendor figure (shapes.hbm_bytes_per_s, since 11959ce5).

the out dir (default candidates/runs/h100/<name>-<stamp>/) ends with round.log, round.json, roofline.json (the roofline
rows), tune_stock.json and stock_tuned_h100.json (--round0), check.json, children/ (each candidate process's stderr),
payload/ and manifest.json: the gpu (name, memory, max clocks, power limit, driver, clocks and temperature before and
after), the image digest, the seed, the peak pct_hbm divided by, the sha256 of every shipped file, the round's wall
time and exit codes.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import launch_round
from shapes import hbm_bytes_per_s

HERE = Path(__file__).resolve().parent
RUNS = HERE / "candidates" / "runs" / "h100"
PAYLOAD = "/tmp/payload"
GPU_FIELDS = ("index", "name", "memory.total", "clocks.max.sm", "clocks.max.memory", "power.limit",
              "driver_version", "uuid", "pci.bus_id")  # fmt: skip
STATE_FIELDS = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "pstate")
# the h100 sxm5's 80 gb of hbm3 as nvidia-smi reports it (81,559 mib), with room for a driver's reserve
H100_SXM_MIB = (79_000, 82_000)
# the vendor's h100 sxm5 limits; a card below them is capped and times slower than the part the plan models
H100_SXM_POWER_W, H100_SXM_SM_MHZ = 700, 1980
PEAK_LINE = re.compile(r"pct_hbm against ([0-9.eE+-]+) bytes/s \((.*)\)")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="lower-case letters, digits and hyphens")
    parser.add_argument("--candidates", default="", help="comma-separated stems")
    parser.add_argument("--check-json", default="check.json", help="one check json, or several comma-separated")
    parser.add_argument("--controls", default="", help="comma-separated stems built to fail")
    parser.add_argument("--gpu-controls", default="", help="comma-separated stems built to fail only on a gpu")
    parser.add_argument("--m", default="8,30,32,64", help="comma-separated batch sizes from 1 to 64")
    parser.add_argument("--configs", default="first", choices=("first", "all"))
    parser.add_argument("--round0", action="store_true", help="the stock tile search, then the read ceiling")
    parser.add_argument("--roofline", action="store_true", help="the read ceiling (roofline.py) before the bench")
    parser.add_argument("--candidate-timeout", type=int, default=600, help="seconds per candidate process")
    parser.add_argument("--timeout", default="60m", help="the whole container: 90s, 60m or 2h")
    parser.add_argument("--gpu", type=int, default=0, help="the one gpu index the container sees")
    parser.add_argument("--image", default=launch_round.SERVER_IMAGE)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--stock-tuned", default="", help="a tuned stock table to ship as stock_tuned.json")
    parser.add_argument("--seed", type=int, default=None, help="the bench's seed (default: random, recorded)")
    parser.add_argument("--allow-any-gpu", action="store_true", help="run on a gpu that is not an h100 sxm or h200")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, the gates and the docker command")
    return parser.parse_args()


def stems_of(text: str) -> list[str]:
    return [s for s in text.split(",") if s]


def seconds(text: str) -> int:
    match = re.fullmatch(r"(\d+)([smh]?)", text)
    if not match:
        raise SystemExit("refused: --timeout is a number of seconds, or of minutes or hours as 60m or 2h")
    return int(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600}[match[2]]


def merged_checks(paths: list[Path]) -> list[dict]:
    """the rows of every check json in order, unmodified, as SWARM.md concatenates per-config checks."""
    rows = []
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"refused: no check json {path}")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise SystemExit(f"refused: {path} is not a list of check rows")
        rows += loaded
    return rows


def tuned_table(text: str) -> Path | None:
    if not text:
        return None
    path = Path(text)
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    rows = table.items() if isinstance(table, dict) else ()
    if not rows or not all(k.isdigit() and isinstance(v, dict) for k, v in rows):
        raise SystemExit(f"refused: {text} is not a tuned stock table (batch size -> tiles)")
    return path


def payload_files(named: list[str], table: Path | None) -> list[tuple[Path, str]]:
    """(source, path in the payload): launch_round's payload without the h200 table, and the table named instead."""
    files = [(HERE / name, name) for name in launch_round.HARNESS]
    files += [(HERE / "candidates" / f"{stem}.py", f"candidates/{stem}.py") for stem in named]
    files += [(path, f"cases/{path.name}") for path in sorted((HERE / "cases").glob("[!_]*.py"))]
    return files + ([(table, "stock_tuned.json")] if table else [])


def job_command(args: argparse.Namespace, stems: list[str], controls: list[str], seed: int, owner: str | None) -> str:
    """launch_round's job, run in the mounted payload; the payload goes back to the caller's user at the end."""
    bench = ["python3", "harness.py", "bench", "--candidates", ",".join(stems), "--controls", ",".join(controls),
             "--m", args.m, "--configs", args.configs, "--seed", str(seed), "--timeout", str(args.candidate_timeout),
             "--out", f"{PAYLOAD}/round.json"]  # fmt: skip
    roofline = args.round0 or args.roofline
    inner = (
        f"set -o pipefail; cd {PAYLOAD} || exit 4; "
        "python3 harness.py selftest --device cuda || exit 3; "
        + (f"{shlex.join(['python3', 'harness.py', 'tune-stock', '--m', args.m])}; tune=$?; " if args.round0 else "tune=-; ")
        + (f"{shlex.join(['python3', 'harness.py', 'roofline', '--device', 'cuda', '--m', args.m])}; " if roofline else "")
        + f"{shlex.join(bench)}; status=$?; "
        f"echo ROUND_JSON_BEGIN; cat {PAYLOAD}/round.json 2>/dev/null; echo; echo ROUND_JSON_END; "
        f"echo STOCK_TUNED_BEGIN; cat {PAYLOAD}/stock_tuned.json 2>/dev/null; echo; echo STOCK_TUNED_END; "
        'echo "TUNE_EXIT $tune"; echo "ROUND_EXIT $status"; exit $status'
    )  # fmt: skip
    return inner if owner is None else f"({inner}); code=$?; chown -R {owner} {PAYLOAD}; exit $code"


def docker_command(args: argparse.Namespace, container: str, payload: Path, command: str) -> list[str]:
    """one gpu, the payload mounted; the image's entrypoint is `vllm serve` (Dockerfile.vllm), so bash replaces it."""
    result = ["docker", "run", "--rm", "--name", container, "--gpus", f"device={args.gpu}", "--ipc=host",
              "--pull", "never", "-v", f"{payload}:{PAYLOAD}", "-w", PAYLOAD, "-e", f"TMPDIR={PAYLOAD}/tmp",
              "-e", "PYTHONUNBUFFERED=1"]  # fmt: skip
    if os.environ.get("KERNEL_HBM_BYTES_PER_S"):
        result += ["-e", f"KERNEL_HBM_BYTES_PER_S={os.environ['KERNEL_HBM_BYTES_PER_S']}"]
    return result + ["--entrypoint", "bash", args.image, "-c", command]


def smi(fields: tuple[str, ...], gpu: int) -> dict[str, str]:
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-i", str(gpu)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if result.returncode != 0 or not result.stdout.strip():
        raise SystemExit(f"refused: nvidia-smi -i {gpu}: {(result.stderr or result.stdout).strip()}")
    values = next(csv.reader([result.stdout.strip().splitlines()[0]], skipinitialspace=True))
    return dict(zip(fields, (v.strip() for v in values), strict=True))


def number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def classify(info: dict[str, str]) -> tuple[str, list[str]]:
    """h100-sxm or h200 (the parts the plan models), else what the gpu is, with the reasons it predicts poorly."""
    name, memory = info["name"], number(info["memory.total"]) or 0.0
    warnings = []
    if "H200" in name and "GH200" not in name:
        kind = "h200"
    elif "H100" in name and "PCIe" in name:
        kind = "h100-pcie"
        warnings.append("H100 PCIe: 114 SMs and 2.0 TB/s of HBM2e against the H200's 132 SMs and 4.8 TB/s; neither the "
                        "fixed part nor the bandwidth part transfers, so it is a poor predictor of the H200")  # fmt: skip
    elif "H100" in name and "NVL" in name:
        kind = "h100-nvl"
        warnings.append("H100 NVL: 94 GB of HBM3 at 3.9 TB/s and a 350-400 W limit; another bandwidth and clock "
                        "behaviour than the SXM part the calibration models, so a poor predictor of the H200")  # fmt: skip
    elif "H100" in name and ("HBM3" in name or "SXM" in name) and H100_SXM_MIB[0] <= memory <= H100_SXM_MIB[1]:
        kind = "h100-sxm"
    else:
        kind = "other"
        warnings.append(f"{name} with {memory:.0f} MiB is not an H100 SXM (80 GB HBM3) or an H200")
        if not os.environ.get("KERNEL_HBM_BYTES_PER_S"):
            warnings.append(f"pct_hbm would divide by shapes.hbm_bytes_per_s's {hbm_bytes_per_s(name):.4g} bytes/s, "
                            "a figure for another part or the H200 fallback; set KERNEL_HBM_BYTES_PER_S")  # fmt: skip
    power, clock = number(info.get("power.limit", "")), number(info.get("clocks.max.sm", ""))
    if kind == "h100-sxm" and power is not None and power < H100_SXM_POWER_W - 10:
        warnings.append(f"power limit {power:.0f} W, below the SXM part's {H100_SXM_POWER_W} W: times run slow")
    if kind == "h100-sxm" and clock is not None and clock < H100_SXM_SM_MHZ:
        warnings.append(f"max sm clock {clock:.0f} MHz, below the SXM part's {H100_SXM_SM_MHZ} MHz")
    return kind, warnings


def loud(lines: list[str]) -> None:
    if lines:
        bar = "!" * 100
        print("\n".join([bar, *(f"!! WARNING: {line}" for line in lines), bar]), file=sys.stderr, flush=True)


def output_of(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def guard(args: argparse.Namespace) -> dict:
    """refuse what would time the wrong gpu, share it, or start a second round; return the gpu's record."""
    if sys.platform != "linux":
        raise SystemExit("refused: a real round runs on linux with docker and the nvidia container toolkit; "
                         "--dry-run runs here")  # fmt: skip
    for tool in ("docker", "nvidia-smi"):
        if shutil.which(tool) is None:
            raise SystemExit(f"refused: no {tool} on PATH")
    info = smi(GPU_FIELDS, args.gpu)
    kind, warnings = classify(info)
    loud(warnings)
    if kind not in ("h100-sxm", "h200") and not args.allow_any_gpu:
        raise SystemExit(f"refused: gpu {args.gpu} is {info['name']} ({kind}); pass --allow-any-gpu to time it anyway")
    busy = output_of(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader",
                      "-i", str(args.gpu)])  # fmt: skip
    if busy:
        raise SystemExit(f"refused: gpu {args.gpu} is running {busy!r}; a shared gpu times both")
    running = output_of(["docker", "ps", "--filter", "name=kernels-", "--format", "{{.Names}}"])
    if running:
        raise SystemExit(f"refused: a kernels round is running ({running}); one gpu at a time")
    image = output_of(["docker", "image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}", args.image])
    if not image:
        raise SystemExit(f"refused: no image {args.image} here; pull it once and keep it: docker pull {args.image}")
    image_id, digests = image.split(" ", 1)
    return info | {"class": kind, "warnings": warnings, "image_id": image_id, "image_digests": json.loads(digests)}


def peak_used(info: dict | None) -> tuple[float | None, str]:
    """the bytes per second the harness will divide pct_hbm by: KERNEL_HBM_BYTES_PER_S, else the gpu's vendor
    figure (harness.peak_hbm since 11959ce5)."""
    if os.environ.get("KERNEL_HBM_BYTES_PER_S"):
        return float(os.environ["KERNEL_HBM_BYTES_PER_S"]), "KERNEL_HBM_BYTES_PER_S"
    if info:
        return hbm_bytes_per_s(info["name"]), f"shapes.hbm_bytes_per_s({info['name']!r})"
    return None, "the gpu's name, read before a real round"


def run_streaming(command: list[str], log: Path, timeout_s: int, container: str) -> tuple[int, bool]:
    """the container's output to the console and the log as it lands; killed at the deadline or on ctrl-c."""
    expired = threading.Event()

    def kill() -> None:
        expired.set()
        subprocess.run(["docker", "kill", container], capture_output=True, check=False)

    timer = threading.Timer(timeout_s, kill)
    with log.open("w", encoding="utf-8") as sink:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace", bufsize=1)  # fmt: skip
        timer.start()
        try:
            for line in child.stdout:
                sys.stdout.write(line)
                sink.write(line)
                sink.flush()
            code = child.wait()
        except KeyboardInterrupt:
            kill()
            child.wait()
            raise
        finally:
            timer.cancel()
    return code, expired.is_set()


def log_rows(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if line.startswith("ROW "):
            try:
                rows.append(json.loads(line[4:]))
            except json.JSONDecodeError:
                continue
    return rows


def collect(payload: Path, out: Path, round0: bool) -> dict:
    """copy the round's results out of the payload and the log; return what they say about the run."""
    found = {}
    if (payload / "round.json").exists():
        shutil.copy2(payload / "round.json", out / "round.json")
        found["round_json"] = "round.json"
    if round0 and (payload / "stock_tuned.json").exists():
        shutil.copy2(payload / "stock_tuned.json", out / "stock_tuned_h100.json")
        found["stock_tuned"] = "stock_tuned_h100.json"
    text = (out / "round.log").read_text(encoding="utf-8", errors="replace")
    rows = log_rows(text)
    for name, kind in (("roofline.json", "roofline"), ("tune_stock.json", "tune-stock")):
        mine = [row for row in rows if row.get("candidate") == kind]
        if mine:
            (out / name).write_text(json.dumps(mine, indent=1), encoding="utf-8")
            found[kind] = name
    (out / "children").mkdir(exist_ok=True)
    for err in sorted((payload / "tmp").glob("bench-one-*.err")):
        shutil.copy2(err, out / "children" / err.name)
        text += "\n" + err.read_text(encoding="utf-8", errors="replace")
    found["peak_lines"] = sorted(set(PEAK_LINE.findall(text)))
    tune = re.findall(r"^TUNE_EXIT (\S+)$", text, flags=re.MULTILINE)
    found["tune_exit"] = tune[-1] if tune else None
    return found


def spent_hours(root: Path) -> float:
    """the gpu hours every local round under root recorded."""
    total = 0.0
    for manifest in root.glob("*/manifest.json"):
        total += json.loads(manifest.read_text(encoding="utf-8")).get("duration_s") or 0.0
    return total / 3600


def main() -> None:
    args = parse()
    if not re.fullmatch(r"[a-z0-9-]+", args.name):
        raise SystemExit("refused: the round's name is lower-case letters, digits and hyphens")
    stems, controls, gpu_controls = stems_of(args.candidates), stems_of(args.controls), stems_of(args.gpu_controls)
    named = stems + controls + gpu_controls
    if not stems or len(set(named)) != len(named):
        raise SystemExit("refused: name each candidate and control once")
    if not re.fullmatch(r"\d+(,\d+)*", args.m) or not all(1 <= int(m) <= 64 for m in args.m.split(",")):
        raise SystemExit("refused: --m is comma-separated batch sizes from 1 to 64")
    if args.round0 and args.stock_tuned:
        raise SystemExit("refused: --round0 searches this gpu's tiles and writes its own table; ship one without it")
    timeout_s, table = seconds(args.timeout), tuned_table(args.stock_tuned)
    check_paths = [Path(p) for p in args.check_json.split(",") if p]
    check_text = json.dumps(merged_checks(check_paths), indent=1)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out_dir) if args.out_dir else RUNS / f"{args.name}-{stamp}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty; a round writes a fresh directory")
    with tempfile.TemporaryDirectory() as scratch:
        merged = Path(scratch) / "check.json"
        merged.write_text(check_text, encoding="utf-8")
        try:
            total = launch_round.checked(stems, controls, gpu_controls, merged, args.configs)
        except SystemExit as error:
            raise SystemExit(f"{error}\n  (the check rows of {', '.join(map(str, check_paths))})") from None
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
    files = payload_files(named, table)
    container = f"kernels-{args.name}-{stamp}"
    owner = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else None
    payload = (out / "payload").resolve()
    command = job_command(args, stems, controls + gpu_controls, seed, owner)
    docker = docker_command(args, container, payload, command)
    print(
        f"gates passed: {len(stems)} candidates, {len(controls) + len(gpu_controls)} controls, {total} configs "
        f"(at most {launch_round.MAX_ROUND_CONFIGS}), m={args.m}, configs {args.configs}, seed {seed}, round0 "
        f"{args.round0}, roofline {args.round0 or args.roofline}, timeout {timeout_s} s, {args.candidate_timeout} s "
        f"a candidate"
    )
    size = sum(source.stat().st_size for source, _ in files)
    print(f"payload: {len(files)} files, {size} bytes, into {payload}")
    search = ", then the tile search writes this gpu's own" if args.round0 else ""
    print(f"stock table: {table if table else f'none: stock times at its default tiles{search}'}")
    print(f"local gpu hours recorded under {RUNS}: {spent_hours(RUNS):.2f}")
    if args.dry_run:
        try:
            info = smi(GPU_FIELDS, args.gpu) if shutil.which("nvidia-smi") else None
        except SystemExit as error:
            info = None
            print(f"gpu: {error}")
        if info:
            kind, warnings = classify(info)
            print(f"gpu {args.gpu}: {info['name']} ({kind}); " + ("; ".join(warnings) or "the guard admits it"))
        else:
            print("gpu: none seen here; a real round first checks that it is an h100 sxm or an h200")
        peak, peak_source = peak_used(info)
        print(f"pct_hbm's peak: {f'{peak:.4g}' if peak else '-'} bytes/s, from {peak_source}")
        if owner is None:
            print("(on linux the job ends by handing the payload back to the calling user with chown)")
        print(f"dry run, nothing started\n{shlex.join(docker)}")
        return
    info = guard(args)
    peak, peak_source = peak_used(info)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(check_text, encoding="utf-8")
    (payload / "tmp").mkdir(parents=True)
    for source, name in files:
        (payload / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, payload / name)
    sha = {name: sha256(payload / name) for _, name in files}
    manifest = {
        "name": args.name, "stamp": stamp, "argv": sys.argv, "host": platform.node(), "gpu": info,
        "gpu_state_before": smi(STATE_FIELDS, args.gpu), "image": args.image, "seed": seed, "m": args.m,
        "configs": args.configs, "configs_total": total, "round0": args.round0,
        "roofline": args.round0 or args.roofline, "candidate_timeout_s": args.candidate_timeout,
        "timeout_s": timeout_s, "candidates": {s: sha[f"candidates/{s}.py"] for s in stems},
        "controls": {s: sha[f"candidates/{s}.py"] for s in controls},
        "gpu_controls": {s: sha[f"candidates/{s}.py"] for s in gpu_controls},
        "harness": {name: sha[name] for name in launch_round.HARNESS},
        "cases": {name: digest for name, digest in sha.items() if name.startswith("cases/")},
        "stock_tuned": {"source": str(table), "sha256": sha["stock_tuned.json"]} if table else None,
        "check_json": [{"path": str(p), "sha256": sha256(p)} for p in check_paths],
        "peak_hbm_bytes_per_s": peak, "peak_source": peak_source,
        "docker": shlex.join(docker), "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "duration_s": None, "exit": None,
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    start = time.monotonic()
    try:
        code, expired = run_streaming(docker, out / "round.log", timeout_s, container)
    finally:
        manifest["duration_s"] = time.monotonic() - start
        manifest["ended_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if expired and owner:
        # a killed job never reached its own chown
        subprocess.run(["docker", "run", "--rm", "-v", f"{payload}:{PAYLOAD}", "--entrypoint", "chown", args.image,
                        "-R", owner, PAYLOAD], capture_output=True, check=False)  # fmt: skip
    found = collect(payload, out, args.round0)
    printed = {float(value) for value, _ in found["peak_lines"]}
    if len(printed) == 1 and printed != {peak}:
        loud([f"the harness divided pct_hbm by {printed} bytes/s, not the expected {peak}; the manifest records it"])
        manifest["peak_hbm_bytes_per_s"], manifest["peak_source"] = printed.pop(), "the harness's own line"
    manifest |= {"exit": code, "timed_out": expired, "outputs": found, "gpu_state_after": smi(STATE_FIELDS, args.gpu)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"round {'timed out after ' + str(timeout_s) + ' s' if expired else 'exit ' + str(code)}; "
          f"{manifest['duration_s'] / 60:.1f} min; results in {out}; local gpu hours: {spent_hours(RUNS):.2f}")  # fmt: skip
    raise SystemExit(code if not expired else 124)


if __name__ == "__main__":
    main()
