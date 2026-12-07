"""start one gpu round of the kernel swarm on hf jobs: one h200 in the stock vllm server image. it spends money, so it
refuses to start without --confirm-spend, and only for candidates whose current files passed a cpu check; the swarm's
agents never run it.

usage: python launch_round.py <name> --candidates a,b --check-json check.json [--controls c,d] [--gpu-controls e]
    [--m 8,30,32,64] [--roofline]
    [--configs first|all] [--round0] [--timeout 40m] [--candidate-timeout 600] [--dry-run] --confirm-spend

check.json comes from `harness.py check --candidates a,b,c,d --out check.json` on the same files: every row of every
named candidate must pass and carry the file's current sha256, every control (a candidate built to fail) must fail,
every gpu control (built to fail only where the gpu can show it, such as a cuda graph replay) must pass on cpu,
and the breaker cases must be the ones checked. the payload holds the harness, stock_tuned.json when it exists, the
named files and the cases, nothing else. the job runs the cuda selftest, then (with --round0) the stock tile search,
then (with --round0 or --roofline) the measured read ceiling of roofline.py, then the bench with a held-out seed (it runs without the tuned table if the search failed; the search's own status is
printed as TUNE_EXIT); ROW lines stream as results land, and the log ends with the rows as json between
ROUND_JSON_BEGIN and ROUND_JSON_END, the tuned table between STOCK_TUNED_BEGIN and STOCK_TUNED_END, and the bench's own
exit status. read it with `hf jobs logs <id>`. at $5 an hour for one h200, the 40-minute cap is at most $3.33.
"""

import ast
import base64
import hashlib
import io
import json
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# the hf cli on PATH first: an old huggingface_hub in this interpreter may not know jobs run --name
HF = [shutil.which("hf")] if shutil.which("hf") else [sys.executable, "-m", "huggingface_hub.cli.hf"]
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
UNPACK = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"
HARNESS = (
    "harness.py",
    "inputs.py",
    "reference.py",
    "shapes.py",
    "stock.py",
    "triton_noise.py",
    "selftest_kernels.py",
    "roofline.py",
)
MAX_CONFIGS, MAX_ROUND_CONFIGS = 6, 72


def option(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def checked(
    stems: list[str], controls: list[str], gpu_controls: list[str], check_json: Path, configs_mode: str
) -> int:
    """the configs the round will time, after proving every named file was checked as it is now: candidates passed,
    controls failed, and the breaker cases are the ones that check ran."""
    rows = json.loads(check_json.read_text(encoding="utf-8"))
    cases = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((HERE / "cases").glob("[!_]*.py"))}
    if any(row.get("cases_sha256", cases) != cases for row in rows):
        raise SystemExit("refused: the breaker cases changed since the check; check again")
    for stem in controls:
        path = HERE / "candidates" / f"{stem}.py"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        mine = [row for row in rows if row.get("file") == path.name and row.get("sha256") == digest]
        expected = expected_failure(path)
        if not mine or not expected:
            raise SystemExit(f"refused: control {stem} has no check of its current file or no EXPECTED_FAILURE")
        if any(row.get("pass") or expected not in f"{row.get('set', '')} {row.get('reason', '')}" for row in mine):
            raise SystemExit(f"refused: control {stem} did not fail with {expected!r} in the check")
    total = len(controls)
    for stem in stems + gpu_controls:
        path = HERE / "candidates" / f"{stem}.py"
        if not re.fullmatch(r"[a-z0-9_]+", stem) or not path.exists():
            raise SystemExit(f"refused: no candidate file for {stem!r}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        mine = [row for row in rows if row.get("file") == path.name]
        if not mine or any(not row.get("pass") or row.get("sha256") != digest for row in mine):
            raise SystemExit(f"refused: {stem} has no passing check of its current file in {check_json}")
        configs = max(int(row.get("n_configs", 1)) for row in mine)
        if {row.get("config_index") for row in mine} != set(range(configs)):
            raise SystemExit(
                f"refused: {stem} has {configs} configs but {check_json} does not check each exactly as it is"
            )
        if configs > MAX_CONFIGS:
            raise SystemExit(f"refused: {stem} has {configs} configs (at most {MAX_CONFIGS})")
        total += 1 if configs_mode == "first" else configs
    if total > MAX_ROUND_CONFIGS:
        raise SystemExit(f"refused: {total} configs in one round (at most {MAX_ROUND_CONFIGS})")
    return total


def expected_failure(path: Path) -> str | None:
    """a control's EXPECTED_FAILURE, read from its source without running it."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "EXPECTED_FAILURE" for t in node.targets):
            return node.value.value if isinstance(node.value, ast.Constant) else None
    return None


def payload_b64(stems: list[str]) -> str:
    """the harness, the tuned stock table, the named files and every breaker case, as one string, so no bucket or
    secret ships them."""
    files = [HERE / name for name in HARNESS] + [HERE / "candidates" / f"{stem}.py" for stem in stems]
    files += [HERE / "stock_tuned.json"] if (HERE / "stock_tuned.json").exists() else []
    files += sorted((HERE / "cases").glob("[!_]*.py")) if (HERE / "cases").exists() else []
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(HERE)))
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        raise SystemExit(__doc__)
    dry_run = "--dry-run" in sys.argv
    if not dry_run and "--confirm-spend" not in sys.argv:
        raise SystemExit("refused: a round costs money; pass --confirm-spend (or --dry-run)")
    name = sys.argv[1]
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise SystemExit("refused: the round's name is lower-case letters, digits and hyphens")
    stems = [s for s in option("--candidates", "").split(",") if s]
    controls = [s for s in option("--controls", "").split(",") if s]
    gpu_controls = [s for s in option("--gpu-controls", "").split(",") if s]
    if not stems or len(set(stems + controls + gpu_controls)) != len(stems + controls + gpu_controls):
        raise SystemExit("refused: name each candidate and control once")
    batch = option("--m", "8,30,32,64")
    if not re.fullmatch(r"\d+(,\d+)*", batch) or not all(1 <= int(m) <= 64 for m in batch.split(",")):
        raise SystemExit("refused: --m is comma-separated batch sizes from 1 to 64")
    round0 = "--round0" in sys.argv
    roofline = round0 or "--roofline" in sys.argv
    configs_mode = option("--configs", "first")
    if configs_mode not in ("first", "all"):
        raise SystemExit("refused: --configs is first or all")
    total = checked(stems, controls, gpu_controls, Path(option("--check-json", "check.json")), configs_mode)
    seed = secrets.randbelow(2**31)
    named = stems + controls + gpu_controls
    bench = ["python3", "harness.py", "bench", "--candidates", ",".join(stems),
             "--controls", ",".join(controls + gpu_controls),
             "--m", batch, "--configs", configs_mode,
             "--seed", str(seed), "--timeout", option("--candidate-timeout", "600"), "--out", "/tmp/payload/round.json"]  # fmt: skip
    command = (
        f"set -o pipefail; {UNPACK} || exit 4; cd /tmp/payload || exit 4; "
        "python3 harness.py selftest --device cuda || exit 3; "
        + (f"{shlex.join(['python3', 'harness.py', 'tune-stock', '--m', batch])}; tune=$?; " if round0 else "tune=-; ")
        + (
            f"{shlex.join(['python3', 'harness.py', 'roofline', '--device', 'cuda', '--m', batch])}; "
            if roofline
            else ""
        )
        + f"{shlex.join(bench)}; status=$?; "
        "echo ROUND_JSON_BEGIN; cat /tmp/payload/round.json 2>/dev/null; echo; echo ROUND_JSON_END; "
        "echo STOCK_TUNED_BEGIN; cat /tmp/payload/stock_tuned.json 2>/dev/null; echo; echo STOCK_TUNED_END; "
        'echo "TUNE_EXIT $tune"; echo "ROUND_EXIT $status"; exit $status'
    )
    with tempfile.TemporaryDirectory() as scratch:
        # an env file, as windows caps a command line at 32k characters
        env_file = Path(scratch) / "round.env"
        env_file.write_text(f"PAYLOAD_B64={payload_b64(named)}", encoding="ascii")
        args = [
            "jobs", "run", "--detach", "--name", f"kernels-{name}", "--flavor", "h200",
            "--timeout", option("--timeout", "40m"), "--env-file", str(env_file), SERVER_IMAGE, "--",
            "bash", "-c", command,
        ]  # fmt: skip
        print(
            f"{len(stems)} candidates, {len(controls) + len(gpu_controls)} controls, {total} configs, m={batch}, "
            f"seed {seed}, round0 {round0}"
        )
        if dry_run:
            print(f"dry run, nothing started; payload {env_file.stat().st_size} bytes\nhf {' '.join(args)}")
            return
        result = subprocess.run(HF + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(line for line in result.stdout.splitlines() if "_B64" not in line))
    if result.returncode != 0:
        print("\n".join(line for line in result.stderr.splitlines() if "_B64" not in line), file=sys.stderr)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
