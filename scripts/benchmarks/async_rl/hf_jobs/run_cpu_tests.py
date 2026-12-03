"""run halo's cpu gates for this checkout on an hf cpu job: the public base tree plus this checkout's diff under
halo/, tests/, agent-docs/ and scripts/, then ruff and pytest in the halo image.

usage: python run_cpu_tests.py [--detach] [--base-only] [--job-timeout 120m] <pytest paths and options>

--detach prints the job id and returns; read the result later with `hf jobs logs <id>`.
--base-only runs pytest on the untouched base, the control a failure is compared with.
"""

import base64
import gzip
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# docs and scripts ship too: the conventions tests read both
CODE_PATHS = ("halo", "tests", "agent-docs", "scripts")
# one environment string holds the overlay, and linux caps a single string at 128 KiB
OVERLAY_LIMIT = 100_000


def git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()


def changed_files(base: str) -> list[str]:
    untracked = git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    if untracked:
        raise SystemExit(f"a diff carries no untracked file, add these first: {untracked}")
    return git("diff", "--name-only", "--diff-filter=d", base, "--", *CODE_PATHS)


def overlay_b64(base: str) -> str:
    # a diff, not the files: one doc page alone outgrows the limit
    command = ["git", "diff", "--binary", base, "--", *CODE_PATHS]
    diff = subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    encoded = base64.b64encode(gzip.compress(diff)).decode()
    if len(encoded) > OVERLAY_LIMIT:
        raise SystemExit(f"the overlay is {len(encoded)} bytes, over {OVERLAY_LIMIT}: ship it another way")
    return encoded


def main() -> None:
    manifest = (ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    base = re.search(r'^base_commit: "([0-9a-f]{40})"$', manifest, re.M).group(1)
    args = sys.argv[1:]
    # a test that fails here is this checkout's only if the untouched base passes it on the same host
    files = [] if "--base-only" in args else changed_files(base)
    # the whole grpo suite outlasts 40 minutes on 16 cores without xdist
    timeout = args.pop(args.index("--job-timeout") + 1) if "--job-timeout" in args else "40m"
    pytest_args = [arg for arg in args if arg not in ("--detach", "--job-timeout", "--base-only")]
    detach = ["--detach"] if "--detach" in sys.argv else []
    python_files = " ".join(path for path in files if path.endswith(".py"))
    overlay = "echo $OVERLAY_B64 | base64 -d | gunzip | git apply && " if files else ""
    lint = (
        f"ruff check {python_files}; echo CPU_GATE ruff check exit $?; "
        f"ruff format --check {python_files}; echo CPU_GATE ruff format exit $?; "
    )
    job = (
        "git clone --quiet https://github.com/whitecircle/halo.git /tmp/halo && cd /tmp/halo && "
        f"git checkout --quiet {base} && {overlay}export PYTHONPATH=/tmp/halo; {lint if python_files else ''}"
        f"pytest -m cpu -q --no-header -p no:cacheprovider {' '.join(pytest_args)}; echo CPU_GATE pytest exit $?"
    )
    print("overlay:", ", ".join(files) or "none (untouched base)")
    with tempfile.TemporaryDirectory() as scratch:
        # a file, as windows caps a command line at 32k characters
        env_file = Path(scratch) / "overlay.env"
        env_file.write_text(f"OVERLAY_B64={overlay_b64(base) if files else ''}", encoding="ascii")
        command = [
            sys.executable, "-m", "huggingface_hub.cli.hf", "jobs", "run", *detach, "--name", "halo-cpu-gates",
            "--flavor", "cpu-xl", "--timeout", timeout, "--env-file", str(env_file), IMAGE, "--", "bash", "-lc", job,
        ]  # fmt: skip
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
    lines = [line for line in (result.stdout + result.stderr).splitlines() if "OVERLAY_B64" not in line]
    print("\n".join(lines[-80:]))


if __name__ == "__main__":
    main()
