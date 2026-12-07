"""run halo's gates for this checkout on an hf job: the public base tree plus this checkout's diff under halo/, tests/,
agent-docs/ and scripts/, in the halo image.

cpu: python run_gates.py [--detach] [--base-only] [--job-timeout 120m] <pytest paths and options>
gpu: python run_gates.py --gpu h200x2 [--detach] [--base-only] [--job-timeout 40m] "<test command>" ...

cpu runs ruff on the changed files, then pytest -m cpu. gpu runs each quoted command in turn and reports its exit code.
--detach prints the job id and returns; read the result later with `hf jobs logs <id>`.
--base-only runs on the untouched base, the control a failure is compared with.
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
# a job sees every core of its host and is granted far fewer
THREAD_CAP = "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; "


def git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()


def changed_files(base: str, paths: tuple[str, ...] = CODE_PATHS, ref: str | None = None) -> list[str]:
    """the files the diff changes: from base to the working tree, or to the commit ref (the committed code alone, for a
    checkout other tabs edit)."""
    if ref is None:
        untracked = git("ls-files", "--others", "--exclude-standard", "--", *paths)
        if untracked:
            raise SystemExit(f"a diff carries no untracked file, add these first: {untracked}")
    return git("diff", "--name-only", "--diff-filter=d", base, *([ref] if ref else []), "--", *paths)


def overlay_b64(base: str, paths: tuple[str, ...] = CODE_PATHS, ref: str | None = None) -> str:
    # a diff, not the files: one doc page alone outgrows the limit
    command = ["git", "diff", "--binary", base, *([ref] if ref else []), "--", *paths]
    diff = subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout
    encoded = base64.b64encode(gzip.compress(diff)).decode()
    if len(encoded) > OVERLAY_LIMIT:
        raise SystemExit(f"the overlay is {len(encoded)} bytes, over {OVERLAY_LIMIT}: ship it another way")
    return encoded


def take(args: list[str], option: str, default: str | None) -> str | None:
    if option not in args:
        return default
    at = args.index(option)
    value = args[at + 1]
    del args[at : at + 2]
    return value


def cpu_gates(files: list[str], pytest_args: list[str]) -> str:
    python_files = " ".join(path for path in files if path.endswith(".py"))
    lint = (
        f"ruff check {python_files}; echo CPU_GATE ruff check exit $?; "
        f"ruff format --diff {python_files}; echo CPU_GATE ruff format exit $?; "
    )
    pytest = f"pytest -m cpu -q --no-header -p no:cacheprovider {' '.join(pytest_args)}; echo CPU_GATE pytest exit $?"
    return (lint if python_files else "") + pytest


def gpu_gates(commands: list[str]) -> str:
    gates = [
        f"echo GPU_GATE_BEGIN {n} '{command}'; {command}; echo GPU_GATE {n} exit $?"
        for n, command in enumerate(commands, 1)
    ]
    return THREAD_CAP + "nvidia-smi --query-gpu=name,memory.total --format=csv; " + "; ".join(gates)


def main() -> None:
    manifest = (ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    base = re.search(r'^base_commit: "([0-9a-f]{40})"$', manifest, re.M).group(1)
    args = sys.argv[1:]
    # the whole grpo suite outlasts 40 minutes on 16 cores without xdist
    timeout = take(args, "--job-timeout", "40m")
    gpu_flavor = take(args, "--gpu", None)
    detach = ["--detach"] if "--detach" in args else []
    # a test that fails here is this checkout's only if the untouched base passes it on the same host
    files = [] if "--base-only" in args else changed_files(base)
    rest = [arg for arg in args if arg not in ("--detach", "--base-only")]
    overlay = "echo $OVERLAY_B64 | base64 -d | gunzip | git apply && " if files else ""
    job = (
        "git clone --quiet https://github.com/whitecircle/halo.git /tmp/halo && cd /tmp/halo && "
        f"git checkout --quiet {base} && {overlay}export PYTHONPATH=/tmp/halo; "
        + (gpu_gates(rest) if gpu_flavor else cpu_gates(files, rest))
    )
    print("overlay:", ", ".join(files) or "none (untouched base)")
    with tempfile.TemporaryDirectory() as scratch:
        # a file, as windows caps a command line at 32k characters
        env_file = Path(scratch) / "overlay.env"
        env_file.write_text(f"OVERLAY_B64={overlay_b64(base) if files else ''}", encoding="ascii")
        command = [
            sys.executable, "-m", "huggingface_hub.cli.hf", "jobs", "run", *detach,
            "--name", "halo-gpu-gates" if gpu_flavor else "halo-cpu-gates", "--flavor", gpu_flavor or "cpu-xl",
            "--timeout", timeout, "--env-file", str(env_file), IMAGE, "--", "bash", "-lc", job,
        ]  # fmt: skip
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
    lines = [line for line in (result.stdout + result.stderr).splitlines() if "OVERLAY_B64" not in line]
    print("\n".join(lines[-80:]))


if __name__ == "__main__":
    main()
