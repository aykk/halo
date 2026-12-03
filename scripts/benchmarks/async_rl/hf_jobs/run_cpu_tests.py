"""run halo's cpu gates for this checkout on an hf cpu job: the public base tree plus this checkout's changed files
under halo/ and tests/, then ruff and pytest in the halo image.

usage: python run_cpu_tests.py [--detach] [--base-only] [--job-timeout 120m] <pytest paths and options>

--detach prints the job id and returns; read the result later with `hf jobs logs <id>`.
--base-only runs pytest on the untouched base, the control a failure is compared with.
"""
import base64
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CODE_PATHS = ("halo", "tests")
# one environment string holds the overlay, and linux caps a single string at 128 KiB
OVERLAY_LIMIT = 100_000


def git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()


def changed_files(base: str) -> list[str]:
    committed = git("diff", "--name-only", "--diff-filter=d", base, "HEAD", "--", *CODE_PATHS)
    working = git("ls-files", "--modified", "--others", "--exclude-standard", "--", *CODE_PATHS)
    return sorted({path for path in committed + working if (ROOT / path).is_file()})


def overlay_b64(files: list[str]) -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in files:
            archive.add(ROOT / path, arcname=path)
    encoded = base64.b64encode(buffer.getvalue()).decode()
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
    overlay = "echo $OVERLAY_B64 | base64 -d | tar -xz && " if files else ""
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
    command = [
        sys.executable, "-m", "huggingface_hub.cli.hf", "jobs", "run", *detach, "--name", "halo-cpu-gates",
        "--flavor", "cpu-xl", "--timeout", timeout, "-e", f"OVERLAY_B64={overlay_b64(files) if files else ''}",
        IMAGE, "--", "bash", "-lc", job,
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    lines = [line for line in (result.stdout + result.stderr).splitlines() if "OVERLAY_B64" not in line]
    print("\n".join(lines[-80:]))


if __name__ == "__main__":
    main()
