"""start one gpu round of the kernel swarm on hf jobs: one h200 in the stock vllm server image, the harness and every
candidate shipped as one base64 payload. it spends money, so it refuses to start without --confirm-spend; the swarm's
agents never run it.

usage: python launch_round.py <name> [--candidates a,b] [--m 1,8,16,24,30,32,48,64] [--timeout 25m] [--dry-run]
    --confirm-spend

the job runs the cuda selftest first (the stock sampler must equal the reference's noise, stock fused_experts must sit
near the fp32 truth), then the bench; its log ends with the rows as json between ROUND_JSON_BEGIN and ROUND_JSON_END.
read it with `hf jobs logs <id>`.
"""

import base64
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = [sys.executable, "-m", "huggingface_hub.cli.hf"]
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
UNPACK = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"


def option(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def payload_b64() -> str:
    """this directory's python files without caches, as one string, so no bucket or secret ships them."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(HERE.rglob("*.py")):
            if "__pycache__" not in path.parts:
                archive.add(path, arcname=str(path.relative_to(HERE)))
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        raise SystemExit(__doc__)
    dry_run = "--dry-run" in sys.argv
    if not dry_run and "--confirm-spend" not in sys.argv:
        raise SystemExit("refused: a round costs money; pass --confirm-spend (or --dry-run)")
    name = sys.argv[1]
    bench = ["python3", "harness.py", "bench", "--out", "/tmp/payload/round.json"]
    for flag in ("--candidates", "--m"):
        if flag in sys.argv:
            bench += [flag, option(flag, "")]
    command = (
        f"{UNPACK} && cd /tmp/payload && python3 harness.py selftest --device cuda && {' '.join(bench)}; "
        "echo ROUND_JSON_BEGIN; cat /tmp/payload/round.json; echo; echo ROUND_JSON_END"
    )
    with tempfile.TemporaryDirectory() as scratch:
        # an env file, as windows caps a command line at 32k characters
        env_file = Path(scratch) / "round.env"
        env_file.write_text(f"PAYLOAD_B64={payload_b64()}", encoding="ascii")
        args = [
            "jobs", "run", "--detach", "--name", f"kernels-{name}", "--flavor", "h200",
            "--timeout", option("--timeout", "25m"), "--env-file", str(env_file), SERVER_IMAGE, "--",
            "bash", "-c", command,
        ]  # fmt: skip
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
