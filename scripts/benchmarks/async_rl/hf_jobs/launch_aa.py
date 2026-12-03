"""start one a/a comparison on hf jobs: a restartable vllm server job and a trainer job that runs every launch.

usage: python launch_aa.py <name> [--config <file under configs/>] [--order "base head ..."] [--server-flags "..."] [--timeout 30m] [--dry-run]
"""

import base64
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = [sys.executable, "-m", "huggingface_hub.cli.hf"]
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# six launches of about nine minutes; the cap bounds spend if a job hangs ($15/h for the pair)
TIMEOUT = "80m"
UNPACK = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"


def option(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def payload_b64(config: str) -> str:
    """the config and job scripts as one string, so no bucket or secret is needed to ship them."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(ROOT / "configs" / config, arcname="bench.yaml")
        archive.add(ROOT / "job", arcname="job")
    return base64.b64encode(buffer.getvalue()).decode()


def run(args: list[str]) -> None:
    result = subprocess.run(HF + args, capture_output=True, text=True, check=False)
    print("\n".join(line for line in result.stdout.splitlines() if "PAYLOAD_B64" not in line and "skill" not in line))
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(result.returncode)


def main() -> None:
    name = sys.argv[1]
    extra = ["--dry-run"] if "--dry-run" in sys.argv else ["--detach"]
    group = f"halo-aa-{name}"
    payload = f"PAYLOAD_B64={payload_b64(option('--config', 'qwen3-4b-react-math.yaml'))}"
    order = option("--order", "base head head base base head")
    server_flags = option("--server-flags", "")
    timeout = option("--timeout", TIMEOUT)
    serve = (
        f"vllm serve {MODEL} --revision {MODEL_REVISION} --port 8000 --dtype auto "
        '--weight-transfer-config \'{"backend":"nccl"}\' --return-tokens-as-token-ids '
        f"--logprobs-mode processed_logprobs --enable-prefix-caching {server_flags}"
    )
    server = [
        "jobs", "run", *extra, "--name", f"{group}-vllm", "--flavor", "h200", "--timeout", timeout,
        "--network-group", group, "--network-alias", "vllm",
        "-e", "VLLM_SERVER_DEV_MODE=1", "-e", payload,
        SERVER_IMAGE, "--",
        "bash", "-c", f"{UNPACK} && exec python3 /tmp/payload/job/server_loop.py {serve}",
    ]  # fmt: skip
    trainer = [
        "jobs", "run", *extra, "--name", f"{group}-trainer", "--flavor", "h200x2", "--timeout", timeout,
        "--network-group", group,
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "-e", f"ORDER={order}", "-e", payload,
        TRAINER_IMAGE, "--",
        "bash", "-lc", f"{UNPACK} && bash /tmp/payload/job/aa.sh",
    ]  # fmt: skip
    print(f"server job ({group}):")
    run(server)
    print(f"trainer job ({group}):")
    run(trainer)


if __name__ == "__main__":
    main()
