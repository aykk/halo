"""start one comparison on hf jobs: a job of restartable vllm servers and a trainer job that runs every launch.

usage: python launch_aa.py <name> [--model qwen|gemma] [--config <file under configs/>] [--order "base head ..."]
    [--head-diff] [--env KEY=VALUE]... [--trainer-flavor h200x4] [--server-flavor h200x4] [--servers 2]
    [--server-flags "..."] [--timeout 30m] [--server-check] [--one-node h200x8 [--ranks 4]] [--from-step 3]
    [--dry-run]

--one-node runs servers and trainer in one job of that flavor, the server image's files unpacked beside the trainer's:
the trainer takes --ranks gpus (default half) and the servers share the rest.

--server-check starts the server job alone: it times the servers to healthy, sends each one chat request and stops.
--head-diff makes head the base plus this checkout's diff under halo/; without it head is the base (an a/a run).
--env sets a variable for the whole trainer job, so both sides inherit it.
"""

import base64
import io
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from run_gates import changed_files, overlay_b64

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
HF = [sys.executable, "-m", "huggingface_hub.cli.hf"]
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# the cap bounds spend if a job hangs
TIMEOUT = "80m"
UNPACK = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"
FLAVOR_GPUS = {"h200": 1, "h200x2": 2, "h200x4": 4, "h200x8": 8}
# a flavor grants 23 vcpus a gpu; the trainer leaves a few to the job's own processes
VCPUS_PER_GPU, SPARE_VCPUS = 23, 6
MODELS = {
    "qwen": {
        "id": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "config": "qwen3-4b-react-math.yaml",
        "serve": "",
        "templates": [],
        "trainer_flavor": "h200x2",
        "server_flavor": "h200",
        "servers": 1,
    },
    # the recipe's split: four trainer gpus, two servers of two gpus each
    "gemma": {
        "id": "google/gemma-4-26B-A4B-it",
        "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "config": "gemma4-26b-codeforces.yaml",
        "serve": (
            "--moe-backend triton --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser gemma4 "
            "--reasoning-parser gemma4 --chat-template /tmp/payload/jinja/gemma4-reasoning-effort.jinja"
        ),
        "templates": ["jinja-templates/gemma4/gemma4-reasoning-effort.jinja"],
        "trainer_flavor": "h200x4",
        "server_flavor": "h200x4",
        "servers": 2,
    },
}


def option(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def options(flag: str) -> list[str]:
    return [sys.argv[at + 1] for at, arg in enumerate(sys.argv) if arg == flag]


def payload_b64(config: str, templates: list[str]) -> str:
    """the config, job scripts and the server's chat templates as one string, so no bucket or secret ships them."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(ROOT / "configs" / config, arcname="bench.yaml")
        archive.add(ROOT / "job", arcname="job")
        for template in templates:
            archive.add(REPO / template, arcname=f"jinja/{Path(template).name}")
    return base64.b64encode(buffer.getvalue()).decode()


def run(args: list[str]) -> None:
    result = subprocess.run(HF + args, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    print("\n".join(line for line in result.stdout.splitlines() if "_B64" not in line and "skill" not in line))
    if result.returncode != 0:
        print("\n".join(line for line in result.stderr.splitlines() if "_B64" not in line), file=sys.stderr)
        raise SystemExit(result.returncode)


def main() -> None:
    name = sys.argv[1]
    model = MODELS[option("--model", "qwen")]
    extra = ["--dry-run"] if "--dry-run" in sys.argv else ["--detach"]
    group = f"halo-aa-{name}"
    timeout = option("--timeout", TIMEOUT)
    trainer_flavor = option("--trainer-flavor", model["trainer_flavor"])
    server_flavor = option("--server-flavor", model["server_flavor"])
    servers = int(option("--servers", str(model["servers"])))
    one_node = option("--one-node", "")
    if one_node:
        ranks = int(option("--ranks", str(FLAVOR_GPUS[one_node] // 2)))
        server_gpus = FLAVOR_GPUS[one_node] - ranks
    else:
        ranks, server_gpus = FLAVOR_GPUS[trainer_flavor], FLAVOR_GPUS[server_flavor]
    payload = f"PAYLOAD_B64={payload_b64(option('--config', model['config']), model['templates'])}"
    server_check = "--server-check" in sys.argv
    server_script = "server_check.py" if server_check else "server_loop.py"
    overlay = ""
    if "--head-diff" in sys.argv:
        manifest = (REPO / "competition" / "submission.yaml").read_text(encoding="utf-8")
        base = re.search(r'^base_commit: "([0-9a-f]{40})"$', manifest, re.M).group(1)
        print("head diff:", ", ".join(changed_files(base, ("halo",))))
        overlay = f"\nOVERLAY_B64={overlay_b64(base, ('halo',))}"
    serve_args = (
        f"{model['id']} --revision {model['revision']} --dtype auto "
        '--weight-transfer-config \'{"backend":"nccl"}\' --return-tokens-as-token-ids '
        f"--logprobs-mode processed_logprobs --enable-prefix-caching {model['serve']} {option('--server-flags', '')}"
    )
    trainer_env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # the recipe's watchdog: a round's longest episode holds the next collective
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        "ORDER": option("--order", "base head head base base head"),
        "RANKS": str(ranks),
        "SERVER_COUNT": str(servers),
        "GPUS": str(ranks + server_gpus),
        "CORES": str(VCPUS_PER_GPU * ranks - SPARE_VCPUS),
        "FROM_STEP": option("--from-step", "3"),
        **dict(pair.split("=", 1) for pair in options("--env")),
    }
    if one_node:
        trainer_env |= {"SERVER_IMAGE": SERVER_IMAGE, "GPUS_PER_SERVER": str(server_gpus // servers)}
    with tempfile.TemporaryDirectory() as scratch:
        # files, as windows caps a command line at 32k characters
        server_file, trainer_file = Path(scratch) / "server.env", Path(scratch) / "trainer.env"
        server_file.write_text(payload, encoding="ascii")
        trainer_file.write_text(payload + overlay, encoding="ascii")
        server = [
            "jobs", "run", *extra, "--name", f"{group}-vllm", "--flavor", server_flavor, "--timeout", timeout,
            "--network-group", group, "--network-alias", "vllm", "--env-file", str(server_file),
            "-e", "VLLM_SERVER_DEV_MODE=1", "-e", f"SERVER_COUNT={servers}",
            "-e", f"GPUS_PER_SERVER={server_gpus // servers}",
            SERVER_IMAGE, "--",
            "bash", "-c", f"{UNPACK} && exec python3 /tmp/payload/job/{server_script} vllm serve {serve_args}",
        ]  # fmt: skip
        trainer = [
            "jobs", "run", *extra, "--name", f"{group}-trainer", "--flavor", trainer_flavor, "--timeout", timeout,
            "--network-group", group, "--env-file", str(trainer_file),
            *(part for key, value in trainer_env.items() for part in ("-e", f"{key}={value}")),
            TRAINER_IMAGE, "--",
            "bash", "-lc", f"{UNPACK} && bash /tmp/payload/job/aa.sh",
        ]  # fmt: skip
        if one_node:
            job = [
                "jobs", "run", *extra, "--name", f"{group}-one-node", "--flavor", one_node, "--timeout", timeout,
                "--env-file", str(trainer_file),
                *(part for key, value in trainer_env.items() for part in ("-e", f"{key}={value}")),
                TRAINER_IMAGE, "--",
                "bash", "-lc", f"{UNPACK} && bash /tmp/payload/job/one_node.sh {serve_args}",
            ]  # fmt: skip
            print(
                f"one job ({group}) on {one_node}: {ranks} ranks, {servers} x {server_gpus // servers} gpu, {trainer_env}"
            )
            run(job)
            return
        print(f"server job ({group}): {servers} x {server_gpus // servers} gpu on {server_flavor}")
        run(server)
        if server_check:
            return
        print(f"trainer job ({group}): {ranks} ranks on {trainer_flavor}, env {trainer_env}")
        run(trainer)


if __name__ == "__main__":
    main()
