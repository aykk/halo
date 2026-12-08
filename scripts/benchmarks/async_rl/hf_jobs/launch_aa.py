"""start one comparison on hf jobs: a job of restartable vllm servers and a trainer job that runs every launch.

usage: python launch_aa.py <name> [--model qwen|gemma] [--config <file under configs/>] [--order "base head ..."]
    [--head-diff] [--env KEY=VALUE]... [--trainer-flavor h200x4] [--server-flavor h200x4] [--servers 2]
    [--server-flags "..."] [--server-patches fa4,vocab] [--head-server-flags "..."] [--head-server-patches fa4,vocab]
    [--timeout 30m] [--server-check] [--one-node h200x8 [--ranks 4]] [--from-step 3] [--dry-run]

--one-node runs servers and trainer in one job of that flavor, the server image's files unpacked beside the trainer's:
the trainer takes --ranks gpus (default half) and the servers share the rest.

--server-check starts the server job alone: it times the servers to healthy, sends each one chat request and stops.
--head-diff makes head the base plus this checkout's committed diff under halo/ and scripts/training (HEAD, never the
working tree); without it head is the base (an a/a run).
--env sets a variable for the whole trainer job, so both sides inherit it.
--server-patches ships docker/vllm/start_patches/ and loads it in every server, on both sides, as a reasoning-parser
plugin with HALO_START_PATCHES set to the value.
--head-server-patches / --head-server-flags apply patches and extra flags to head launches only (base runs stock vLLM).
"""

import base64
import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import NamedTuple

from run_gates import changed_files, overlay_b64

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
# the hf cli on PATH first: an old huggingface_hub in this interpreter takes jobs run --name for a job id
HF = [shutil.which("hf")] if shutil.which("hf") else [sys.executable, "-m", "huggingface_hub.cli.hf"]
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# the cap bounds spend if a job hangs
TIMEOUT = "80m"
UNPACK = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"
FLAVOR_GPUS = {"h200": 1, "h200x2": 2, "h200x4": 4, "h200x8": 8}
# a flavor grants 23 vcpus a gpu; the trainer leaves a few to the job's own processes
VCPUS_PER_GPU, SPARE_VCPUS = 23, 6
TRAINER_PATHS = ("halo", "scripts/training")
BUNDLE = REPO / "docker" / "vllm" / "start_patches"
PLUGIN = "/tmp/payload/start_patches/halo_start_plugin.py"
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


def payload_b64(config: str, templates: list[str], patches: bool = False) -> str:
    """the config, job scripts, the server's chat templates and (with patches) the start-time patch bundle as one
    string, so no bucket or secret ships them."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(ROOT / "configs" / config, arcname="bench.yaml")
        archive.add(ROOT / "job", arcname="job")
        for template in templates:
            archive.add(REPO / template, arcname=f"jinja/{Path(template).name}")
        for path in sorted(BUNDLE.glob("*.py")) if patches else []:
            archive.add(path, arcname=f"start_patches/{path.name}")
    return base64.b64encode(buffer.getvalue()).decode()


def run(args: list[str]) -> None:
    result = subprocess.run(HF + args, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    print("\n".join(line for line in result.stdout.splitlines() if "_B64" not in line and "skill" not in line))
    if result.returncode != 0:
        print("\n".join(line for line in result.stderr.splitlines() if "_B64" not in line), file=sys.stderr)
        raise SystemExit(result.returncode)


class Job(NamedTuple):
    """the comparison the arguments name, for whatever runs it: hf jobs here, modal in modal_aa.py."""

    group: str
    timeout: str
    trainer_flavor: str
    server_flavor: str
    servers: int
    one_node: str
    ranks: int
    server_gpus: int
    payload: str
    overlay: str
    server_script: str
    serve_args: str
    trainer_env: dict[str, str]

    def one_node_command(self) -> str:
        return f"{UNPACK} && bash /tmp/payload/job/one_node.sh {self.serve_args}"


def describe() -> Job:
    model = MODELS[option("--model", "qwen")]
    trainer_flavor = option("--trainer-flavor", model["trainer_flavor"])
    server_flavor = option("--server-flavor", model["server_flavor"])
    servers = int(option("--servers", str(model["servers"])))
    one_node = option("--one-node", "")
    if one_node:
        ranks = int(option("--ranks", str(FLAVOR_GPUS[one_node] // 2)))
        server_gpus = FLAVOR_GPUS[one_node] - ranks
    else:
        ranks, server_gpus = FLAVOR_GPUS[trainer_flavor], FLAVOR_GPUS[server_flavor]
    overlay = ""
    if "--head-diff" in sys.argv:
        manifest = (REPO / "competition" / "submission.yaml").read_text(encoding="utf-8")
        base = re.search(r'^base_commit: "([0-9a-f]{40})"$', manifest, re.M).group(1)
        # the trainer's code: the package and its entry scripts, never the harness under scripts/benchmarks
        # committed code only: other tabs edit this checkout, and their unfinished work must not ride along
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        print(f"head diff at {commit[:8]}:", ", ".join(changed_files(base, TRAINER_PATHS, commit)))
        overlay = overlay_b64(base, TRAINER_PATHS, commit)
    serve_args = (
        f"{model['id']} --revision {model['revision']} --dtype auto "
        '--weight-transfer-config \'{"backend":"nccl"}\' --return-tokens-as-token-ids '
        f"--logprobs-mode processed_logprobs --enable-prefix-caching {model['serve']} {option('--server-flags', '')}"
    )
    patches = option("--server-patches", "")
    head_patches = option("--head-server-patches", "")
    head_flags = option("--head-server-flags", "")
    if patches and head_patches:
        raise SystemExit("refused: pass either --server-patches or --head-server-patches, not both")
    patch_re = r"(fa4|vocab|vocab_tp|mlp|moe|gemm|attn|layer)(,(fa4|vocab|vocab_tp|mlp|moe|gemm|attn|layer))*"
    for flag_name, val in (("--server-patches", patches), ("--head-server-patches", head_patches)):
        if val and not re.fullmatch(patch_re, val):
            raise SystemExit(
                f"refused: {flag_name} takes comma-separated names from fa4,vocab,vocab_tp,mlp,moe,gemm,attn,layer"
            )
    if patches:
        serve_args += f" --reasoning-parser-plugin {PLUGIN}"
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
        **({"HALO_START_PATCHES": patches} if patches else {}),
        **({"HEAD_SERVER_PATCHES": head_patches, "HEAD_SERVER_PLUGIN": PLUGIN} if head_patches else {}),
        **({"HEAD_SERVER_FLAGS": head_flags} if head_flags else {}),
    }
    if one_node:
        trainer_env |= {"SERVER_IMAGE": SERVER_IMAGE, "GPUS_PER_SERVER": str(server_gpus // servers)}
    return Job(
        group=f"halo-aa-{sys.argv[1]}",
        timeout=option("--timeout", TIMEOUT),
        trainer_flavor=trainer_flavor,
        server_flavor=server_flavor,
        servers=servers,
        one_node=one_node,
        ranks=ranks,
        server_gpus=server_gpus,
        payload=payload_b64(option("--config", model["config"]), model["templates"], bool(patches or head_patches)),
        overlay=overlay,
        server_script="server_check.py" if "--server-check" in sys.argv else "server_loop.py",
        serve_args=serve_args,
        trainer_env=trainer_env,
    )


def main() -> None:
    job = describe()
    extra = ["--dry-run"] if "--dry-run" in sys.argv else ["--detach"]
    group, timeout, servers, per_server = job.group, job.timeout, job.servers, job.server_gpus // job.servers
    env_args = [part for key, value in job.trainer_env.items() for part in ("-e", f"{key}={value}")]
    with tempfile.TemporaryDirectory() as scratch:
        # files, as windows caps a command line at 32k characters
        server_file, trainer_file = Path(scratch) / "server.env", Path(scratch) / "trainer.env"
        server_file.write_text(f"PAYLOAD_B64={job.payload}", encoding="ascii")
        overlay = f"\nOVERLAY_B64={job.overlay}" if job.overlay else ""
        trainer_file.write_text(f"PAYLOAD_B64={job.payload}{overlay}", encoding="ascii")
        server = [
            "jobs", "run", *extra, "--name", f"{group}-vllm", "--flavor", job.server_flavor, "--timeout", timeout,
            "--network-group", group, "--network-alias", "vllm", "--env-file", str(server_file),
            "-e", "VLLM_SERVER_DEV_MODE=1", "-e", f"SERVER_COUNT={servers}", "-e", f"GPUS_PER_SERVER={per_server}",
            *[part for key in ("HALO_START_PATCHES", "HALO_VOCAB_SHADOW", "HALO_START_SHADOW",
                               "HEAD_SERVER_PATCHES", "HEAD_SERVER_PLUGIN", "HEAD_SERVER_FLAGS")
              if key in job.trainer_env for part in ("-e", f"{key}={job.trainer_env[key]}")],
            SERVER_IMAGE, "--",
            "bash", "-c", f"{UNPACK} && exec python3 /tmp/payload/job/{job.server_script} vllm serve {job.serve_args}",
        ]  # fmt: skip
        trainer = [
            "jobs", "run", *extra, "--name", f"{group}-trainer", "--flavor", job.trainer_flavor, "--timeout", timeout,
            "--network-group", group, "--env-file", str(trainer_file), *env_args,
            TRAINER_IMAGE, "--",
            "bash", "-lc", f"{UNPACK} && bash /tmp/payload/job/aa.sh",
        ]  # fmt: skip
        if job.one_node:
            one = [
                "jobs", "run", *extra, "--name", f"{group}-one-node", "--flavor", job.one_node, "--timeout", timeout,
                "--env-file", str(trainer_file), *env_args,
                TRAINER_IMAGE, "--",
                "bash", "-lc", job.one_node_command(),
            ]  # fmt: skip
            print(
                f"one job ({group}) on {job.one_node}: {job.ranks} ranks, {servers} x {per_server} gpu, {job.trainer_env}"
            )
            run(one)
            return
        print(f"server job ({group}): {servers} x {per_server} gpu on {job.server_flavor}")
        run(server)
        if job.server_script == "server_check.py":
            return
        print(f"trainer job ({group}): {job.ranks} ranks on {job.trainer_flavor}, env {job.trainer_env}")
        run(trainer)


if __name__ == "__main__":
    main()
