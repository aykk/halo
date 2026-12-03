"""run one comparison on modal as one node: the trainer image on 8 h200s, the server image's files unpacked in it by
job/one_node.sh, then job/aa.sh as on hf jobs. the job's output streams to the terminal: tee it to keep it.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/benchmarks/async_rl/modal_jobs/launch_modal.py \
        --model gemma --config gemma4-26b-codeforces-rerun.yaml --order "base base head head" --from-step 2 \
        --head-diff --env HALO_PACKED_MICROBATCH_TOKENS=16384 | tee <dir>/job.log

--head-diff makes head the base plus this checkout's diff under halo/; without it head is the base (an a/a run).
--env takes KEY=VALUE pairs, comma-separated, set for the whole job so both sides inherit them.
the image builder version keeps modal's runtime apart from the image's python packages, so the trainer's stay as
published.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import modal

TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GPUS = 8
# the launch's whole budget: a hung job stops here
TIMEOUT_S = 60 * 60

if modal.is_local():
    # the launcher's own helpers: on the launching machine alone, the container never imports them
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf_jobs"))
    from launch_aa import MODELS, REPO, SERVER_IMAGE, payload_b64
    from run_gates import changed_files, overlay_b64

app = modal.App("halo-async-rl-compare")
image = modal.Image.from_registry(TRAINER_IMAGE).entrypoint([])


@app.function(image=image, gpu=f"H200:{GPUS}", cpu=64, memory=512 * 1024, timeout=TIMEOUT_S)
def compare(payload: str, overlay: str, job_env: dict[str, str], serve_args: str) -> int:
    """the comparison's exit code. its output goes to the job's log as it runs."""
    env = {**os.environ, **job_env, "PAYLOAD_B64": payload, "OVERLAY_B64": overlay}
    unpack = "mkdir -p /tmp/payload && echo $PAYLOAD_B64 | base64 -d | tar -xz -C /tmp/payload"
    job = f"{unpack} && bash /tmp/payload/job/one_node.sh {serve_args}"
    return subprocess.run(["bash", "-lc", job], env=env, check=False).returncode


@app.local_entrypoint()
def main(
    model: str = "gemma",
    config: str = "",
    order: str = "base head head base",
    from_step: int = 3,
    ranks: int = GPUS // 2,
    env: str = "",
    head_diff: bool = False,
) -> None:
    spec = MODELS[model]
    overlay = ""
    if head_diff:
        manifest = (REPO / "competition" / "submission.yaml").read_text(encoding="utf-8")
        base = re.search(r'^base_commit: "([0-9a-f]{40})"$', manifest, re.M).group(1)
        print("head diff:", ", ".join(changed_files(base, ("halo",))))
        overlay = overlay_b64(base, ("halo",))
    serve_args = (
        f"{spec['id']} --revision {spec['revision']} --dtype auto "
        '--weight-transfer-config \'{"backend":"nccl"}\' --return-tokens-as-token-ids '
        f"--logprobs-mode processed_logprobs --enable-prefix-caching {spec['serve']}"
    )
    job_env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        "ORDER": order,
        "FROM_STEP": str(from_step),
        "RANKS": str(ranks),
        "SERVER_COUNT": str(spec["servers"]),
        "GPUS_PER_SERVER": str((GPUS - ranks) // spec["servers"]),
        "GPUS": str(GPUS),
        # the container is granted the cores it asks for: no pinning
        "CORES": "0",
        "SERVER_IMAGE": SERVER_IMAGE,
        # variables for the whole job, so both sides inherit them
        **dict(pair.split("=", 1) for pair in env.split(",") if pair),
    }
    print(f"one modal job on {GPUS} H200: {ranks} ranks, {spec['servers']} servers, {job_env}")
    code = compare.remote(payload_b64(config or spec["config"], spec["templates"]), overlay, job_env, serve_args)
    print(f"MODAL_JOB_EXIT {code}")
