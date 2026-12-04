"""run a one-node comparison on modal: the job `launch_aa.py --one-node` starts on hf jobs, in one modal container.

usage: python modal_aa.py <launch_aa.py's arguments, with --one-node h200x8>
       python modal_aa.py --probe

the container is the trainer image with the server image's files baked under /opt/vllm-root, so one_node.sh skips
their export. the run is detached: it goes on if this client stops, and `modal app logs` follows it.
--probe prints what a container grants (cores, limits, shared memory, whether bubblewrap starts) on a cpu, before a
gpu run pays for it.
"""

import os
import subprocess
import sys

import modal

# the container cannot import launch_aa, which reads this checkout
if modal.is_local():
    from launch_aa import FLAVOR_GPUS, describe

# launch_aa.py's images, which the container needs too
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CRANE = (
    "https://github.com/google/go-containerregistry/releases/latest/download/go-containerregistry_Linux_x86_64.tar.gz"
)

image = modal.Image.from_registry(TRAINER_IMAGE).run_commands(
    "mkdir -p /opt/vllm-root /tmp/crane",
    f"curl -fsSL {CRANE} | tar -xz -C /tmp/crane crane",
    # modal's builder makes gnu tar report a few directories "renamed before its status could be extracted" and exit
    # 2 with every file written; the interpreter's presence is the check
    f"/tmp/crane/crane export {SERVER_IMAGE} - | tar -x -C /opt/vllm-root; test -x /opt/vllm-root/usr/bin/python3.12",
    "rm -rf /tmp/crane",
)
app = modal.App("halo-aa", image=image)

PROBE = r"""
id; nproc
python3 -c "import os; print('PROBE affinity', len(os.sched_getaffinity(0)), 'cpu_count', os.cpu_count())"
echo "PROBE limits processes $(ulimit -u) stack $(ulimit -s) files $(ulimit -n)"
echo "PROBE cgroup pids $(cat /sys/fs/cgroup/pids.max 2>&1) cpu $(cat /sys/fs/cgroup/cpu.max 2>&1)"
echo "PROBE threads_max $(cat /proc/sys/kernel/threads-max 2>&1)"
df -h /dev/shm /tmp | tail -n 2
taskset -c 0-1 true && echo PROBE_TASKSET_OK || echo PROBE_TASKSET_FAILED
ls -la /opt/vllm-root/usr/bin/python3.12 | cut -c1-120
FORKS='
import os, time
n = 0
for _ in range(200):
    try:
        pid = os.fork()
    except OSError as error:
        print("refused after", n, error)
        break
    if pid == 0:
        time.sleep(2)
        os._exit(0)
    n += 1
else:
    print("not refused", n)
'
echo "PROBE root under ulimit -u 64: $(bash -c "ulimit -u 64; python3 -c '$FORKS'" 2>&1)"
bwrap --version
bwrap --unshare-all --die-with-parent --ro-bind / / --proc /proc --dev /dev true \
  && echo PROBE_BWRAP_JAIL_OK || echo PROBE_BWRAP_JAIL_FAILED
echo "PROBE bwrap uid 1000 under ulimit -u 64: $(bwrap --unshare-user --uid 1000 --gid 1000 --ro-bind / / --proc /proc \
  --dev /dev bash -c "ulimit -u 64; python3 -c '$FORKS'" 2>&1)"
"""


@app.function(gpu="H200:8", cpu=(32, 96), memory=(131072, 1048576), timeout=80 * 60)
def one_node(env: dict[str, str], command: str) -> int:
    return subprocess.run(["bash", "-lc", command], env=os.environ | env, check=False).returncode


@app.function(cpu=4, memory=8192, timeout=15 * 60)
def probe() -> None:
    subprocess.run(["bash", "-c", PROBE], check=False)


def main() -> None:
    if "--probe" in sys.argv:
        with modal.enable_output(), app.run():
            probe.remote()
        return
    job = describe()
    if not job.one_node:
        raise SystemExit("modal runs one-node jobs: pass --one-node h200x8")
    env = job.trainer_env | {"PAYLOAD_B64": job.payload} | ({"OVERLAY_B64": job.overlay} if job.overlay else {})
    gpus = FLAVOR_GPUS[job.one_node]
    print(f"modal one-node ({job.group}): H200:{gpus}, {job.ranks} ranks, cap {job.timeout}, {job.trainer_env}")
    with modal.enable_output(), app.run(detach=True):
        run = one_node.with_options(gpu=f"H200:{gpus}", timeout=int(job.timeout.rstrip("m")) * 60)
        code = run.remote(env, job.one_node_command())
    print(f"AA_MODAL_EXIT {code}")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
