#!/usr/bin/env bash
# runs a whole comparison in one job, as one node: the server image's files unpacked inside the trainer's container,
# the servers on the gpus after the trainer's, and aa.sh against 127.0.0.1. a job takes one image, and the judges'
# layout is two containers on one host. arguments: what follows `vllm serve`, without port or tensor-parallel size.
set -uo pipefail

ROOT=/opt/vllm-root
SERVER_IMAGE=${SERVER_IMAGE:?the server image to unpack}
RANKS=${RANKS:?trainer ranks}
CRANE=https://github.com/google/go-containerregistry/releases/latest/download/go-containerregistry_Linux_x86_64.tar.gz

# an image that carries the files already (modal_aa.py's) skips the export
if [ -x "$ROOT/usr/bin/python3.12" ]; then
  echo "AA_SERVER_FILES in the image"
else
  mkdir -p "$ROOT" /tmp/crane
  curl -fsSL "$CRANE" | tar -xz -C /tmp/crane crane || { echo "AA_FAILED crane download"; exit 1; }
  start=$(date +%s)
  /tmp/crane/crane export "$SERVER_IMAGE" - | tar -x -C "$ROOT" || { echo "AA_FAILED server image export"; exit 1; }
  echo "AA_SERVER_FILES $(( $(date +%s) - start )) s, $(du -sh "$ROOT" 2>/dev/null | cut -f1)"
fi

# the compose files' no-fabric recipe, the same on both sides
export NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME='^docker,veth'
# the server image's interpreter and packages by their real paths (its python3 is a link that resolves only inside
# the image); system libraries and the gpu driver are this container's
PY="$ROOT/usr/bin/python3.12"
PACKAGES="$ROOT/usr/local/lib/python3.12/dist-packages"
SERVER_ENV=(
  PYTHONHOME="$ROOT/usr" PYTHONPATH="$ROOT/opt/vllm_patches:$ROOT/opt/nccl_compat:$PACKAGES"
  PATH="$PACKAGES/vllm:$ROOT/usr/local/cuda/bin:$PATH" CUDA_HOME="$ROOT/usr/local/cuda"
  LD_LIBRARY_PATH="$ROOT/usr/local/cuda/lib64" VLLM_NCCL_SO_PATH="$PACKAGES/nvidia/nccl/lib/libnccl.so.2"
  VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1 NCCL_P2P_LEVEL=NVL
  # torch sizes its thread pools by the host's cores; four servers of them exhaust the job's thread limit
  OMP_NUM_THREADS="${SERVER_THREADS:-8}" MKL_NUM_THREADS="${SERVER_THREADS:-8}"
)
echo "AA_LIMITS threads $(ulimit -u) pids $(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo unknown) cores $(nproc)" \
  "stack_kib $(ulimit -s) threads_max $(cat /proc/sys/kernel/threads-max) memory $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
ls -la "$ROOT"/usr/bin/python3* 2>&1 | cut -c1-160
# fail here, before a trainer waits on servers that cannot start
env "${SERVER_ENV[@]}" "$PY" -c "import torch, vllm; print('AA_SERVER_STACK', vllm.__version__, torch.__version__, torch.cuda.is_available())"   || { echo "AA_FAILED the server stack does not import from $ROOT"; exit 1; }
if [ -n "${PROBE_ONLY:-}" ]; then
  env "${SERVER_ENV[@]}" "$PY" "$ROOT/usr/local/bin/vllm" serve --help 2>&1 | head -n 60 | cut -c1-300
  exit 0
fi
FA4_FILE="$PACKAGES/vllm/vllm_flash_attn/cute/flash_fwd_sm90.py" GPU_OFFSET=$RANKS \
  python3 /tmp/payload/job/server_loop.py env "${SERVER_ENV[@]}" "$PY" "$ROOT/usr/local/bin/vllm" serve "$@" > /tmp/servers.log 2>&1 &

export SERVER_HOST=127.0.0.1
TRAINER_GPUS=$(seq -s, 0 $((RANKS - 1)))
export TRAINER_GPUS
bash /tmp/payload/job/aa.sh
code=$?
echo "AA_SERVER_LOG"
grep -a -E "init engine|Model loading took|Traceback|Error" /tmp/servers.log | cut -c1-300 | sort | uniq -c | sort -rn | head -n 20
# the start-time bundle (--server-patches): what each process applied, then the vocab shadow's last reports
echo "AA_SERVER_PATCH"
grep -a "SERVER_LOOP" /tmp/servers.log | cut -c1-300 | tail -n 30
grep -a "HALO_START_PATCH" /tmp/servers.log | grep -a -v "vocab shadow" | sed -E 's/.*HALO_START_PATCH pid [0-9]+ //' \
  | cut -c1-300 | sort | uniq -c | head -n 20
grep -a "vocab shadow" /tmp/servers.log | cut -c1-300 | tail -n 8
# each restart's engine phases, where a fresh server's start goes
echo "AA_SERVER_PHASES"
grep -a -E "Starting vLLM|Model loading took|torch.compile take|Graph capturing finished|init engine|Application startup complete" \
  /tmp/servers.log | cut -c1-220 | tail -n 120
# the first start's timestamped lines, up to every server's startup: where a cold start's minutes go (imports, engine
# and worker start, download, weights, profiling, compile, graphs), against AA_SERVER_START_UTC
echo "AA_SERVER_STARTUP"
awk -v want="${SERVER_COUNT:-1}" '
  /Application startup complete/ { if (++done >= want) exit }
  /[0-9][0-9]-[0-9][0-9] [0-9][0-9]:[0-9][0-9]:[0-9][0-9]/ && !/Capturing CUDA graphs|it\/s\]|s\/it\]/ { print substr($0, 1, 240) }
' /tmp/servers.log | head -n 500
# every restart's milestones, timestamped: the warm starts the section above leaves out
echo "AA_SERVER_MILESTONES"
grep -a -E "version [0-9]+\.[0-9]+|Initializing a V1 LLM engine|parallel_state.py.*rank=|Loading weights took|Model loading took|Multi-modal warmup|torch.compile took|Graph capturing finished|init engine|Starting vLLM server" \
  /tmp/servers.log | grep -a -E "[0-9][0-9]-[0-9][0-9] [0-9][0-9]:[0-9][0-9]:[0-9][0-9]" | cut -c1-200 | tail -n 200
if [ "$code" -ne 0 ]; then
  # an engine error's cause sits above the api server's traceback, which fills the tail
  echo "AA_SERVER_ERROR_CONTEXT"
  grep -a -n -B 25 -m 1 -E "Error|cancelled" /tmp/servers.log | cut -c1-400
  tail -n 60 /tmp/servers.log | cut -c1-400
fi
exit "$code"
