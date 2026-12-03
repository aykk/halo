#!/usr/bin/env bash
# runs inside the trainer job: unmodified halo at the base commit against the server job.
set -euo pipefail

BASE_COMMIT=db5cca3f2f529557a50dc9c76d116469dfbbdb32
SERVER="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"

git clone --quiet https://github.com/whitecircle/halo.git /tmp/halo
cd /tmp/halo
git checkout --quiet "$BASE_COMMIT"
# the image imports halo from /workspace (release 1.3.0); point it at the base commit instead
export PYTHONPATH=/tmp/halo
python -c "import halo, sys; print('BASELINE halo from', halo.__file__)"
echo "BASELINE commit $(git rev-parse HEAD)"

# the server job loads the model on its own clock
for _ in $(seq 1 180); do
  curl -sf "$SERVER/health" >/dev/null && break
  sleep 5
done
curl -sf "$SERVER/health" >/dev/null || { echo "BASELINE server never became healthy"; exit 1; }

# the job is granted 46 vcpus but sees every core of the node, and ray sizes its worker and thread pools
# by what it sees: launch 1 died on "can't start new thread" while the actors started
export RAY_num_server_call_thread=2 RAY_prestart_worker_first_driver=0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 RAYON_NUM_THREADS=8

echo "BASELINE limits nproc_ulimit=$(ulimit -Su)/$(ulimit -Hu) stack=$(ulimit -Ss) pids.max=$(cat /sys/fs/cgroup/pids.max 2>/dev/null) cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null) overcommit=$(cat /proc/sys/vm/overcommit_memory) cpus_seen=$(nproc) uid=$(id -u)"
# thread counts while ray starts, so a second failure names the limit it hit
( for _ in $(seq 1 40); do
    echo "BASELINE tasks t=$(date +%s) pids.current=$(cat /sys/fs/cgroup/pids.current 2>/dev/null) threads=$(ls -d /proc/[0-9]*/task/* 2>/dev/null | wc -l)"
    sleep 5
  done ) &

start=$(date +%s)
taskset -c 0-23 torchrun --nproc_per_node=2 scripts/training/grpo/environmental.py /tmp/payload/baseline.yaml \
  --rollout_server_url="$SERVER" --output_dir=/tmp/out
echo "BASELINE train_wall_s $(( $(date +%s) - start ))"

python /tmp/payload/job/dump_scalars.py /tmp/out
# halo's own scorer, from the base commit; its result is extra, so a refusal does not fail the job
python scripts/benchmarks/reference/rl_metrics.py grpo-environmental /tmp/out \
  --config /tmp/payload/baseline.yaml --gpus 3 --out /tmp/out/result.json --tree /tmp/halo \
  && echo "BASELINE_RL_METRICS $(python -c "import json; print(json.dumps(json.load(open('/tmp/out/result.json'))))")" \
  || echo "BASELINE rl_metrics refused this run"
