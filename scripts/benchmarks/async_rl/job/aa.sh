#!/usr/bin/env bash
# runs inside the trainer job: an a/a comparison of unmodified halo against itself, base and head interleaved on
# the same machines, a fresh server before every launch, each launch scored and judged by the base's own kit.
set -uo pipefail

BASE_COMMIT=db5cca3f2f529557a50dc9c76d116469dfbbdb32
HEAD_COMMIT=${HEAD_COMMIT:-$BASE_COMMIT}
ORDER=${ORDER:-"base head head base base head"}
HOST="${HF_NETWORK_GROUP_PREFIX}vllm"
SERVER="http://$HOST:8000"
CONTROL="http://$HOST:9000"
CONFIG=/tmp/payload/bench.yaml

# the job sees every core of the node; ray sizes its pools by that and runs out of threads
export RAY_num_server_call_thread=2 RAY_prestart_worker_first_driver=0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 RAYON_NUM_THREADS=8

fail() { echo "AA_FAILED $1"; curl -s -m 20 "$CONTROL/stop" >/dev/null; exit 1; }

git clone --quiet https://github.com/whitecircle/halo.git /tmp/base || fail "clone"
cp -r /tmp/base /tmp/head
git -C /tmp/base checkout --quiet "$BASE_COMMIT" || fail "base checkout"
git -C /tmp/head checkout --quiet "$HEAD_COMMIT" || fail "head checkout"
mkdir -p /tmp/logs /tmp/results

fresh_server() {
  curl -sf -m 120 "$CONTROL/restart" >/dev/null || return 1
  sleep 5
  for _ in $(seq 1 180); do
    curl -sf -m 5 "$SERVER/health" >/dev/null && return 0
    sleep 5
  done
  return 1
}

# the server job starts its first server by itself; wait for the control port before asking for a fresh one
for _ in $(seq 1 120); do curl -s -m 5 "$CONTROL/" >/dev/null && break; sleep 5; done

i=0
for side in $ORDER; do
  i=$((i + 1))
  tree=/tmp/$side
  out=/tmp/out/$i-$side
  log=/tmp/logs/$i-$side.log
  fresh_server || fail "server not healthy before launch $i"
  cd "$tree"
  echo "AA_LAUNCH $i $side commit $(git rev-parse HEAD) imports $(PYTHONPATH=$tree python -c 'import halo; print(halo.__file__)')"
  start=$(date +%s)
  PYTHONPATH=$tree taskset -c 0-39 torchrun --nproc_per_node=2 scripts/training/grpo/environmental.py "$CONFIG" \
    --rollout_server_url="$SERVER" --output_dir="$out" > "$log" 2>&1 \
    || { tail -n 40 "$log" | cut -c1-400; fail "launch $i ($side) exited non-zero"; }
  echo "AA_LAUNCH_WALL $i $side $(( $(date +%s) - start ))"
  # the base's scorer scores both sides, so the head's own copy never scores the head
  python /tmp/base/scripts/benchmarks/reference/rl_metrics.py grpo-environmental "$out" --config "$CONFIG" \
    --gpus 3 --log "$log" --out "/tmp/results/$i-$side.json" --tree "$tree" || fail "scorer refused launch $i"
  python /tmp/payload/job/dump_scalars.py "$out" | sed "s/^BASELINE_STEP /AA_STEP $i-$side /"
  # launch 1 fetched the model and the dataset; every later launch reads the same cached copies
  export HF_HUB_OFFLINE=1
done

curl -s -m 60 "$CONTROL/stop" >/dev/null
echo "AA_DATASET $(ls -d ~/.cache/huggingface/hub/datasets--open-r1--DAPO-Math-17k-Processed/snapshots/* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
# the kit's noise rule needs 3 repeats a side; a shorter order is a smoke run with nothing to judge
if [ "$(ls /tmp/results/*-base.json 2>/dev/null | wc -l)" -ge 3 ] && [ "$(ls /tmp/results/*-head.json 2>/dev/null | wc -l)" -ge 3 ]; then
  cd /tmp/base && PYTHONPATH=/tmp/base python /tmp/payload/job/judge.py /tmp/results
fi
echo "AA_DONE"
