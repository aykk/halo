#!/usr/bin/env bash
# runs inside the trainer job: base and head interleaved on the same machines, fresh servers before every launch,
# each launch scored and judged by the base's own kit. head is the base commit plus OVERLAY_B64 (a gzip'd git diff)
# when that is set, else HEAD_COMMIT, else the base itself (an a/a run).
set -uo pipefail

BASE_COMMIT=db5cca3f2f529557a50dc9c76d116469dfbbdb32
HEAD_COMMIT=${HEAD_COMMIT:-$BASE_COMMIT}
ORDER=${ORDER:-"base head head base base head"}
RANKS=${RANKS:-2}
SERVER_COUNT=${SERVER_COUNT:-1}
# the first step of the scorer's window: the kit's 3, or 2 for a launch of two steps
FROM_STEP=${FROM_STEP:-3}
# trainer and server gpus together, the count the kit's rate divides by
GPUS=${GPUS:-3}
# the job sees every core of its host and is granted fewer
CORES=${CORES:-40}
# the server job of the network group, or SERVER_HOST where the servers run in this job
HOST=${SERVER_HOST:-"${HF_NETWORK_GROUP_PREFIX:-}vllm"}
CONTROL="http://$HOST:9000"
CONFIG=/tmp/bench.yaml

# ray sizes its pools by the host's cores and runs out of threads
export RAY_num_server_call_thread=2 RAY_prestart_worker_first_driver=0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 RAYON_NUM_THREADS=8
# glibc gives each thread a stack of the stack limit: a large limit makes pthread_create fail with EAGAIN under ray's
# thread count ("can't start new thread"), which stopped two launches
ulimit -s 8192 2>/dev/null
echo "AA_STACK_KIB $(ulimit -s)"

fail() { echo "AA_FAILED $1"; curl -s -m 20 "$CONTROL/stop" >/dev/null; exit 1; }

# the log's tail holds torchrun's summary of the ranks it killed, not the error that stopped the first one
first_error() {
  echo "AA_ERROR_LINES"
  grep -a -E "Error|Exception|CUDA out of memory|Killed" "$1" | cut -c1-300 | sort | uniq -c | sort -rn | head -n 15
  echo "AA_FIRST_TRACEBACK"
  grep -a -m1 -B3 -A45 "Traceback (most recent call last)" "$1" | cut -c1-500
}

git clone --quiet https://github.com/whitecircle/halo.git /tmp/base || fail "clone"
cp -r /tmp/base /tmp/head
git -C /tmp/base checkout --quiet "$BASE_COMMIT" || fail "base checkout"
if [ -n "${OVERLAY_B64:-}" ]; then
  git -C /tmp/head checkout --quiet "$BASE_COMMIT" || fail "head checkout"
  echo "$OVERLAY_B64" | base64 -d | gunzip | git -C /tmp/head apply || fail "head overlay"
  echo "AA_HEAD_DIFF $(git -C /tmp/head diff --shortstat)"
else
  git -C /tmp/head checkout --quiet "$HEAD_COMMIT" || fail "head checkout"
fi
mkdir -p /tmp/logs /tmp/results

# one config for both sides: the payload's as it is where it names its servers (a config a rerun launches with no
# script around it), else the payload's plus the servers this job group started; a list of another length gives way
if grep -q '^rollout_server_configs:' /tmp/payload/bench.yaml \
  && [ "$(grep -c '^- url:' /tmp/payload/bench.yaml)" -eq "$SERVER_COUNT" ]; then
  cp /tmp/payload/bench.yaml "$CONFIG"
else
  {
    python3 -c "import sys, yaml
config = yaml.safe_load(open('/tmp/payload/bench.yaml'))
config.pop('rollout_server_configs', None)
sys.stdout.write(yaml.safe_dump(config, sort_keys=False))"
    echo "rollout_server_configs:"
    # group ports below the ephemeral range: with four servers a default port in it was already taken
    for n in $(seq 0 $((SERVER_COUNT - 1))); do
      echo "- url: \"http://$HOST:$((8000 + n))\""
      echo "  group_port: $((29600 + n))"
    done
  } > "$CONFIG"
fi

healthy() {
  for n in $(seq 0 $((SERVER_COUNT - 1))); do
    curl -sf -m 5 "http://$HOST:$((8000 + n))/health" >/dev/null || return 1
  done
}

fresh_servers() {
  local side=${1:-}
  curl -sf -m 120 "$CONTROL/restart${side:+?side=$side}" >/dev/null || return 1
  sleep 5
  # SERVER_WAIT caps the wait in seconds: a server that hangs at start costs no more than that
  for _ in $(seq 1 $(( ${SERVER_WAIT:-1200} / 5 ))); do
    healthy && return 0
    curl -sf -m 5 "$CONTROL/alive" >/dev/null || { echo "AA_SERVER_DIED"; return 1; }
    sleep 5
  done
  return 1
}

# the server job answers on the control port once its payload is unpacked
for _ in $(seq 1 120); do curl -s -m 5 "$CONTROL/" >/dev/null && break; sleep 5; done

job_start=$(date +%s)
i=0
for side in $ORDER; do
  i=$((i + 1))
  tree=/tmp/$side
  out=/tmp/out/$i-$side
  log=/tmp/logs/$i-$side.log
  server_start=$(date +%s)
  # the wall clock of the restart, against the server log's own timestamps
  echo "AA_SERVER_START_UTC $i $(date -u +%m-%d) $(date -u +%T)"
  if [ -n "${OVERLAP_START:-}" ]; then
    # the trainer starts beside the fresh servers and waits for them itself, through rollout_connection_timeout
    curl -sf -m 120 "$CONTROL/restart?side=$side" >/dev/null || fail "servers did not restart before launch $i"
    # a server that dies or hangs at start stops the trainer at once, not after its 900 s wait
    (
      for _ in $(seq 1 $(( ${SERVER_WAIT:-1200} / 2 ))); do
        healthy && { echo "AA_SERVERS_READY $i $(( $(date +%s) - server_start ))"; exit 0; }
        curl -sf -m 5 "$CONTROL/alive" >/dev/null || break
        sleep 2
      done
      echo "AA_SERVER_DIED"
      pkill -f torchrun
    ) &
    ready_watch=$! overlap="--rollout_connection_timeout=900"
  else
    fresh_servers "$side" || fail "servers not healthy before launch $i"
    echo "AA_SERVERS_READY $i $(( $(date +%s) - server_start ))"
    ready_watch="" overlap=""
  fi
  # each engine's running and waiting requests, kv use and generated tokens, every 5 s
  python3 /tmp/payload/job/telemetry.py sample "$HOST" "$SERVER_COUNT" > "/tmp/logs/$i-$side.engines" 2>/dev/null &
  engine_sampler=$!
  cd "$tree"
  echo "AA_LAUNCH $i $side commit $(git rev-parse HEAD) imports $(PYTHONPATH=$tree python -c 'import halo; print(halo.__file__)')"
  start=$(date +%s)
  # the gpus' peak memory over the launch, sampled: the trainer's are the first RANKS
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > "/tmp/logs/$i-$side.mem" 2>/dev/null &
  memory_sampler=$!
  # the job's task count over the launch, and the commands holding the most tasks: a launch that runs out of threads
  # shows which process took them
  while :; do
    echo "$(date +%s) $(cat /sys/fs/cgroup/pids.current 2>/dev/null) $(ps -eLo comm --no-headers | sort | uniq -c | sort -rn | head -n 3 | tr -s ' ' | tr '\n' ';')"
    sleep 2
  done > "/tmp/logs/$i-$side.tasks" 2>/dev/null &
  task_sampler=$!
  # a launch the job's timeout cuts still leaves its finished steps in the job log
  touch "$log"
  tail -F "$log" 2>/dev/null | grep --line-buffered -a -E "'(loss|reward)'" \
    | sed -u -E "s/^(.{0,4000}).*/AA_LIVE $i-$side \1/" &
  # TRAINER_ARGS overrides config keys on both sides alike (--key=value), for a development point (a step count);
  # TRAINER_ARGS_<i> adds keys for launch i alone, for a point that compares two values of a key in one job
  # CORES=0 leaves the trainer unpinned, for a host that grants every core it shows
  pin=""
  [ "$CORES" -gt 0 ] && pin="taskset -c 0-$((CORES - 1))"
  launch_args="TRAINER_ARGS_$i"
  [ -n "${!launch_args:-}" ] && echo "AA_LAUNCH_ARGS $i ${!launch_args}"
  env ${TRAINER_GPUS:+CUDA_VISIBLE_DEVICES=$TRAINER_GPUS} PYTHONPATH=$tree $pin torchrun --nproc_per_node="$RANKS" scripts/training/grpo/environmental.py \
    "$CONFIG" --output_dir="$out" ${TRAINER_ARGS:-} ${!launch_args:-} $overlap 2>&1 \
    | tee "$log" | python3 -u /tmp/payload/job/telemetry.py stamp > "$log.ts" \
    || { first_error "$log"; tail -n 40 "$log" | cut -c1-500; echo "AA_TASKS_PEAK"; sort -k2 -n -r "/tmp/logs/$i-$side.tasks" | head -n 5 | cut -c1-300; fail "launch $i ($side) exited non-zero"; }
  pkill -f "tail -F $log"
  kill "$memory_sampler" "$task_sampler" "$engine_sampler" $ready_watch 2>/dev/null
  # seconds from the trainer's start to each startup phase, and the engines' load over the launch
  echo "AA_STARTUP $i $side $(python3 /tmp/payload/job/telemetry.py startup "$log.ts" "$start")"
  # STARTUP_TRACE prints the trainer's log lines up to its first step, each at its second from the start, once each
  if [ -n "${STARTUP_TRACE:-}" ]; then
    awk -v t0="$start" '/'"'"'loss'"'"'/ { exit } / - (INFO|WARNING) - / { text = substr($0, index($0, " - ") + 3, 150); if (!seen[text]++) printf "AA_TRACE %d %s\n", $1 - t0, text }' \
      "$log.ts" | head -n 200
  fi
  echo "AA_ENGINES $i $side $(python3 /tmp/payload/job/telemetry.py engines "/tmp/logs/$i-$side.engines")"
  echo "AA_TASKS_PEAK $i $side $(sort -k2 -n -r "/tmp/logs/$i-$side.tasks" | head -n 1 | cut -c1-300)"
  peaks=$(awk -F', ' '$2 > peak[$1] { peak[$1] = $2 } END { for (gpu in peak) print gpu ":" peak[gpu] }' "/tmp/logs/$i-$side.mem" | sort -n)
  echo "AA_PEAK_MIB $i $side" $peaks
  echo "AA_LAUNCH_WALL $i $side $(( $(date +%s) - start ))"
  echo "AA_PACKED $i $side $(grep -a -m1 -o 'Packed micro-batches.*' "$log" | cut -c1-200 || true)"
  # the base's scorer scores both sides, so the head's own copy never scores the head
  python /tmp/base/scripts/benchmarks/reference/rl_metrics.py grpo-environmental "$out" --config "$CONFIG" \
    --gpus "$GPUS" --log "$log" --out "/tmp/results/$i-$side.json" --tree "$tree" --from-step "$FROM_STEP" \
    || fail "scorer refused launch $i"
  python /tmp/payload/job/dump_scalars.py "$out" | sed "s/^BASELINE_STEP /AA_STEP $i-$side /"
  # launch 1 fetched the model and the dataset; every later launch reads the same cached copies
  export HF_HUB_OFFLINE=1
  echo "AA_ELAPSED $i $(( $(date +%s) - job_start ))"
done

curl -s -m 60 "$CONTROL/stop" >/dev/null
echo "AA_DATASET $(ls -d ~/.cache/huggingface/hub/datasets--*/snapshots/* 2>/dev/null | tr '\n' ' ')"
# the kit's noise rule needs 3 repeats a side; a shorter order is a smoke run with nothing to judge
if [ "$(ls /tmp/results/*-base.json 2>/dev/null | wc -l)" -ge 3 ] && [ "$(ls /tmp/results/*-head.json 2>/dev/null | wc -l)" -ge 3 ]; then
  cd /tmp/base && PYTHONPATH=/tmp/base python /tmp/payload/job/judge.py /tmp/results
fi
echo "AA_DONE"
