#!/usr/bin/env bash
# wait for an a/a trainer job to finish or fail, stop both jobs, then save the logs and print the verdict.
# usage: bash watch_aa.sh <trainer job id> <server job id> <results dir> [minutes]
# results dir: competition/artifacts/async_rl/<name>; logs are gitignored, so add them with git add -f
set -uo pipefail

trainer=$1
server=$2
results=$3
minutes=${4:-85}
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
hf() { python -m huggingface_hub.cli.hf "$@" 2>&1 | grep -a -v -i 'skill'; }
status() { hf jobs ps -a | awk -F'\t' -v id="$1" '$1 == id {print $(NF-1)}'; }

reason=timeout
deadline=$(( $(date +%s) + minutes * 60 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  log=$(hf jobs logs "$trainer" | tail -n 200)
  if printf '%s' "$log" | grep -a -q '^AA_DONE'; then reason=finished; break; fi
  if printf '%s' "$log" | grep -a -q '^AA_FAILED'; then reason=failed; break; fi
  case "$(status "$trainer")" in RUNNING|SCHEDULING|"") ;; *) reason=ended; break ;; esac
  sleep 60
done

# both jobs bill until they end; the trainer asks the server to stop, this covers a hang
hf jobs cancel "$server" >/dev/null
[ "$reason" = finished ] || hf jobs cancel "$trainer" >/dev/null

mkdir -p "$results"
hf jobs logs "$trainer" > "$results/trainer.log"
hf jobs logs "$server" > "$results/server.log"
echo "reason: $reason   trainer: $(status "$trainer")   server: $(status "$server")"
grep -a '^AA_LAUNCH\|^AA_FAILED\|^AA_DATASET\|^base repeats\|^head repeats\|^noise margin\|^check \|^AA_DONE' "$results/trainer.log" | cut -c1-300
