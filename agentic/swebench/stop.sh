#!/usr/bin/env bash
# Stop every worker of this run and the vLLM servers they started.
#
# Two kills are needed: launch.sh starts each worker with setsid (its own
# process group, pid in $LOGD/worker_gpu<G>.pid), and each worker starts its vLLM
# server with start_new_session, so the server is in a THIRD group that a kill of
# the worker's group does not reach. Servers are matched by the run's own port
# range, not by a name pattern, so nothing else on the box is touched.
set -uo pipefail
: "${SWEBV_ROOT:?set SWEBV_ROOT (must match the value launch.sh was run with)}"
: "${LOGD:=$SWEBV_ROOT/logs}"
: "${BASE_PORT:=8200}"
: "${GPUS:=0,1}"

for g in ${GPUS//,/ }; do
  pf="$LOGD/worker_gpu$g.pid"
  [ -f "$pf" ] || continue
  p=$(cat "$pf")
  if kill -0 "$p" 2>/dev/null; then
    echo "worker gpu$g: killing group $p"
    kill -- "-$p" 2>/dev/null || kill "$p" 2>/dev/null
  else
    echo "worker gpu$g: pid $p not running"
  fi
done

sleep 5
# servers: anything listening on BASE_PORT+gpu
for g in ${GPUS//,/ }; do
  port=$((BASE_PORT + g))
  pids=$(ss -lptnH "sport = :$port" 2>/dev/null |
         grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
  for p in $pids; do
    pg=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
    echo "server on port $port: killing group ${pg:-$p}"
    [ -n "${pg:-}" ] && kill -- "-$pg" 2>/dev/null || kill "$p" 2>/dev/null
  done
done

sleep 20
echo "compute apps still on GPUs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '
echo
