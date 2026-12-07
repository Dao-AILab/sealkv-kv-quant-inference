#!/usr/bin/env bash
# Fan the 500 SWE-bench Verified instances (manifest idx 0..499) over the GPUs in $GPUS. Each GPU runs
# the four arms in order (bf16 -> k4v4 -> k4v2 -> k2v2) and starts its next arm as soon as it finishes
# the previous one, with no barrier across GPUs.
#
# Sharding is round robin across the GPU list, not contiguous blocks. The dataset is sorted by
# repository, so contiguous shards would skew per-GPU wall time.
#
# Nothing runs in parallel within a GPU: one vLLM server (a 30B MoE) and one Docker container at a time.
#
# To restrict which GPUs a job may use (for example on a shared machine), wrap this script in your own
# lock mechanism. The script takes no lock, and one run can use every GPU in $GPUS at once.
#
# Usage:
#   ./launch.sh                          # GPUs 0,1, all four arms
#   GPUS=0 ARMS=bf16 ./launch.sh         # one GPU, one arm
#   DRY=1 ./launch.sh                    # print the plan, launch nothing
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${SWEBV_ROOT:?set SWEBV_ROOT (a directory with room for predictions, logs, Triton caches)}"
export SWEBV_ROOT
GPUS="${GPUS:-0,1}"
export GPUS   # preflight.sh runs as a CHILD PROCESS (`bash "$HERE/preflight.sh"`
              # below); a plain, non-exported assignment here would be invisible
              # to it and its GPU-busy check would silently check nothing.
ARMS="${ARMS:-bf16,k4v4,k4v2,k2v2}"
START="${START:-0}"; END="${END:-500}"
BASE_PORT="${BASE_PORT:-8200}"
LOGD="${LOGD:-$SWEBV_ROOT/logs}"
PY="${SWEBV_DRIVER_PY:-python3}"
DRY="${DRY:-0}"
LEGACY_MODE_FLAG=""
[ "${LEGACY_MODE:-0}" = "1" ] && LEGACY_MODE_FLAG="--legacy-mode"

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NG=${#GPU_ARR[@]}
TOTAL=$((END - START))
mkdir -p "$LOGD"

echo "=== SWE-bench Verified ==="
echo "root      : $SWEBV_ROOT"
echo "indices   : [$START, $END)  = $TOTAL instances"
echo "gpus      : ${GPU_ARR[*]}  ($NG workers, stride-$NG round robin)"
echo "arms      : $ARMS   (each GPU runs them in this order, no barrier)"
echo "ports     : $((BASE_PORT + GPU_ARR[0]))..  (BASE_PORT + gpu)"
echo "legacy mode: ${LEGACY_MODE:-0}"
echo "logs      : $LOGD"
echo

# ---- preflight is not optional: a missing venv or model wastes hours of GPU time
if [ "$DRY" != "1" ]; then
  if ! bash "$HERE/preflight.sh"; then
    echo
    echo "PREFLIGHT FAILED -- refusing to launch. Fix the items marked FAIL above."
    echo "(Re-run with DRY=1 to see the shard plan without launching.)"
    exit 1
  fi
fi

# ---- shard: plan_shards.py deals each arm's PENDING indices round robin (an
# arm that already has some predictions on disk owes only what is missing, so a
# relaunch after a crash is a no-op for finished instances).
SHARDD="$LOGD/shards"
"$PY" "$HERE/plan_shards.py" --start "$START" --end "$END" --gpus "$GPUS" \
      --arms "$ARMS" --out "$SHARDD" ${ONLY:+--only "$ONLY"} || exit 1
echo

if [ "$DRY" = "1" ]; then echo "DRY=1: shards written to $SHARDD, nothing launched."; exit 0; fi

# ---- launch one detached worker per GPU
for i in "${!GPU_ARR[@]}"; do
  g=${GPU_ARR[$i]}
  port=$((BASE_PORT + g))
  wl="$LOGD/worker_gpu$g.log"
  echo "launching gpu$g (port $port) -> $wl"
  setsid nohup "$PY" "$HERE/gpu_worker.py" \
      --gpu "$g" --port "$port" --shard "$SHARDD/shard_gpu$g.json" --arms "$ARMS" \
      $LEGACY_MODE_FLAG >> "$wl" 2>&1 &
  echo $! > "$LOGD/worker_gpu$g.pid"
  sleep 2      # stagger: simultaneous weight loads thrash the page cache
done

echo
echo "=== all $NG workers launched ==="
echo "watch:   tail -f $LOGD/worker_gpu*.log"
echo "status:  bash $HERE/status.sh"
echo "stop:    bash $HERE/stop.sh   (or: kill -- -\$(cat $LOGD/worker_gpu<G>.pid))"
echo "score:   bash $HERE/score_arm.sh <arm> <run_id>     # after an arm finishes everywhere"
