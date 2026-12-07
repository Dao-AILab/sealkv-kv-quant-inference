#!/usr/bin/env bash
# Runs a batch-size grid of run_point.sh for one or more (context, arm) pairs. Each point gets a fresh
# vLLM engine: an engine is never reused across batch sizes.
#
# Usage:
#   run_grid.sh GPU --contexts 16k,32k,64k --arms bf16,k4v4,k4v2,k2v2 [--batches 1,2,4,8,16,32]
#               [--out DIR] [--legacy-mode] [--dry-run] [-- EXTRA run_point.sh ARGS]
#
# --batches defaults to a short capacity-finding ladder (1,2,4,8,16,32,64,96,128). When the engine
# reports capacity_ok=0, or fails to start (for example, out of memory), that (context, arm) ladder
# stops early. This is a search over batch size, not a full re-measurement of a grid.
#
# Checks the GPU is idle (nvidia-smi --query-gpu=memory.used) before the first point, and stops each
# engine by its own PID before starting the next so two points never share the GPU.
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

case "${1:-}" in -h|--help) usage; exit 0 ;; esac   # before the positional arguments are read
if [[ $# -lt 1 ]]; then usage; exit 2; fi
GPU="$1"; shift
CONTEXTS="16k"
ARMS="bf16,k4v4,k4v2,k2v2"
BATCHES="1,2,4,8,16,32,64,96,128"
OUT="outputs/efficiency/serving"
DRY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --contexts) CONTEXTS="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --batches) BATCHES="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --legacy-mode) EXTRA+=(--legacy-mode); shift ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run_grid.sh: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"

IFS=',' read -r -a CTXS <<<"$CONTEXTS"
IFS=',' read -r -a ARMLIST <<<"$ARMS"
IFS=',' read -r -a BLIST <<<"$BATCHES"

if [[ "$DRY" != 1 ]]; then
  used="$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "?")"
  echo "run_grid.sh: GPU $GPU memory.used = ${used} MiB before starting (check this is near-idle)"
fi

for ctx in "${CTXS[@]}"; do
  for arm in "${ARMLIST[@]}"; do
    logf="$OUT/sweep_${arm}_${ctx}.jsonl"
    for b in "${BLIST[@]}"; do
      cmd=("$HERE/run_point.sh" "$arm" "$b" "$GPU" --context "$ctx" "${EXTRA[@]}")
      if [[ "$DRY" == 1 ]]; then
        echo "[dry-run] ${cmd[*]} >> $logf"
        continue
      fi
      echo "run_grid.sh: $arm @ $ctx, N=$b"
      line="$("${cmd[@]}" 2>>"$OUT/sweep_${arm}_${ctx}.log")"
      rc=$?
      if [[ $rc -ne 0 ]]; then
        echo "run_grid.sh: $arm @ $ctx N=$b failed (rc=$rc); stopping this (context, arm)'s ladder" >&2
        break
      fi
      echo "$line" >> "$logf"
      if [[ "$line" != *'"capacity_ok": 1'* ]]; then
        echo "run_grid.sh: $arm @ $ctx N=$b: capacity_ok=0; stopping this (context, arm)'s ladder"
        break
      fi
    done
  done
done
