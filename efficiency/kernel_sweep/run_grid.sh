#!/usr/bin/env bash
# Runs the full decode-kernel grid: `kernel_sweep.py --kernel paired` (FA3, K4V4, K4V2 and K2V2 back
# to back at every shape) over 9 context lengths x 8 batch sizes = 72 shapes, with per-shape
# autotuning and burst clock/power sampling (idle 3 s, then 10 timed graph replays of 5 launches each).
#
# Usage: run_grid.sh GPU [--out PATH] [--legacy-mode] [-- EXTRA kernel_sweep.py ARGS]
#   GPU        which GPU to use (sets CUDA_VISIBLE_DEVICES); check it is free first
#              (nvidia-smi -i GPU --query-gpu=memory.used,--format=csv) before running this.
#   --out PATH JSONL output file (default: outputs/efficiency/kernel_sweep/grid.jsonl); the run
#              resumes an existing file, so a second run after an interruption is cheap.
#   --legacy-mode  also pass --legacy-mode to kernel_sweep.py (single-warp merge). The default is the
#              wide small-batch merge.
#
# A full run takes several hours.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 GPU [--out PATH] [--legacy-mode] [-- EXTRA ARGS]" >&2
  exit 1
fi
GPU="$1"
shift

OUT="outputs/efficiency/kernel_sweep/grid.jsonl"
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --legacy-mode) EXTRA+=(--legacy-mode); shift ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$(dirname "$OUT")"

CUDA_VISIBLE_DEVICES="$GPU" python "$HERE/kernel_sweep.py" \
  --kernel paired --autotune --burst --pause 3 --iters 10 --reps 5 --max-bytes 76e9 \
  --out "$OUT" "${EXTRA[@]}"
