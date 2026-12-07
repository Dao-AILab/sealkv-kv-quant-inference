#!/usr/bin/env bash
# Run NVIDIA compute-sanitizer over tests/tools/sanitizer_exercise.py, the small driver that launches every SealKV
# device kernel (fused decode at each width, the merge, the Triton helpers and one plugin pool step).
#
# Each tool (memcheck, initcheck, synccheck, racecheck) runs in its own process; the script passes when every tool
# reports 0 errors. racecheck always uses the driver's --tiny shapes because it is much slower than the others.
#
# Usage:
#   scripts/run_sanitizer.sh [--tiny] [--tools LIST] [--widths LIST] [--sanitizer PATH] [--reports DIR] [--dry-run]
#
# Options:
#   --tiny            use the driver's small shapes for every tool (the required test tier uses this)
#   --tools LIST      comma-separated subset of memcheck,initcheck,synccheck,racecheck (default: all four)
#   --widths LIST     comma-separated K/V widths to exercise, each in its own process, because the plugin reads
#                     SEALKV_KBITS/SEALKV_VBITS at import (default: 4/4,4/2,2/2)
#   --sanitizer PATH  compute-sanitizer binary (default: $CUDA_HOME/bin/compute-sanitizer, then PATH; install one
#                     with scripts/install_cuda.sh --with-sanitizer or a full CUDA 12.x toolkit)
#   --reports DIR     where the per-run logs go (default: <repo>/test_reports)
#   --dry-run         print the commands without running them
#   -h, --help        print this help
#
# Needs one H100 (set CUDA_VISIBLE_DEVICES). Exit status: 0 when all runs are clean, 1 otherwise, 2 on usage errors.
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TINY=0
TOOLS="memcheck,initcheck,synccheck,racecheck"
WIDTHS="4/4,4/2,2/2"
SAN=""
REPORTS="$ROOT/test_reports"
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tiny) TINY=1; shift;;
    --tools) TOOLS="${2:?--tools needs a list}"; shift 2;;
    --tools=*) TOOLS="${1#*=}"; shift;;
    --widths) WIDTHS="${2:?--widths needs a list}"; shift 2;;
    --widths=*) WIDTHS="${1#*=}"; shift;;
    --sanitizer) SAN="${2:?--sanitizer needs a path}"; shift 2;;
    --sanitizer=*) SAN="${1#*=}"; shift;;
    --reports) REPORTS="${2:?--reports needs a directory}"; shift 2;;
    --reports=*) REPORTS="${1#*=}"; shift;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "run_sanitizer.sh: unknown option '$1' (see --help)" >&2; exit 2;;
  esac
done

DRIVER="$ROOT/tests/tools/sanitizer_exercise.py"
[ -f "$DRIVER" ] || { echo "run_sanitizer.sh: $DRIVER is missing" >&2; exit 2; }
if [ -z "$SAN" ]; then
  if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/compute-sanitizer" ]; then SAN="$CUDA_HOME/bin/compute-sanitizer"
  else SAN="$(command -v compute-sanitizer || true)"; fi
fi
if [ -z "$SAN" ] && [ "$DRY" = 0 ]; then
  echo "run_sanitizer.sh: compute-sanitizer not found; pass --sanitizer PATH or run" \
       "scripts/install_cuda.sh --with-sanitizer" >&2
  exit 2
fi
PYTHON="${PYTHON:-python}"
mkdir -p "$REPORTS"
export PYTHONDONTWRITEBYTECODE=1
FAILED=0
IFS=',' read -r -a TOOL_LIST <<< "$TOOLS"
IFS=',' read -r -a WIDTH_LIST <<< "$WIDTHS"
for w in "${WIDTH_LIST[@]}"; do
  kb="${w%/*}"; vb="${w#*/}"
  for t in "${TOOL_LIST[@]}"; do
    case "$t" in memcheck|initcheck|synccheck|racecheck) ;;
      *) echo "run_sanitizer.sh: unknown tool '$t'" >&2; exit 2;; esac
    args=()
    if [ "$TINY" = 1 ] || [ "$t" = racecheck ]; then args+=(--tiny); fi
    log="$REPORTS/sanitizer_${t}_k${kb}v${vb}.txt"
    cmd=("${SAN:-compute-sanitizer}" --tool "$t" --error-exitcode 99 "$PYTHON" "$DRIVER" "${args[@]}")
    if [ "$DRY" = 1 ]; then echo "SEALKV_KBITS=$kb SEALKV_VBITS=$vb ${cmd[*]}"; continue; fi
    echo "[run_sanitizer] K${kb}V${vb} $t"
    SEALKV_KBITS="$kb" SEALKV_VBITS="$vb" "${cmd[@]}" > "$log" 2>&1
    rc=$?
    summary="$(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$log" | tail -1)"
    if [ "$rc" = 0 ] && ! grep -qE 'ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]' "$log"; then
      echo "[run_sanitizer] K${kb}V${vb} $t: clean (${summary:-no summary line})"
    else
      echo "[run_sanitizer] K${kb}V${vb} $t: FAILED rc=$rc (${summary:-see $log})"; FAILED=1
    fi
  done
done
exit "$FAILED"
