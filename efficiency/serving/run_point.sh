#!/usr/bin/env bash
# One (arm, batch size, context) point of the SealKV serving sweep.
#
#   run_point.sh <bf16|k4v4|k4v2|k2v2> N GPU [--context 16k|32k|64k] [--reps R] [--legacy-mode]
#                [--dry-run] [-- EXTRA sweep_512.py ARGS]
#
# ARM is the SealKV width, selected as sealkv_vllm selects it (SEALKV_KBITS/SEALKV_VBITS).
# bf16 is the same vLLM build with the plugin disabled (--no-plugin); it is the baseline for SealKV speedups.
# GPU is a device index (sets CUDA_VISIBLE_DEVICES); check it is free first, e.g.
# `nvidia-smi -i GPU --query-gpu=memory.used --format=csv`.
#
# --context sets the prompt-token target and, at 64K, the YaRN factor (Qwen3-8B's own 40,960-position
# limit needs the YaRN hook at 64K):
#   16k (default)  --prompt-tokens 15768   32k  --prompt-tokens 32152   64k  --prompt-tokens 64920 --yarn-factor 4.0
# Each target is the context minus the 616 generated tokens (--gbase 104 + --gen 512). sweep_512.py
# tiles whole sentences up to the target, giving prompts of 15,336 / 31,248 / 63,144 tokens.
#
# --legacy-mode passes --legacy-mode to sweep_512.py (SDPA prompt attention, the one-warp merge, and so
# on). The default is the wide small-batch merge with FA3 prompt attention.
#
# SEALKV_POOL_BYTES_PER_TOK=1 is set for every SealKV arm. The plugin keeps the KV cache in its own
# per-slot arrays and never reads vLLM's paged pool, so the declared page size is bookkeeping only.
# At the real footprint (109-141 B per token), vLLM also allocates an unused paged copy (about 0.6 GiB
# per pool slot) and caps the batch size near 32. Leave it unset only to measure that unused
# allocation; this is a capacity diagnostic, not a throughput number.
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

case "${1:-}" in -h|--help) usage; exit 0 ;; esac   # before the positional arguments are read
if [[ $# -lt 3 ]]; then usage; exit 2; fi
ARM="$1"; N="$2"; GPU="$3"; shift 3
CONTEXT="16k"
REPS=2
EXTRA=()
DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --context) CONTEXT="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --legacy-mode) EXTRA+=(--legacy-mode); shift ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

case "$CONTEXT" in
  16k) PROMPT=15768; YARN="" ;;
  32k) PROMPT=32152; YARN="" ;;
  64k) PROMPT=64920; YARN="4.0" ;;
  *) echo "run_point.sh: unknown --context '$CONTEXT' (want 16k, 32k or 64k)" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="$GPU"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

CMD=(python "$HERE/sweep_512.py" --n "$N" --reps "$REPS" --prompt-tokens "$PROMPT")
[[ -n "$YARN" ]] && CMD+=(--yarn-factor "$YARN")

case "$(tr '[:upper:]' '[:lower:]' <<<"$ARM")" in
  bf16) CMD+=(--no-plugin) ;;
  k4v4) export SEALKV_POOL_BYTES_PER_TOK=1; export SEALKV_KBITS=4 SEALKV_VBITS=4; CMD+=(--plugin --kbits 4 --vbits 4) ;;
  k4v2) export SEALKV_POOL_BYTES_PER_TOK=1; export SEALKV_KBITS=4 SEALKV_VBITS=2; CMD+=(--plugin --kbits 4 --vbits 2) ;;
  k2v2) export SEALKV_POOL_BYTES_PER_TOK=1; export SEALKV_KBITS=2 SEALKV_VBITS=2; CMD+=(--plugin --kbits 2 --vbits 2) ;;
  *) echo "run_point.sh: unknown arm '$ARM' (want bf16, k4v4, k4v2 or k2v2)" >&2; exit 2 ;;
esac
CMD+=("${EXTRA[@]}")

if [[ "$DRY" == 1 ]]; then
  echo "CUDA_VISIBLE_DEVICES=$GPU VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 ${SEALKV_POOL_BYTES_PER_TOK+SEALKV_POOL_BYTES_PER_TOK=$SEALKV_POOL_BYTES_PER_TOK }${SEALKV_KBITS+SEALKV_KBITS=$SEALKV_KBITS SEALKV_VBITS=$SEALKV_VBITS }${CMD[*]}"
  exit 0
fi
exec "${CMD[@]}"
