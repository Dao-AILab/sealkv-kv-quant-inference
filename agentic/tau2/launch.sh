#!/usr/bin/env bash
# Brings up one box for a tau2-bench study, for one --domain: one or more user-simulator servers
# (Qwen3-32B BF16, TP=2 each; they stay up for every arm) and one agent worker per agent GPU, each
# paired with a user-sim port.
#
# Default layout (8 GPUs per box): agent workers on GPUs 0-3, two TP=2 user-sims on GPUs 4-7. The
# user-sim needs TP=2 to hold a 40960-token context (see usersim_cmd in tau2_arms.py). On a 2-GPU box,
# run one agent worker and a TP=1 user-sim with a shorter --usersim-max-len. That is a deviation from
# the default layout.
#
# Usage:
#   ./launch.sh --domain airline                       # default layout: agent GPUs 0-3, user-sims on 4,5 and 6,7
#   ./launch.sh --domain airline --agent-gpus 0 \
#               --usersim-gpus 1 --usersim-tp 1 --usersim-max-len 8192   # 2-GPU smoke test (a deviation)
#   MODE=usersim ./launch.sh --domain airline           # start the user-sim(s) only
#   MODE=workers ./launch.sh --domain airline            # assume user-sim(s) already up, start workers only
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${TAU2_RES:?set TAU2_RES (a directory with room for the queue, servers, logs)}"
: "${TAU2_VLLM_PY:=python3}"
: "${TAU2_HF_HOME:?set TAU2_HF_HOME (the HF cache holding Qwen3-32B)}"
BOX=$(hostname)
DOMAIN=""
AGENT_GPUS="0 1 2 3"
USERSIM_GPUS_A="4,5"
USERSIM_GPUS_B="6,7"
USERSIM_TP=2
USERSIM_MAX_LEN=40960
LEGACY_MODE_FLAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2 ;;
    --agent-gpus) AGENT_GPUS="$2"; shift 2 ;;
    --usersim-gpus) USERSIM_GPUS_A="$2"; USERSIM_GPUS_B=""; shift 2 ;;
    --usersim-tp) USERSIM_TP="$2"; shift 2 ;;
    --usersim-max-len) USERSIM_MAX_LEN="$2"; shift 2 ;;
    --legacy-mode) LEGACY_MODE_FLAG="--legacy-mode"; shift 1 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$DOMAIN" ] || { echo "usage: launch.sh --domain airline|retail [--agent-gpus ...] ..." >&2; exit 2; }
mkdir -p "$TAU2_RES/servers" "$TAU2_RES/logs" "$TAU2_RES/pids" "$TAU2_RES/alerts" "$TAU2_RES/gates/$DOMAIN" "$TAU2_RES/queue/$DOMAIN"
say(){ echo "[launch $(date -u +%FT%TZ) $BOX domain=$DOMAIN] $*"; }

usersim(){ # port gpus
  local port=$1 gpus=$2
  local log="$TAU2_RES/servers/usersim_${BOX}_${port}.log"
  if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then say "usersim $port already up"; return; fi
  say "starting usersim on GPUs $gpus port $port (TP=$USERSIM_TP, max-model-len $USERSIM_MAX_LEN) -> $log"
  # no expandable_segments here: that allocator mode breaks the CUDA-IPC handles of vLLM's TP custom all-reduce
  CUDA_VISIBLE_DEVICES="$gpus" HF_HOME="$TAU2_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    VLLM_USE_DEEP_GEMM=0 VLLM_DEEP_GEMM_WARMUP=skip \
    TRITON_CACHE_DIR="${TAU2_TRITON_ROOT:-$HOME/tau2_local}/.triton_usersim_$port" \
    setsid -f nohup "$TAU2_VLLM_PY" -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen3-32B --served-model-name usersim --port "$port" --tensor-parallel-size "$USERSIM_TP" \
      --dtype bfloat16 --max-model-len "$USERSIM_MAX_LEN" --gpu-memory-utilization 0.90 --enable-prefix-caching \
      --disable-log-requests $([ "$USERSIM_TP" -gt 1 ] && echo --disable-custom-all-reduce) \
      >> "$log" 2>&1 < /dev/null
}

MODE="${MODE:-all}"
PORTS=(8101); GPULIST=("$USERSIM_GPUS_A")
[ -n "$USERSIM_GPUS_B" ] && { PORTS+=(8102); GPULIST+=("$USERSIM_GPUS_B"); }
if [ "$MODE" != "workers" ]; then
  for i in "${!PORTS[@]}"; do usersim "${PORTS[$i]}" "${GPULIST[$i]}"; done
fi
for port in "${PORTS[@]}"; do
  for i in $(seq 1 240); do curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 5; done
  curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && say "usersim $port healthy" \
    || { say "usersim $port FAILED to start (see $TAU2_RES/servers/usersim_${BOX}_${port}.log)"; exit 1; }
done
# one probe request per user-sim (thinking disabled), so a broken template shows up here, not in the first simulation
for port in "${PORTS[@]}"; do
  curl -sf "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"usersim","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print("usersim probe:", repr(r["choices"][0]["message"]["content"])[:80])' \
    || say "usersim $port probe FAILED"
done
[ "$MODE" = "usersim" ] && { say "user-sim(s) up (MODE=usersim); workers not started"; exit 0; }

i=0
for g in $AGENT_GPUS; do
  port=$((8000 + g))
  us=${PORTS[$((i % ${#PORTS[@]}))]}
  say "starting worker gpu$g (agent port $port, usersim $us, domain $DOMAIN)"
  CUDA_VISIBLE_DEVICES="$g" setsid -f nohup python3 "$HERE/tau2_worker.py" --domain "$DOMAIN" --gpu "$g" \
    --port "$port" --usersim-port "$us" --box "$BOX" $LEGACY_MODE_FLAG \
    >> "$TAU2_RES/logs/worker_${BOX}_gpu${g}.stdout" 2>&1 < /dev/null
  sleep 2
  pgrep -f "[t]au2_worker.py --domain $DOMAIN --gpu $g " | head -1 > "$TAU2_RES/pids/worker_${BOX}_gpu$g.pid"
  i=$((i + 1))
done
say "launched; status: TAU2_RES=$TAU2_RES python3 $HERE/status.py --domain $DOMAIN"
