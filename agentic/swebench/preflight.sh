#!/usr/bin/env bash
# Every prerequisite the SWE-bench-Verified run needs, checked before any GPU is
# claimed. Each line prints PASS or FAIL with the exact path/command that decided
# it. Exit 0 only if every check passes.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default set here because this script often runs as a child process (launch.sh runs it with
# `bash`), and an unexported parent assignment is not visible to it. Without the default, an
# empty $GPUS would make the busy check pass without checking anything.
: "${GPUS:=0,1}"

FAILN=0
ok()   { printf '  PASS  %-34s %s\n' "$1" "${2:-}"; }
bad()  { printf '  FAIL  %-34s %s\n' "$1" "${2:-}"; FAILN=$((FAILN+1)); }
chkf() { [ -f "$2" ] && ok "$1" "$2" || bad "$1" "missing: $2"; }
chkd() { [ -d "$2" ] && ok "$1" "$2" || bad "$1" "missing: $2"; }

eval "$(python3 - "$HERE" <<'PYCFG'
import sys
sys.path.insert(0, sys.argv[1])
import arms as A
for k in ("ROOT", "VLLM_PY", "AGSTOP_PY", "HF_HOME", "PROMPT_BASE"):
    print(f'{k}="{getattr(A, k)}"')
for arm, a in A.ARMS.items():
    print(f'OUT_{arm}="{a["outdir"]}"')
PYCFG
)"

echo "--- interpreters -----------------------------------------------------"
if command -v "$VLLM_PY" >/dev/null 2>&1; then
  v=$("$VLLM_PY" -c 'import vllm;print(vllm.__version__)' 2>/dev/null)
  [ "$v" = "0.16.0" ] && ok "vllm==0.16.0 (SWEBV_VLLM_PY)" "$v" \
                       || bad "vllm==0.16.0 (SWEBV_VLLM_PY)" "got '${v:-import failed}'"
  s=$("$VLLM_PY" -c 'import sealkv_vllm;print("ok")' 2>&1 | tail -1)
  [ "$s" = "ok" ] && ok "sealkv_vllm importable" "yes" \
                  || bad "sealkv_vllm importable" "$s (pip install -e . from the repo root into this interpreter)"
  d=$(CUDA_VISIBLE_DEVICES="" "$VLLM_PY" -m sealkv_vllm.serve --sealkv-dry-run \
      --model Qwen/Qwen3-0.6B --max-model-len 4096 2>&1)
  echo "$d" | grep -q "DRY-RUN parsed OK" && ok "sealkv_vllm.serve --sealkv-dry-run" "parsed OK" \
                                          || bad "sealkv_vllm.serve --sealkv-dry-run" "$(echo "$d" | tail -3)"
else
  bad "vLLM python (SWEBV_VLLM_PY)" "not found: $VLLM_PY"
fi
if command -v "$AGSTOP_PY" >/dev/null 2>&1; then
  # importing minisweagent prints a banner to stdout, so take the LAST line only
  a=$("$AGSTOP_PY" -c 'import agentstop,minisweagent,importlib.metadata as m;print(m.version("mini-swe-agent"))' 2>/dev/null | tail -1 | tr -d "\r'\"")
  [ "$a" = "1.17.5" ] && ok "mini-swe-agent==1.17.5 (SWEBV_AGSTOP_PY)" "$a" \
                      || bad "mini-swe-agent==1.17.5 (SWEBV_AGSTOP_PY)" "got '${a:-import failed}' -- run setup_agent_env.sh"
else
  bad "AgentStop python (SWEBV_AGSTOP_PY)" "not found: $AGSTOP_PY"
fi

echo "--- model + prompts --------------------------------------------------"
chkd "HF cache (SWEBV_HF_HOME)" "$HF_HOME"
MD="$HF_HOME/hub/models--Qwen--Qwen3-Coder-30B-A3B-Instruct"
if [ -d "$MD" ]; then
  sz=$(du -sh "$MD" 2>/dev/null | cut -f1)
  n=$(find "$MD" -name "*.safetensors" 2>/dev/null | wc -l)
  [ "$n" -ge 1 ] && ok "Qwen3-Coder-30B weights" "$sz, $n safetensors" \
                 || bad "Qwen3-Coder-30B weights" "dir exists but no safetensors -- run download_model.py"
else
  bad "Qwen3-Coder-30B weights" "missing: $MD (~57 GB download; run download_model.py)"
fi
chkf "manifest.json" "$PROMPT_BASE/manifest.json"
if [ -f "$PROMPT_BASE/manifest.json" ]; then
  nm=$(python3 -c "import json;print(len(json.load(open('$PROMPT_BASE/manifest.json'))))" 2>/dev/null)
  [ "${nm:-0}" -ge 500 ] && ok "manifest covers 500" "$nm entries" \
                         || bad "manifest covers 500" "only $nm entries -- copy agentic/swebench/manifest.json to \$SWEBV_PROMPT_BASE and run prep_manifest.py"
fi
miss=0
for i in $(seq "${START:-0}" $(( ${END:-500} - 1 ))); do
  [ -f "$PROMPT_BASE/$i/prompt.txt" ] || miss=$((miss+1))
done
[ "$miss" -eq 0 ] && ok "prompts for [START,END)" "all present" \
                  || bad "prompts for [START,END)" "$miss missing -- run prep_manifest.py"

echo "--- docker -----------------------------------------------------------"
if docker ps >/dev/null 2>&1; then
  ok "docker daemon" "reachable"
  free=$(df -BG --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -dc 0-9)
  [ -z "$free" ] && free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  # ~1.2 GB average per SWE-bench Verified image, up to 500 distinct images. A
  # re-run whose images are mostly cached needs far less: set SWEBV_DISK_GB to
  # the pull actually outstanding.
  need=${SWEBV_DISK_GB:-450}
  [ "${free:-0}" -ge "$need" ] && ok "docker disk" "${free} GB free (need ~${need})" \
                           || bad "docker disk" "${free} GB free, need ~${need} GB"
else
  bad "docker daemon" "docker ps failed"
fi

echo "--- gpus (targets from GPUS) -----------------------------------------"
if command -v nvidia-smi >/dev/null 2>&1; then
  ng=$(nvidia-smi -L | wc -l)
  ok "gpus visible" "$ng"
  if [ -z "$GPUS" ]; then
    # Second line of defense: GPUS is defaulted above via `:=`, so this should
    # be unreachable, but a busy check that silently checks nothing must never
    # report "ok" -- fail loudly instead of passing by accident.
    bad "target gpus idle" "\$GPUS is empty -- refusing to report idle without checking"
  else
    busy_targets=""
    for g in ${GPUS//,/ }; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -dc 0-9)
      [ "${used:-0}" -gt 1024 ] && busy_targets="$busy_targets $g(${used}MiB)"
    done
    if [ -z "$busy_targets" ]; then
      ok "target gpus idle" "GPUS=$GPUS"
    else
      bad "target gpus idle" "in use:$busy_targets -- 0.92 util will OOM"
    fi
  fi
else
  bad "nvidia-smi" "not found"
fi

echo "--- output trees -----------------------------------------------------"
for arm in bf16 k4v4 k4v2 k2v2; do
  eval "d=\$OUT_$arm"
  if mkdir -p "$d" 2>/dev/null && [ -w "$d" ]; then ok "outdir $arm" "$d"; else bad "outdir $arm" "not writable: $d"; fi
done

echo
if [ "$FAILN" -eq 0 ]; then
  echo "PREFLIGHT OK -- all checks passed."
else
  echo "PREFLIGHT: $FAILN check(s) FAILED."
fi
exit $([ "$FAILN" -eq 0 ] && echo 0 || echo 1)
