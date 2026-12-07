#!/usr/bin/env bash
# Run one tier of the SealKV test suites and write JUnit XML plus a text summary to test_reports/.
#
# Usage:
#   scripts/run_tests.sh TIER [--gpu G] [--reports DIR] [--dry-run] [-- EXTRA_PYTEST_ARGS...]
#
# Tiers (each passes an explicit list of test files to pytest; files that do not exist yet are skipped):
#   cpu         CPU-only tests (codec reference, bit accounting, frame, graders, benchmark harness logic);
#               forces CUDA_VISIBLE_DEVICES="" and needs no NVIDIA library
#   gpu         GPU tests without vLLM: codec, trellis, decode kernels, wide merge, bench layout, encoders
#   plugin      vLLM plugin tests, once per width (SEALKV_KBITS/SEALKV_VBITS = 4/4, 4/2, 2/2), each width in its own
#               process; then the server-wrapper dry run with CUDA_VISIBLE_DEVICES=""
#   hf          sealkv_hf simulated-quantizer tests (a separate process from the plugin tier)
#   live-small  live checks with Qwen/Qwen3-0.6B at every width, then scripts/run_sanitizer.sh --tiny
#   required    cpu, gpu, plugin, hf and live-small in that order (alias: all)
#   live-8b     live checks with Qwen/Qwen3-8B (heavy tests); prints the tests and their commands first
#   heavy       every test marked heavy (long or large-model runs); prints the tests and their commands first
#
# Options:
#   --gpu G        GPU index to use (sets CUDA_VISIBLE_DEVICES=G; default: leave CUDA_VISIBLE_DEVICES as it is)
#   --reports DIR  where JUnit XML and summaries go (default: <repo>/test_reports)
#   --dry-run      print the pytest commands and their environment without running them
#   -h, --help     print this help
# Arguments after "--" are passed to every pytest call.
#
# Exit status: 0 when every pytest call passed (or had nothing to run), 1 otherwise.
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIER=""
GPU=""
REPORTS="$ROOT/test_reports"
DRY=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:?--gpu needs an index}"; shift 2;;
    --gpu=*) GPU="${1#*=}"; shift;;
    --reports) REPORTS="${2:?--reports needs a directory}"; shift 2;;
    --reports=*) REPORTS="${1#*=}"; shift;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage; exit 0;;
    --) shift; EXTRA=("$@"); break;;
    -*) echo "run_tests.sh: unknown option '$1' (see --help)" >&2; exit 2;;
    *) [ -z "$TIER" ] || { echo "run_tests.sh: only one tier may be given" >&2; exit 2; }; TIER="$1"; shift;;
  esac
done
[ -n "$TIER" ] || { usage; exit 2; }
[ "$TIER" = all ] && TIER=required
case "$TIER" in cpu|gpu|plugin|hf|live-small|required|live-8b|heavy) ;;
  *) echo "run_tests.sh: unknown tier '$TIER' (see --help)" >&2; exit 2;; esac

cd "$ROOT" || exit 2
PYTHON="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$REPORTS"
SUMMARY="$REPORTS/summary_${TIER}.txt"
[ "$DRY" = 1 ] || : > "$SUMMARY"
FAILED=0

# ---- file lists -------------------------------------------------------------------------------------------------
# Globs expand to explicit file names; a pattern that matches nothing contributes nothing.
shopt -s nullglob
files_cpu()    { local f; for f in tests/test_*.py tests/harness/test_*.py tests/hf/test_*.py; do
                   case "$f" in tests/test_plugin_*|tests/test_fast_seal.py|tests/test_serve_dryrun.py|\
                     tests/harness/test_longbench.py) ;;
                     *) echo "$f";; esac; done; }
files_gpu()    { local f; for f in tests/test_*.py; do
                   case "$f" in tests/test_plugin_*|tests/test_fast_seal.py|tests/test_serve_dryrun.py) ;;
                     *) echo "$f";; esac; done; }
files_plugin() { local f; for f in tests/test_plugin_*.py; do echo "$f"; done
                 [ -f tests/test_fast_seal.py ] && echo tests/test_fast_seal.py; }
files_hf()    { local f; for f in tests/hf/test_*.py; do echo "$f"; done; }
files_live()   { local f; for f in tests/live/test_*.py; do echo "$f"; done; }
files_all()    { local f; for f in tests/test_*.py tests/harness/test_*.py tests/hf/test_*.py tests/live/test_*.py; do
                   echo "$f"; done; }

# run_pytest NAME TIER_ENV MARKEXPR FILES... [-- ENV=VAL ...]
run_pytest() {
  local name="$1" tierenv="$2" mexpr="$3"; shift 3
  local files=() envs=()
  while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; envs=("$@"); break; fi
    files+=("$1"); shift
  done
  if [ ${#files[@]} -eq 0 ]; then
    echo "[run_tests] $name: no test files yet, nothing to run" | tee -a "$SUMMARY"
    return 0
  fi
  local cmd=("$PYTHON" -m pytest -q -m "$mexpr" --junitxml "$REPORTS/junit_${name}.xml" "${files[@]}" "${EXTRA[@]}")
  if [ "$DRY" = 1 ]; then
    echo "SEALKV_TEST_TIER=$tierenv CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>} ${envs[*]} ${cmd[*]}"
    return 0
  fi
  echo "[run_tests] $name: ${#files[@]} file(s), -m '$mexpr'"
  local out="$REPORTS/pytest_${name}.txt" rc
  env SEALKV_TEST_TIER="$tierenv" "${envs[@]}" "${cmd[@]}" 2>&1 | tee "$out"
  rc=${PIPESTATUS[0]}
  local last; last="$(grep -E '(passed|failed|error|skipped|deselected|no tests ran)' "$out" | tail -1)"
  if [ "$rc" = 0 ] || [ "$rc" = 5 ]; then
    echo "[run_tests] $name: OK (${last:-no tests ran})" | tee -a "$SUMMARY"
  else
    echo "[run_tests] $name: FAILED rc=$rc (${last:-see $out})" | tee -a "$SUMMARY"
    FAILED=1
  fi
}

tier_cpu() {
  local keep="${CUDA_VISIBLE_DEVICES-__unset__}"
  export CUDA_VISIBLE_DEVICES=""
  # shellcheck disable=SC2046
  run_pytest cpu cpu "cpu and not heavy" $(files_cpu)
  if [ "$keep" = "__unset__" ]; then unset CUDA_VISIBLE_DEVICES; else export CUDA_VISIBLE_DEVICES="$keep"; fi
}
tier_gpu() {
  # shellcheck disable=SC2046
  run_pytest gpu gpu "gpu and not vllm and not live and not heavy" $(files_gpu)
}
tier_plugin() {
  local w
  for w in 4/4 4/2 2/2; do
    # shellcheck disable=SC2046
    run_pytest "plugin_k${w%/*}v${w#*/}" plugin "not live and not heavy" $(files_plugin) \
      -- SEALKV_KBITS="${w%/*}" SEALKV_VBITS="${w#*/}"
  done
  if [ -f tests/test_serve_dryrun.py ]; then
    run_pytest serve_dryrun serve-dryrun "vllm and not heavy" tests/test_serve_dryrun.py -- CUDA_VISIBLE_DEVICES=
  else
    run_pytest serve_dryrun serve-dryrun "vllm and not heavy"
  fi
}
tier_hf() {
  # shellcheck disable=SC2046
  run_pytest hf hf "not live and not heavy" $(files_hf)
}
tier_live_small() {
  local w
  for w in 4/4 4/2 2/2; do
    # shellcheck disable=SC2046
    run_pytest "live_small_k${w%/*}v${w#*/}" live-small "live and not heavy" $(files_live) \
      -- SEALKV_KBITS="${w%/*}" SEALKV_VBITS="${w#*/}" SEALKV_LIVE_MODEL=Qwen/Qwen3-0.6B
  done
  if [ "$DRY" = 1 ]; then echo "bash scripts/run_sanitizer.sh --tiny"; return 0; fi
  if [ ! -f tests/tools/sanitizer_exercise.py ]; then
    echo "[run_tests] sanitizer_tiny: driver tests/tools/sanitizer_exercise.py not present yet, nothing to run" \
      | tee -a "$SUMMARY"
    return 0
  fi
  if bash scripts/run_sanitizer.sh --tiny --reports "$REPORTS"; then
    echo "[run_tests] sanitizer_tiny: OK" | tee -a "$SUMMARY"
  else
    echo "[run_tests] sanitizer_tiny: FAILED" | tee -a "$SUMMARY"; FAILED=1
  fi
}
list_heavy() {
  # print the heavy tests (and the commands and measured runtimes their markers declare) before running them
  local files=("$@")
  [ ${#files[@]} -gt 0 ] || return 0
  echo "[run_tests] heavy tests that will run:"
  SEALKV_TEST_TIER="$TIER" SEALKV_LIST_HEAVY=1 "$PYTHON" -m pytest -q --collect-only --heavy -m heavy \
    "${files[@]}" 2>/dev/null | grep -E '^HEAVY ' || echo "  (none collected)"
}
tier_live_8b() {
  local w
  # shellcheck disable=SC2046
  [ "$DRY" = 1 ] || list_heavy $(files_live)
  for w in 4/4; do
    # shellcheck disable=SC2046
    run_pytest "live_8b_k${w%/*}v${w#*/}" live-8b "live and heavy" $(files_live) \
      -- SEALKV_KBITS="${w%/*}" SEALKV_VBITS="${w#*/}" SEALKV_LIVE_MODEL=Qwen/Qwen3-8B
  done
}
tier_heavy() {
  # shellcheck disable=SC2046
  [ "$DRY" = 1 ] || list_heavy $(files_all)
  EXTRA+=(--heavy)
  # shellcheck disable=SC2046
  run_pytest heavy heavy "heavy" $(files_all)
}

case "$TIER" in
  cpu) tier_cpu;;
  gpu) tier_gpu;;
  plugin) tier_plugin;;
  hf) tier_hf;;
  live-small) tier_live_small;;
  live-8b) EXTRA+=(--heavy); tier_live_8b;;
  heavy) tier_heavy;;
  required) tier_cpu; tier_gpu; tier_plugin; tier_hf; tier_live_small;;
esac

if [ "$DRY" = 1 ]; then exit 0; fi
echo "[run_tests] summary written to $SUMMARY"
cat "$SUMMARY"
exit "$FAILED"
