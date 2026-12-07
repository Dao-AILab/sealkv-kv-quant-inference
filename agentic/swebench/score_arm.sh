#!/usr/bin/env bash
# Score ONE arm over every prediction it has, with the official SWE-bench harness
# on the full Verified split.
#
# Prints the resolved count against BOTH denominators -- submitted (what the
# harness actually saw) and the intended total (SCORE_END - SCORE_START) --
# because a Docker Hub 429 during scoring turns an otherwise-fine instance into
# an ERROR (unresolved), so those two numbers can differ (see the top-level
# README's "Docker 429 trap").
#
# Usage:  ./score_arm.sh <bf16|k4v4|k4v2|k2v2> [run_id] [max_workers]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARM="${1:?usage: score_arm.sh <bf16|k4v4|k4v2|k2v2> [run_id] [max_workers]}"
RUN_ID="${2:-${ARM}_all500}"
MW="${3:-8}"
HARNESS_PY="${SWEBV_HARNESS_PY:?set SWEBV_HARNESS_PY to the venv that has the swebench package installed (setup_agent_env.sh)}"

OUT=$(python3 -c "import sys;sys.path.insert(0,'$HERE');import arms;print(arms.ARMS['$ARM']['outdir'])")
PREDS="$OUT/predictions_${RUN_ID}.jsonl"

python3 - "$HERE" "$ARM" "$PREDS" "${SCORE_START:-0}" "${SCORE_END:-500}" <<'PY'
import glob, json, os, sys
sys.path.insert(0, sys.argv[1])
import arms as A
out = A.ARMS[sys.argv[2]]["outdir"]
lo, hi = int(sys.argv[4]), int(sys.argv[5])
recs, skipped = {}, 0
for f in sorted(glob.glob(f"{out}/[0-9]*/prediction.json"),
                key=lambda q: int(os.path.basename(os.path.dirname(q)))):
    idx = int(os.path.basename(os.path.dirname(f)))
    if not (lo <= idx < hi):
        skipped += 1
        continue
    try:
        p = json.load(open(f))
    except Exception:
        continue
    recs[p["instance_id"]] = p
with open(sys.argv[3], "w") as fh:
    for p in recs.values():
        fh.write(json.dumps(p) + "\n")
print(f"built {len(recs)} predictions in [{lo},{hi}) -> {sys.argv[3]} "
      f"({skipped} outside the range skipped)", flush=True)
PY

echo "running harness: run_id=$RUN_ID max_workers=$MW"
cd "$OUT"
"$HARNESS_PY" -m swebench.harness.run_evaluation \
  --dataset_name SWE-bench/SWE-bench_Verified --split test \
  --predictions_path "$PREDS" --max_workers "$MW" --run_id "$RUN_ID" || \
  echo "harness returned non-zero (partial report may still exist)"

RPT=$(ls -t "$OUT"/*"$RUN_ID".json 2>/dev/null | head -1 || true)
if [ -n "${RPT:-}" ]; then
  python3 - "$RPT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
sub, res = r["submitted_instances"], r["resolved_instances"]
print(f"REPORT {sys.argv[1]}")
print(f"  submitted  = {sub}")
print(f"  completed  = {r['completed_instances']}")
print(f"  resolved   = {res}  = {100*res/sub:.2f}% of submitted, {100*res/500:.2f}% of 500")
print(f"  empty      = {r['empty_patch_instances']}")
print(f"  errors     = {r['error_instances']}")
PY
else
  echo "no report json found in $OUT"
fi
