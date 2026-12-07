#!/usr/bin/env bash
# Live status of the SWE-bench-Verified run: per-arm prediction counts and each
# worker's progress file. Read-only; safe to run at any time.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$HERE" <<'PY'
import glob, json, os, sys
sys.path.insert(0, sys.argv[1])
import arms as A

START = int(os.environ.get("START", 0)); END = int(os.environ.get("END", 500))
print(f"root {A.ROOT}   range [{START},{END})")
print(f"{'arm':9s} {'preds':>6s} {'empty':>6s}  workers")
for arm in A.ARM_ORDER:
    d = A.ARMS[arm]["outdir"]
    n = empty = 0
    for f in glob.glob(f"{d}/[0-9]*/prediction.json"):
        idx = int(os.path.basename(os.path.dirname(f)))
        if not (START <= idx < END):
            continue
        try:
            p = json.load(open(f))
        except Exception:
            continue
        n += 1
        if not p.get("model_patch", "").strip():
            empty += 1
    w = []
    for pf in sorted(glob.glob(f"{d}/progress_gpu*.json")):
        try:
            s = json.load(open(pf))
        except Exception:
            continue
        w.append(f"g{s['gpu']}:{s.get('done',0)}/{s.get('total',0)}"
                 f"{'' if s.get('state')=='running' else '('+str(s.get('state'))+')'}")
    print(f"{arm:9s} {n:6d} {empty:6d}  {' '.join(w) if w else '-'}")
print(f"\ntarget per arm: {END-START} instances")
PY
