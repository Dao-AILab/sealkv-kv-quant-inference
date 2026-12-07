#!/usr/bin/env python3
"""Compute each GPU's per-arm work list and write one shard file per GPU.

Work is defined per arm as every manifest index in [START, END) that has no prediction.json in
that arm's outdir, not as a fixed range. A relaunch after a crash is then a no-op for finished
instances. `--report` prints what each arm still owes before anything is launched.

Indices are dealt round robin across the GPUs, per arm. The dataset is sorted by repository, so
contiguous blocks would give one GPU all of one repository and skew per-GPU wall time.

Usage:
  plan_shards.py --report                       # what each arm owes, no files
  plan_shards.py --gpus 1,2,3,4,5,6,7 --out DIR # write DIR/shard_gpu<G>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms as A


def pending(arm: str, start: int, end: int, only=None) -> list[int]:
    """Manifest indices in [start, end) with no prediction.json for `arm`. `only` (a set of
    indices) restricts the candidates further, for example to a re-run list."""
    out = A.ARMS[arm]["outdir"]
    cand = range(start, end) if only is None else sorted(i for i in only if start <= i < end)
    return [i for i in cand if not os.path.exists(f"{out}/{i}/prediction.json")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--arms", default=",".join(A.ARM_ORDER))
    ap.add_argument("--out", default=None, help="directory for shard_gpu<G>.json")
    ap.add_argument("--report", action="store_true", help="print the plan only")
    ap.add_argument("--only", default=None,
                    help="JSON file: either a list of manifest indices, or an object "
                         "{arm: [indices]}; restricts each arm's work to that set")
    a = ap.parse_args()
    only_all, only_by_arm = None, {}
    if a.only:
        o = json.load(open(a.only))
        if isinstance(o, list):
            only_all = set(int(i) for i in o)
        else:
            only_by_arm = {k: set(int(i) for i in v) for k, v in o.items()}

    gpus = [int(x) for x in a.gpus.split(",") if x != ""]
    arm_list = [x for x in a.arms.split(",") if x]
    mpath = f"{A.PROMPT_BASE}/manifest.json"
    if not os.path.exists(mpath):
        print(f"no manifest at {mpath}; run prep_manifest.py first")
        return 2
    n_manifest = len(json.load(open(mpath)))
    if n_manifest < a.end:
        print(f"manifest has {n_manifest} entries, need {a.end}; run prep_manifest.py")
        return 2

    plan: dict[int, dict[str, list[int]]] = {g: {} for g in gpus}
    print(f"range [{a.start}, {a.end}), {len(gpus)} gpus, arms {arm_list}")
    print(f"{'arm':9s} {'have':>5s} {'owes':>5s}  per-gpu")
    for arm in arm_list:
        only = only_by_arm.get(arm, only_all)
        todo = pending(arm, a.start, a.end, only)
        universe = (a.end - a.start) if only is None else len([i for i in only if a.start <= i < a.end])
        have = universe - len(todo)
        for k, idx in enumerate(todo):
            plan[gpus[k % len(gpus)]].setdefault(arm, []).append(idx)
        counts = ",".join(str(len(plan[g].get(arm, []))) for g in gpus)
        print(f"{arm:9s} {have:5d} {len(todo):5d}  [{counts}]")

    if a.report:
        return 0
    if not a.out:
        print("--out DIR is required unless --report")
        return 2
    os.makedirs(a.out, exist_ok=True)
    for g in gpus:
        p = f"{a.out}/shard_gpu{g}.json"
        tmp = p + ".tmp"
        json.dump({"gpu": g, "arms": arm_list, "work": plan[g]}, open(tmp, "w"), indent=1)
        os.replace(tmp, p)
        tot = sum(len(v) for v in plan[g].values())
        print(f"wrote {p}  ({tot} instance-runs across {len(plan[g])} arms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
