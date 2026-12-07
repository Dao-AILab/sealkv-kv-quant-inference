#!/usr/bin/env python3
"""Print the status of a ``run_jobs.py`` campaign from its ``--out``'s ``_state/`` directory.

Usage:
  python -m benchmarks.longbench.status --out outputs/longbench/out --jobs outputs/longbench/jobs.jsonl
  python -m benchmarks.longbench.status --out outputs/longbench/out --jobs ... --all-settled  # exit 0 iff every job is done or failed twice
"""
from __future__ import annotations

import argparse
import json
import os
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a run_jobs.py --out directory")
    ap.add_argument("--jobs", required=True, help="the make_jobs.py file that --out was drained from")
    ap.add_argument("--all-settled", action="store_true", help="exit 0 iff every job is done or has failed twice; print nothing")
    ap.add_argument("--json", action="store_true", help="one-line JSON summary instead of the human-readable form")
    args = ap.parse_args()

    with open(args.jobs) as f:
        jobs = [json.loads(line) for line in f if line.strip()]
    state = os.path.join(args.out, "_state")
    claimed_dir, done_dir = os.path.join(state, "claimed"), os.path.join(state, "done")
    claimed = set(os.listdir(claimed_dir)) if os.path.isdir(claimed_dir) else set()
    done = set(os.listdir(done_dir)) if os.path.isdir(done_dir) else set()
    n = len(jobs)
    n_done = sum(1 for i in range(n) if str(i) in done)
    n_failed = sum(1 for i in range(n) if os.path.exists(os.path.join(claimed_dir, f"{i}.fail"))
                  and int(open(os.path.join(claimed_dir, f"{i}.fail")).read()) >= 2 and str(i) not in done)
    n_running = sum(1 for i in range(n) if str(i) in {c for c in claimed if c.isdigit()} and str(i) not in done)
    n_pending = n - n_done - n_failed - n_running

    if args.all_settled:
        raise SystemExit(0 if n_done + n_failed == n else 1)
    summary = dict(t=time.strftime("%H:%M:%S"), jobs=n, done=n_done, running=n_running,
                  pending=n_pending, failed=n_failed)
    if args.json:
        print(json.dumps(summary))
        return
    print(f"{summary['t']} jobs {n}: done {n_done}, running {n_running}, pending {n_pending}, failed {n_failed}")
    for i in range(n):
        if os.path.exists(os.path.join(claimed_dir, f"{i}.fail")):
            j = jobs[i]
            print(f"  attempts {i} ({j['model']} {j['arm']} {j['task']}): "
                 f"{open(os.path.join(claimed_dir, f'{i}.fail')).read().strip()}")


if __name__ == "__main__":
    main()
