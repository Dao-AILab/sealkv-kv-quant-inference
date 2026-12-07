#!/usr/bin/env python3
"""Build the job list for the full accuracy campaign: every (model, task, arm, pass[, shard]) cell, as
one JSON-lines file that ``run_jobs.py`` consumes.

A "job" is one worker invocation. Passes are independent (each has its own sampling seed), so they can
run on different GPUs in parallel. MATH-500 passes are split into shards of ``--math-shard-size``
problems to bound how long one invocation runs; shard boundaries do not change doc ids.

Usage:
  python -m benchmarks.qwen3_tasks.make_jobs --out outputs/qwen3_tasks/jobs.jsonl
  python -m benchmarks.qwen3_tasks.make_jobs --models 4B --arms bf16,k4v4 --tasks aime25 \\
      --passes 1 --num-problems 2 --out outputs/qwen3_tasks/jobs_smoke.jsonl   # a tiny smoke job list
"""
from __future__ import annotations

import argparse
import json

from benchmarks.qwen3_tasks.workers._engine import ARM_SPECS

# Default campaign: every model, arm and task, with the per-task pass and item counts below.
MODELS = ["4B", "8B", "14B"]
ARMS = ["bf16", "k4v2", "k3v3", "k4v4", "k2v2"]
TASKS = ["aime25", "aime26", "gpqa", "math500", "humaneval", "niah"]
PASSES = {"aime25": 8, "aime26": 8, "gpqa": 4, "math500": 4, "humaneval": 4, "niah": 1}
NUM_ITEMS = {"aime25": 30, "aime26": 30, "gpqa": 198, "math500": 500, "humaneval": 164, "niah": 100}


def build_jobs(models, arms, tasks, passes_override=None, num_problems_override=None,
              math_shard_size=100, niah_seq_len=32768):
    jobs = []
    for model in models:
        for task in tasks:
            npass = passes_override if passes_override is not None else PASSES[task]
            nitems = num_problems_override if num_problems_override is not None else NUM_ITEMS[task]
            for arm in arms:
                if arm not in ARM_SPECS:
                    raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARM_SPECS)}")
                if task == "niah":
                    jobs.append({"model": model, "task": task, "arm": arm, "pass": 0,
                                "num_samples": nitems, "seq_len": niah_seq_len})
                    continue
                if task == "humaneval":
                    for p in range(npass):
                        jobs.append({"model": model, "task": task, "arm": arm, "pass": p,
                                    "num_tasks": nitems})
                    continue
                if task == "math500":
                    for p in range(npass):
                        for lo in range(0, nitems, math_shard_size):
                            hi = min(lo + math_shard_size, nitems)
                            jobs.append({"model": model, "task": task, "arm": arm, "pass": p,
                                        "shard_lo": lo, "shard_hi": hi})
                    continue
                # aime25, aime26, gpqa: one job per pass, covering all items
                for p in range(npass):
                    jobs.append({"model": model, "task": task, "arm": arm, "pass": p,
                                "num_items": nitems})
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated model sizes (4B,8B,14B)")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated arm names")
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated task names")
    ap.add_argument("--passes", type=int, default=None, help="override passes per (model,task,arm) (default: the per-task count in PASSES)")
    ap.add_argument("--num-problems", type=int, default=None, help="override items per pass (default: the full item count in NUM_ITEMS; a smoke run uses a small number here)")
    ap.add_argument("--math-shard-size", type=int, default=100)
    ap.add_argument("--niah-seq-len", type=int, default=32768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    jobs = build_jobs(args.models.split(","), args.arms.split(","), args.tasks.split(","),
                      args.passes, args.num_problems, args.math_shard_size, args.niah_seq_len)
    with open(args.out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"[make_jobs] wrote {len(jobs)} job(s) to {args.out}")


if __name__ == "__main__":
    main()
