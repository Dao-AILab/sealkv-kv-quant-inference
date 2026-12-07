#!/usr/bin/env python3
"""Build a LongBench job list: one worker invocation per ``(model, arm, task[, shard])``.

Usage:
  python -m benchmarks.longbench.make_jobs --out outputs/longbench/jobs.jsonl
  python -m benchmarks.longbench.make_jobs --models Qwen/Qwen3-0.6B --arms bf16,k4v4 --tasks qasper \\
      --limit 2 --out outputs/longbench/jobs_smoke.jsonl   # a 2-sample smoke over 2 arms
"""
from __future__ import annotations

import argparse
import json

from benchmarks.longbench.arms import ARM_ORDER, TASKS

DEFAULT_MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]


def build_jobs(models: list[str], arms: list[str], tasks: list[str], limit: int, n_shards: int) -> list[dict]:
    jobs = []
    for model in models:
        for arm in arms:
            for task in tasks:
                for shard in range(n_shards):
                    jobs.append({"model": model, "arm": arm, "task": task, "shard_id": shard,
                                "n_shards": n_shards, "limit": limit})
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma-separated HF model ids")
    ap.add_argument("--arms", default=",".join(ARM_ORDER), help="comma-separated arm names")
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated task names")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: cap each shard at N samples (0 = every sample)")
    ap.add_argument("--n-shards", type=int, default=1, help="split each (model,arm,task) into this many shards")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    jobs = build_jobs(args.models.split(","), args.arms.split(","), args.tasks.split(","),
                      args.limit, args.n_shards)
    with open(args.out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"[make_jobs] wrote {len(jobs)} job(s) to {args.out}")


if __name__ == "__main__":
    main()
