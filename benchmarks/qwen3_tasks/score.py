#!/usr/bin/env python3
"""Score a ``run_jobs.py`` output directory into per-cell accuracy summaries.

For every (model, arm, task) triple present, reads every per-pass record file, grades MATH-500 (needs
``latex2sympy2``, order-independent via ``benchmarks/graders/math_eq.py``) and HumanEval (sandboxed
execution) offline; AIME, GPQA and NIAH already carry a ``correct`` field (or, for NIAH, a per-sample
``score``) written by their worker. Deduplicates by ``(pass, doc_id)`` -- the first record for a given
doc id in a given pass wins, so a resumed-and-rerun job's duplicate lines never double-count. Writes
``{"<model>|<arm>|<task>": {"accs": [...per-pass %], "n": [...items per pass], "mean": x, "sd": y}}``.
``sd`` is the sample standard deviation over passes (ddof = 1).

Usage:
  python -m benchmarks.qwen3_tasks.score --results outputs/qwen3_tasks/results --out cells.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

from benchmarks.graders.humaneval_exec import grade_humaneval
from benchmarks.graders.math_eq import math_equal

TASKS = ["aime25", "aime26", "gpqa", "math500", "humaneval", "niah"]


def _pass_files(results_dir: str, task: str, model: str, arm: str) -> dict[int, list[str]]:
    """pass_index -> [files]; niah is a single (pass 0) file, math500/humaneval may be sharded."""
    d = os.path.join(results_dir, task, model, arm)
    if task == "niah":
        f = os.path.join(d, "samples.jsonl")
        return {0: [f]} if os.path.exists(f) else {}
    groups: dict[int, list[str]] = {}
    for path in sorted(glob.glob(os.path.join(d, "pass*.jsonl"))):
        base = os.path.basename(path)
        p = int(base.split("_")[0][len("pass"):])
        groups.setdefault(p, []).append(path)
    return groups


def _dedup_records(files: list[str]) -> list[dict]:
    """First record wins per doc id (a resumed run may have appended the same doc id twice)."""
    seen: dict = {}
    for path in files:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = rec.get("doc_id")
                if key not in seen:
                    seen[key] = rec
    return list(seen.values())


def _grade(task: str, records: list[dict]) -> float | None:
    """Percent accuracy (0-100) over ``records``, or None if none of the records can be graded yet
    (e.g. a math500 shard whose grader dependency, latex2sympy2, is not installed)."""
    if not records:
        return None
    if task == "math500":
        ok = sum(1 for r in records if math_equal(r.get("extracted"), r.get("target")))
    elif task == "humaneval":
        ok = sum(1 for r in records if grade_humaneval(r.get("completion_code", ""), r.get("test", ""),
                                                        r.get("entry_point", "")))
    elif task == "niah":
        return 100.0 * sum(float(r.get("score", 0.0)) for r in records) / len(records)
    else:
        ok = sum(1 for r in records if r.get("correct") in (1, True))
    return 100.0 * ok / len(records)


def score_cell(results_dir: str, task: str, model: str, arm: str) -> dict | None:
    groups = _pass_files(results_dir, task, model, arm)
    if not groups:
        return None
    accs, ns = [], []
    for p in sorted(groups):
        records = _dedup_records(groups[p])
        acc = _grade(task, records)
        if acc is None:
            continue
        accs.append(acc)
        ns.append(len(records))
    if not accs:
        return None
    mean = statistics.mean(accs)
    sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
    return {"accs": accs, "n": ns, "mean": mean, "sd": sd}


def score_all(results_dir: str, models: list[str], arms: list[str], tasks: list[str]) -> dict:
    cells = {}
    for model in models:
        for arm in arms:
            for task in tasks:
                cell = score_cell(results_dir, task, model, arm)
                if cell is not None:
                    cells[f"{model}|{arm}|{task}"] = cell
    return cells


def six_task_mean(cells: dict, model: str, arm: str) -> float | None:
    keys = [f"{model}|{arm}|{t}" for t in TASKS]
    if not all(k in cells for k in keys):
        return None
    return statistics.mean(cells[k]["mean"] for k in keys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="a run_jobs.py --out directory")
    ap.add_argument("--models", default="4B,8B,14B")
    ap.add_argument("--arms", default="bf16,k4v2,k3v3,k4v4,k2v2")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = args.models.split(",")
    arms = args.arms.split(",")
    tasks = args.tasks.split(",")
    cells = score_all(args.results, models, arms, tasks)
    with open(args.out, "w") as f:
        json.dump(cells, f, indent=1, sort_keys=True)
    print(f"[score] wrote {len(cells)} cell(s) to {args.out}")
    for model in models:
        for arm in arms:
            m6 = six_task_mean(cells, model, arm)
            if m6 is not None:
                print(f"  {model:>4} {arm:<6} six-task mean {m6:.2f}")


if __name__ == "__main__":
    main()
