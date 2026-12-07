#!/usr/bin/env python3
"""Score a ``run_jobs.py`` output directory with the official LongBench metrics (``vendor/metrics.py``,
unmodified): ``qa_f1_score`` for each of the six QA tasks. TriviaQA predictions are cut to their first
line, as the official scorer does. Each task score is 100 x the mean over samples of the best score
against the reference answers.

Writes one cell per ``<model>|<arm>|<task>`` with ``n`` (samples found), ``need`` (samples in the prompt
file), ``complete``, ``score`` (None if no sample is scored yet) and ``capped`` (samples that hit the
generation limit). Per-sample scores are not written.

Usage:
  python -m benchmarks.longbench.score --results outputs/longbench/out --out cells.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from benchmarks.longbench.arms import ARM_ORDER, FIRST_LINE_TASKS, MODELS, TASKS

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROMPTS_DIR = os.path.join(HERE, "prompts")


def _metric(task: str):
    """The official metric for ``task``. Imported on first use, so ``--help`` works without the metric
    packages in ``requirements.txt``."""
    from benchmarks.longbench.vendor.metrics import qa_f1_score
    return {t: qa_f1_score for t in TASKS}[task]


def _n_expected(task: str, prompts_dir: str) -> int:
    return sum(1 for line in open(os.path.join(prompts_dir, f"{task}.jsonl")) if line.strip())


def sample_score(task: str, rec: dict) -> float:
    pred = rec["pred"]
    if task in FIRST_LINE_TASKS:
        pred = pred.lstrip("\n").split("\n")[0]
    metric = _metric(task)
    s = 0.0
    for gt in rec["answers"]:
        s = max(s, metric(pred, gt, all_classes=rec["all_classes"]))
    return s


def cell(results_dir: str, model: str, arm: str, task: str, prompts_dir: str = DEFAULT_PROMPTS_DIR) -> dict:
    short = model.split("/")[-1]
    recs: dict[int, dict] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, short, arm, f"{task}.s*of*.jsonl"))):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                recs[r["index"]] = r
    need = _n_expected(task, prompts_dir)
    per = {i: sample_score(task, r) for i, r in recs.items()}
    score = round(100 * sum(per.values()) / len(per), 2) if per else None
    capped = sum(1 for r in recs.values() if r.get("finish") == "length")
    return dict(n=len(recs), need=need, complete=len(recs) >= need, score=score, capped=capped)


def score_all(results_dir: str, models: list[str], arms: list[str], tasks: list[str],
             prompts_dir: str = DEFAULT_PROMPTS_DIR) -> dict:
    cells = {}
    for model in models:
        short = model.split("/")[-1]
        for arm in arms:
            for task in tasks:
                cells[f"{short}|{arm}|{task}"] = cell(results_dir, model, arm, task, prompts_dir)
    return cells


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="a run_jobs.py --out directory")
    ap.add_argument("--models", default=",".join(MODELS), help="short model labels (4B, 8B, 14B), or a full HF model id (e.g. for a smoke run with Qwen/Qwen3-0.6B)")
    ap.add_argument("--arms", default=",".join(ARM_ORDER))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--prompts-dir", default=DEFAULT_PROMPTS_DIR, help="a build_prompts.py --out directory (default: benchmarks/longbench/prompts)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = args.models.split(",")
    arms = args.arms.split(",")
    tasks = args.tasks.split(",")
    cells = score_all(args.results, models, arms, tasks, args.prompts_dir)
    with open(args.out, "w") as f:
        json.dump(cells, f, indent=1, sort_keys=True)
    n_complete = sum(1 for c in cells.values() if c["complete"])
    print(f"[score] wrote {len(cells)} cell(s) to {args.out} ({n_complete} complete)")
    for key, c in sorted(cells.items()):
        if c["score"] is not None:
            print(f"  {key}: {c['score']:.2f} ({c['n']}/{c['need']}{'' if c['complete'] else ' incomplete'})")


if __name__ == "__main__":
    main()
