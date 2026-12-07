#!/usr/bin/env python3
"""Aggregate a ``dispatch.py`` (or ``worker.py``) output tree into per-task accuracies. Where the BF16
and SealKV runs cover the same sample ids (same seeds and needles for both arms), also report an exact
two-sided McNemar test. Fields of the paired result:

- ``bo`` / ``so``: samples only BF16 / only SealKV got right (the discordant pairs).
- ``p``: exact two-sided binomial test on the discordant counts (``k = min(bo, so)``, ``n = bo + so``,
  ``P = 0.5``), computed with the standard library only (no SciPy needed).
- ``ub`` / ``us``: samples that never reached the final channel for BF16 / SealKV (counted wrong).
- ``same_needle`` (NIAH only): paired ids that also share the same needle text, a check that the pairs
  really match.

Usage:
  python -m benchmarks.gptoss.summarize outputs/gptoss/gpt-oss-20b --out outputs/gptoss/summary.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from math import comb


def load(paths: list[str]) -> list[dict]:
    recs = []
    for p in paths:
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def binom_two_sided(k: int, n: int, prob: float = 0.5) -> float:
    """Exact two-sided binomial test p-value (the small-sample method: sum every outcome's
    probability that is no larger than the observed outcome's own probability). Used here as the
    exact McNemar test on ``n = bo + so`` discordant pairs with ``k = min(bo, so)``."""
    if n == 0:
        return 1.0
    pk = comb(n, k) * (prob ** k) * ((1 - prob) ** (n - k))
    total = 0.0
    for i in range(n + 1):
        pi = comb(n, i) * (prob ** i) * ((1 - prob) ** (n - i))
        if pi <= pk * (1 + 1e-9):
            total += pi
    return min(total, 1.0)


def cell_accuracy(recs: list[dict], score_key: str = "correct") -> tuple[float, int, int]:
    """(accuracy percent, n, n_unfinished). A record that never reached the final channel counts as
    wrong (``score_key`` is 0/False) but is still counted in ``n``; ``n_unfinished`` counts it
    separately."""
    if not recs:
        return 0.0, 0, 0
    scores = [float(r.get(score_key, 0)) for r in recs]
    unfinished = sum(1 for r in recs if not r.get("reached_final", True))
    return 100.0 * sum(scores) / len(scores), len(recs), unfinished


def paired_stats(bf16_recs: list[dict], sealkv_recs: list[dict], key: str,
                 score_key: str = "correct", needle_key: str | None = None) -> dict | None:
    """Exact McNemar comparison over the ids both runs share. Returns ``None`` if the two record sets
    share no ids (the runs are not paired)."""
    by_bf16 = {r[key]: r for r in bf16_recs}
    by_sk = {r[key]: r for r in sealkv_recs}
    common = sorted(set(by_bf16) & set(by_sk))
    if not common:
        return None
    bo = so = 0
    for i in common:
        cb = bool(by_bf16[i].get(score_key, 0))
        cs = bool(by_sk[i].get(score_key, 0))
        if cb and not cs:
            bo += 1
        elif cs and not cb:
            so += 1
    out = dict(bo=bo, so=so, p=binom_two_sided(min(bo, so), bo + so),
              ub=sum(1 for i in common if not by_bf16[i].get("reached_final", True)),
              us=sum(1 for i in common if not by_sk[i].get("reached_final", True)),
              n_common=len(common))
    if needle_key:
        out["same_needle"] = sum(1 for i in common
                                 if by_bf16[i].get(needle_key) == by_sk[i].get(needle_key))
    return out


def summarize_dir(root: str, model: str) -> dict:
    """Aggregate every ``<model>/<task>/<arm>.shard*of*.jsonl`` file under ``root`` into per-(arm,
    task) accuracies and, where both arms cover the same task, a paired comparison."""
    model_dir = os.path.join(root, model)
    tasks = sorted(d for d in os.listdir(model_dir)) if os.path.isdir(model_dir) else []
    by_arm_task: dict[tuple[str, str], list[dict]] = {}
    for task in tasks:
        for path in glob.glob(os.path.join(model_dir, task, "*.jsonl")):
            if path.endswith(".INVALID"):
                continue
            arm = os.path.basename(path).split(".shard")[0]
            by_arm_task.setdefault((arm, task), []).extend(load([path]))

    result: dict = {}
    for task in tasks:
        key = "index" if task.startswith("niah") else "doc_id"
        score_key = "score" if task.startswith("niah") else "correct"
        for arm in ("bf16", "sealkv"):
            recs = by_arm_task.get((arm, task))
            if not recs:
                continue
            acc, n, unf = cell_accuracy(recs, score_key)
            result.setdefault(arm, {})[task] = dict(accuracy=acc, n=n, unfinished=unf)
        if ("bf16", task) in by_arm_task and ("sealkv", task) in by_arm_task:
            needle_key = "outputs" if task.startswith("niah") else None
            paired = paired_stats(by_arm_task[("bf16", task)], by_arm_task[("sealkv", task)],
                                  key, score_key, needle_key)
            if paired is not None:
                result.setdefault("paired", {})[task] = paired
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", help="a dispatch.py --out directory (contains <model>/<task>/<arm>.shard*of*.jsonl)")
    ap.add_argument("--models", default=None, help="comma-separated model dir names (default: every subdirectory)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    models = a.models.split(",") if a.models else sorted(
        d for d in os.listdir(a.results_dir) if os.path.isdir(os.path.join(a.results_dir, d)) and d != "_state")
    out = {m: summarize_dir(a.results_dir, m) for m in models}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for m in models:
        for arm in ("bf16", "sealkv"):
            for task, cell in sorted(out.get(m, {}).get(arm, {}).items()):
                print(f"{m} {arm:8s} {task:10s} {cell['accuracy']:.2f}% (n={cell['n']}, "
                     f"{cell['unfinished']} unfinished)")
        for task, p in sorted(out.get(m, {}).get("paired", {}).items()):
            print(f"{m} paired  {task:10s} bo={p['bo']} so={p['so']} p={p['p']:.4f} n_common={p['n_common']}")
    print(f"[summarize] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
