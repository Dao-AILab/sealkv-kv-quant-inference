#!/usr/bin/env python3
"""Create (idempotently) the shared tau2-bench work queue on EFS, for one domain.

Per arm: a gate unit (a smoke check on the first --gate-tasks tasks, one trial), then one unit per
task (`t000`, `t001`, ...) that runs --trials trials. Existing .done/.claim files are never touched.
--reset-claims removes claims of units that have no .done (use only when no worker is alive).

51 units for airline (1 gate + 50 tasks), 115 for retail (1 gate + 114 tasks).

Usage:  make_queue.py --domain airline [--reset-claims]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tau2_arms as A  # noqa: E402

RES = os.environ.get("TAU2_RES", os.path.expanduser("~/.cache/sealkv/tau2_results"))
REPO = os.environ.get("TAU2_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "upstream", "tau2-bench"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["airline", "retail"])
    ap.add_argument("--reset-claims", action="store_true")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--gate-tasks", type=int, default=10)
    a = ap.parse_args()

    domain = a.domain
    expect = A.DOMAIN_N_TASKS[domain]
    tasks_path = os.path.join(REPO, "data", "tau2", "domains", domain, "tasks.json")
    tasks = json.load(open(tasks_path))
    ids = [t["id"] for t in tasks]
    assert len(ids) == expect, (domain, len(ids), expect)

    q = f"{RES}/queue/{domain}"
    n_new = 0
    for arm in A.ARM_ORDER:
        d = f"{q}/{arm}"
        os.makedirs(d, exist_ok=True)
        specs = {A.unit_name(domain, arm, "gate"):
                 dict(kind="gate", num_tasks=a.gate_tasks, num_trials=1)}
        for i, tid in enumerate(ids):
            specs[A.unit_name(domain, arm, "task", i)] = dict(
                kind="full", task_ids=[tid], num_trials=a.trials)
        for name, spec in specs.items():
            p = f"{d}/{name}.json"
            if not os.path.exists(p):
                json.dump(dict(spec, domain=domain, arm=arm, unit=name), open(p, "w"))
                n_new += 1
        if a.reset_claims:
            for c in glob.glob(f"{d}/*.claim"):
                if not os.path.exists(c[:-6] + ".done"):
                    os.remove(c)
                    print("removed claim", c)
    os.makedirs(f"{RES}/gates/{domain}", exist_ok=True)
    print(f"queue at {q}: {n_new} new unit files; arms {A.ARM_ORDER}; "
          f"{len(ids)} tasks x {a.trials} trials + {a.gate_tasks}-task gate per arm "
          f"= {len(ids) + 1} units/arm, {(len(ids) + 1) * len(A.ARM_ORDER)} total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
