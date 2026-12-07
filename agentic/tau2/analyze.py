#!/usr/bin/env python3
"""tau2-bench analysis for one --domain: per-arm pass^1..pass^4 and average reward (tau2's formula),
per-task majority pass, paired exact McNemar tests of each arm against BF16, and executed-episode
accounting.

Two input modes:
  --success-matrix FILE   JSON of the shape {domain: {arm: {"tasks":
                          {task_id: {trial: {"executed", "success", "termination"}}}}}}.
  --sims-dir DIR          reads live `tau2 run` output directly (DIR is tau2-bench's
                          `data/simulations`).

Writes RESULTS.md and results.json to --out (default: the current directory) and prints RESULTS.md.
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tau2_arms as A  # noqa: E402

INFRA = {"infrastructure_error", "unexpected_error", "timeout"}
DISPLAY_NAME = {"bf16": "BF16", "k4v4": "SealKV K4V4", "k4v2": "SealKV K4V2", "k2v2": "SealKV K2V2"}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load_arm_live(domain, arm, sims_dir):
    """-> {task_id: {trial: {"executed":bool, "success":bool, "termination":str}}}"""
    out = {}
    for pat in A.sim_dir_patterns(domain, arm):
        for f in sorted(glob.glob(f"{sims_dir}/{pat}/results.json")):
            r = json.load(open(f))
            for s in r["simulations"]:
                ri = s.get("reward_info"); tr = s.get("termination_reason")
                executed = ri is not None and tr not in INFRA
                rew = float(ri["reward"]) if ri is not None else None
                out.setdefault(s["task_id"], {})[int(s.get("trial") or 0)] = dict(
                    executed=executed, success=bool(executed and abs(rew - 1.0) <= 1e-6), termination=tr)
    return out


def load_arm_matrix(entry):
    return {tid: {int(k): v for k, v in trials.items()} for tid, trials in entry["tasks"].items()}


def arm_metrics(data, k_max=4):
    tasks = sorted(data)
    n_sims = sum(len(v) for v in data.values())
    n_exec = sum(t["executed"] for v in data.values() for t in v.values())
    term = {}
    for v in data.values():
        for t in v.values():
            term[t["termination"]] = term.get(t["termination"], 0) + 1
    # tau2 formula: per task, pass^k = C(c,k)/C(n,k) over ALL trials of the task
    # (non-executed count as failures, as tau2 does)
    passk = {}
    for k in range(1, k_max + 1):
        vals = []
        for tid in tasks:
            trials = data[tid]; n = len(trials); c = sum(t["success"] for t in trials.values())
            if n >= k:
                vals.append(comb(c, k) / comb(n, k))
        passk[k] = 100 * sum(vals) / len(vals) if vals else None
    return dict(n_tasks=len(tasks), n_sims=n_sims, n_executed=n_exec,
                executed_pct=100 * n_exec / n_sims if n_sims else None,
                pass_k=passk, termination=term)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, choices=["airline", "retail"])
    ap.add_argument("--success-matrix", help="JSON file in the success-matrix shape (see the module docstring)")
    ap.add_argument("--sims-dir", help="tau2-bench's own data/simulations (live run instead of --success-matrix)")
    ap.add_argument("--out", default=".", help="directory to write RESULTS.md / results.json into")
    args = ap.parse_args()
    if bool(args.success_matrix) == bool(args.sims_dir):
        raise SystemExit("give exactly one of --success-matrix or --sims-dir")

    arms: dict = {}
    if args.success_matrix:
        v = json.load(open(args.success_matrix))[args.domain]
        for arm, entry in v.items():
            arms[arm] = (load_arm_matrix(entry), True)
    else:
        for arm in A.ARM_ORDER:
            d = load_arm_live(args.domain, arm, args.sims_dir)
            if d:
                arms[arm] = (d, True)

    metrics = {arm: arm_metrics(d) for arm, (d, _) in arms.items()}
    tasks = sorted(set().union(*[set(d) for d, _ in arms.values()])) if arms else []

    # paired analysis: a (task, trial) cell counts only if executed in EVERY arm present
    cells = [(t, k) for t in tasks for k in range(4)
             if all(t in arms[a][0] and k in arms[a][0][t] and arms[a][0][t][k]["executed"] for a in arms)]
    exec_frac = len(cells) / (len(tasks) * 4) if tasks else 0

    def majority(arm, t):
        ks = [k for (tt, k) in cells if tt == t]
        if not ks:
            return None
        s = sum(arms[arm][0][t][k]["success"] for k in ks)
        return s > len(ks) / 2                      # strict majority; ties are failures

    paired = {}
    if "bf16" in arms:
        for arm in arms:
            if arm == "bf16":
                continue
            b = c = both = neither = ts = 0
            for t in tasks:
                mb, mq = majority("bf16", t), majority(arm, t)
                if mb is None or mq is None:
                    continue
                ts += 1
                b += mb and not mq; c += mq and not mb; both += mb and mq; neither += (not mb) and (not mq)
            paired[arm] = dict(tasks=ts, bf16_only=b, arm_only=c, both=both, neither=neither,
                               p_task_majority=mcnemar_exact(b, c))

    out = dict(domain=args.domain, metrics=metrics, paired=paired,
               executed_cells=len(cells), executed_cell_frac=exec_frac, tasks=len(tasks))
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(f"{args.out}/results.json", "w"), indent=1)

    label = "airline" if args.domain == "airline" else "retail"
    L = [f"# tau2-bench {label} -- Qwen3-Coder-30B-A3B-Instruct agent, KV-cache arms", "",
         f"{len(tasks)} tasks, max 300 steps per episode.", "",
         "| arm | sims | executed | pass^1 | pass^2 | pass^3 | pass^4 |", "|---|---|---|---|---|---|---|"]
    order = [a for a in A.ARM_ORDER if a in metrics] + sorted(a for a in metrics if a not in A.ARM_ORDER)
    for arm in order:
        m = metrics[arm]; pk = m["pass_k"]
        L.append(f"| {DISPLAY_NAME.get(arm, arm)} | {m['n_sims']} | {m['n_executed']} ({m['executed_pct']:.1f} %) | " +
                 " | ".join(f"{pk[k]:.1f}" if pk.get(k) is not None else "-" for k in (1, 2, 3, 4)) +
                 " |")
    L += ["", f"Executed (task, trial) cells in every arm present: {len(cells)} of {len(tasks) * 4} "
          f"({100 * exec_frac:.1f} %). pass^k follows tau2 (C(c,k)/C(n,k) per task, averaged); "
          "non-executed episodes counted as failures.", "",
          "Paired tests against bf16 (per task: majority of trials -> pass; ties count as fail; "
          "only cells executed in every arm present):", "",
          "| arm | tasks | bf16-only | arm-only | both | neither | exact McNemar p |",
          "|---|---|---|---|---|---|---|"]
    for arm in order:
        if arm == "bf16" or arm not in paired:
            continue
        p = paired[arm]
        L.append(f"| {DISPLAY_NAME.get(arm, arm)} | {p['tasks']} | {p['bf16_only']} | {p['arm_only']} | "
                 f"{p['both']} | {p['neither']} | {p['p_task_majority']:.3f} |")
    text = "\n".join(L) + "\n"
    open(f"{args.out}/RESULTS.md", "w").write(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
