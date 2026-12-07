#!/usr/bin/env python3
"""Queue / gate / worker status of a tau2-bench study, for one --domain (read-only)."""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tau2_arms as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["airline", "retail"])
args = ap.parse_args()

RES = os.environ.get("TAU2_RES", os.path.expanduser("~/.cache/sealkv/tau2_results"))
Q, G = f"{RES}/queue/{args.domain}", f"{RES}/gates/{args.domain}"
now = time.time()
print(time.strftime("%FT%TZ", time.gmtime()), "domain", args.domain)
for arm in A.ARM_ORDER:
    us = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{Q}/{arm}/*.json"))
    st = {"done": 0, "claimed": 0, "stale": 0, "failed": 0, "pending": 0}
    sims = execd = succ = pf = 0
    claimed_by = []
    for u in us:
        if os.path.exists(f"{Q}/{arm}/{u}.done"):
            st["done"] += 1
            d = json.load(open(f"{Q}/{arm}/{u}.done"))
            if not u.endswith("__gate"):
                sims += d["n_sims"]; execd += d["n_executed"]; succ += d["n_success"]; pf += d["n_parse_fail"]
        elif os.path.exists(f"{Q}/{arm}/{u}.failed"):
            st["failed"] += 1
        elif os.path.exists(f"{Q}/{arm}/{u}.claim"):
            age = now - os.stat(f"{Q}/{arm}/{u}.claim").st_mtime
            st["stale" if age > 7200 else "claimed"] += 1
            try:
                c = json.load(open(f"{Q}/{arm}/{u}.claim"))
                claimed_by.append(f"{u}@{c['box'].split('.')[0]}/gpu{c['gpu']}")
            except Exception:
                claimed_by.append(u)
        else:
            st["pending"] += 1
    gate = A.unit_name(args.domain, arm, "gate")
    gs = "ok" if os.path.exists(f"{G}/{gate}.ok") else ("FAIL" if os.path.exists(f"{G}/{gate}.fail") else "pending")
    rate = f"{100*succ/execd:.1f}%" if execd else "-"
    print(f"{arm:8s} units {st}  gate={gs}  full-run sims {sims} executed {execd} success {succ} ({rate}) parse_fail {pf}")
    if claimed_by:
        print(f"         running: {', '.join(claimed_by)}")
for g in sorted(glob.glob(f"{G}/*")):
    try:
        d = json.load(open(g))
        print(f"gate {os.path.basename(g)}: pass_rate={d.get('pass_rate')} "
              f"parse_fail={d.get('n_parse_fail')} term={d.get('termination')} band={d.get('band_40_65')}")
    except Exception:
        print("gate", os.path.basename(g))
al = sorted(glob.glob(f"{RES}/alerts/*.txt"))
if al:
    print(f"ALERTS ({len(al)}):")
    for a in al[-8:]:
        print("  ", os.path.basename(a), open(a).read().strip()[:200])
for w in sorted(glob.glob(f"{RES}/logs/worker_*_gpu*.log")):
    lines = open(w, errors="replace").read().strip().splitlines()
    if lines:
        print(f"{os.path.basename(w)}: {lines[-1][:170]}")
