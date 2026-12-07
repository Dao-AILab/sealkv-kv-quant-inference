#!/usr/bin/env python3
"""Write the SWE-bench Verified prompt store (`{PROMPT_BASE}/{idx}/prompt.txt`, one file per
manifest entry) from the upstream parquet, and check it against the shipped `manifest.json`
(500 entries: idx, instance_id, image).

manifest.json is the dataset pin: which instances, in which order, and which Docker image each one
uses. This script re-derives the prompts from the parquet and checks every existing manifest entry
(instance_id and image). If the upstream dataset has changed, it stops. It merges into manifest.json
rather than overwriting it, so a run over a narrower [START, END) keeps the other entries.

The image name ("__" -> "_1776_", lowercased) follows AgentStop's profile_and_analyze_swebench.py.

Usage:  python3 prep_manifest.py [--start 0] [--end 500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms import PROMPT_BASE  # noqa: E402

SRC = os.environ.get(
    "SWEBV_PARQUET",
    "hf://datasets/SWE-bench/SWE-bench_Verified/data/test-00000-of-00001.parquet")


def image_of(instance_id: str) -> str:
    id_dc = instance_id.replace("__", "_1776_")
    return f"docker.io/swebench/sweb.eval.x86_64.{id_dc}:latest".lower()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    args = ap.parse_args()
    START, END = args.start, args.end

    os.makedirs(PROMPT_BASE, exist_ok=True)
    df = pd.read_parquet(SRC)
    print(f"loaded {len(df)} Verified instances from {SRC}", flush=True)
    assert len(df) >= END, f"parquet has {len(df)} rows, need >= {END}"

    mpath = f"{PROMPT_BASE}/manifest.json"
    old = {}
    if os.path.exists(mpath):
        old = {m["idx"]: m for m in json.load(open(mpath))}
        print(f"existing manifest: {len(old)} entries", flush=True)

    # 1) verify the already-run prefix is unchanged upstream
    bad = []
    for idx, m in sorted(old.items()):
        inst = str(df["instance_id"].iloc[idx])
        if m["instance_id"] != inst or m["image"] != image_of(inst):
            bad.append((idx, m["instance_id"], inst))
    if bad:
        for idx, was, now in bad[:10]:
            print(f"  MISMATCH idx={idx}: manifest={was} parquet={now}")
        raise SystemExit(
            f"{len(bad)} existing manifest.json entries disagree with the parquet: "
            "the upstream dataset changed, so re-deriving prompts now would not "
            "reproduce the same experiment. Pin the parquet (SWEBV_PARQUET) and re-check.")
    print(f"verified {len(old)} existing entries against the parquet: identical",
          flush=True)

    # 2) write the new prompts
    written = skipped = 0
    for idx in range(START, END):
        inst = str(df["instance_id"].iloc[idx])
        tdir = f"{PROMPT_BASE}/{idx}"
        os.makedirs(tdir, exist_ok=True)
        p = f"{tdir}/prompt.txt"
        prob = str(df["problem_statement"].iloc[idx])
        if os.path.exists(p) and open(p).read() == prob:
            skipped += 1
        else:
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                f.write(prob)
            os.replace(tmp, p)
            written += 1
        old[idx] = {"idx": idx, "instance_id": inst, "image": image_of(inst)}

    manifest = [old[i] for i in sorted(old)]
    tmp = mpath + ".tmp"
    json.dump(manifest, open(tmp, "w"), indent=2)
    os.replace(tmp, mpath)
    print(f"prompts written={written} unchanged={skipped}; "
          f"manifest now {len(manifest)} entries -> {mpath}", flush=True)

    from collections import Counter
    repos = Counter(m["instance_id"].split("__")[0] for m in manifest)
    new_repos = Counter(m["instance_id"].split("__")[0]
                        for m in manifest if START <= m["idx"] < END)
    print(f"repo mix, all {len(manifest)}: {dict(repos)}")
    print(f"repo mix, new [{START},{END}): {dict(new_repos)}")
    print("PREP_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
