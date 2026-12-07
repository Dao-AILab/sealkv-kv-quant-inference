#!/usr/bin/env python3
"""Pull the run's SWE-bench images in the background, respecting Docker Hub's rate limit.

Docker Hub allows about 100 anonymous pulls per 6 h per IP. All four arms share the same images, so
one image pulled once serves four instance runs. Pulling here means the workers hit a warm local
cache instead of failing a `docker run`.

Walk the missing images one at a time. On a 429 (or any failure), sleep and come back. Images that are
already present are skipped, so this is resumable and safe to run alongside the workers.

`docker login` lifts the anonymous limit. This script makes the anonymous case workable.

Usage:
  prepull_images.py [--start 0] [--end 500] [--sleep-429 1200] [--once]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms as A


def have(image: str) -> bool:
    r = subprocess.run(["docker", "image", "inspect", image],
                       capture_output=True, text=True)
    return r.returncode == 0


def pull(image: str) -> tuple[bool, str]:
    r = subprocess.run(["docker", "pull", "-q", image],
                       capture_output=True, text=True, timeout=3600)
    if r.returncode == 0:
        return True, ""
    err = (r.stderr or r.stdout).strip().splitlines()
    return False, (err[-1] if err else f"rc={r.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--sleep-429", type=int, default=1200,
                    help="seconds to wait after a rate-limited pull")
    ap.add_argument("--once", action="store_true",
                    help="one pass; do not loop until everything is present")
    a = ap.parse_args()

    manifest = json.load(open(f"{A.PROMPT_BASE}/manifest.json"))
    want = [m["image"] for m in manifest if a.start <= m["idx"] < a.end]
    want = list(dict.fromkeys(want))
    print(f"{len(want)} distinct images for [{a.start}, {a.end})", flush=True)

    round_n = 0
    while True:
        round_n += 1
        missing = [i for i in want if not have(i)]
        print(f"--- round {round_n}: {len(want)-len(missing)}/{len(want)} present, "
              f"{len(missing)} missing", flush=True)
        if not missing:
            print("ALL_IMAGES_PRESENT", flush=True)
            return 0
        limited = 0
        for image in missing:
            ok, err = pull(image)
            if ok:
                print(f"pulled {image.split('.')[-1][:40]}", flush=True)
                continue
            rate = "429" in err or "toomanyrequests" in err.lower()
            print(f"FAILED {'(rate limit) ' if rate else ''}{image}: {err[:140]}",
                  flush=True)
            if rate:
                limited += 1
                print(f"sleeping {a.sleep_429}s for the pull budget", flush=True)
                time.sleep(a.sleep_429)
        if a.once:
            print(f"--once: stopping with {len(missing)-0} attempted, "
                  f"{limited} rate-limited", flush=True)
            return 0


if __name__ == "__main__":
    sys.exit(main())
