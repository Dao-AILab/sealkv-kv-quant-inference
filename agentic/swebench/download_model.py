#!/usr/bin/env python3
"""Sequential, resumable download of Qwen3-Coder-30B-A3B-Instruct at the pinned revision.

Fetches one file at a time, so an interrupted download resumes where it stopped.

Usage:  HF_HOME=/path/to/cache python3 download_model.py
"""
import os
import sys
import time

from huggingface_hub import HfApi, hf_hub_download

REPO = os.environ.get("SWEBV_MODEL", "Qwen/Qwen3-Coder-30B-A3B-Instruct")
REVISION = os.environ.get("SWEBV_MODEL_REVISION", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120")

api = HfApi()
files = [f for f in api.list_repo_files(REPO, revision=REVISION)
         if not f.startswith("original/") and not f.endswith(".pth")]
print(f"{REPO} @ {REVISION}: {len(files)} files to fetch", flush=True)
total = 0.0
for i, f in enumerate(sorted(files), 1):
    for attempt in range(5):
        try:
            t0 = time.time()
            p = hf_hub_download(REPO, f, revision=REVISION)
            sz = os.path.getsize(os.path.realpath(p)) / 2 ** 30
            total += sz
            print(f"[{i}/{len(files)}] {f}  {sz:.2f} GiB  {time.time()-t0:.0f}s  "
                  f"cumulative {total:.1f} GiB", flush=True)
            break
        except Exception as e:
            print(f"[{i}/{len(files)}] {f} attempt {attempt+1} failed: "
                  f"{type(e).__name__}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        print(f"GIVING UP on {f}", flush=True)
        sys.exit(1)
print(f"DOWNLOAD_DONE {total:.1f} GiB", flush=True)
