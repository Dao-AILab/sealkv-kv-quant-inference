#!/usr/bin/env python3
"""Run a ``make_jobs.py`` job file on the given GPUs, one ``worker.py`` subprocess per job. Jobs that
already have complete output are skipped, and a failed job is retried once. Jobs are claimed under an
``flock`` lock, so each GPU starts its next job as soon as it is free.

Usage:
  python -m benchmarks.longbench.run_jobs --jobs outputs/longbench/jobs.jsonl \\
      --out outputs/longbench/out --gpus 0,1
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")


def _output_path(out_root: str, job: dict) -> str:
    model = job["model"].split("/")[-1]
    d = os.path.join(out_root, model, job["arm"])
    n = job["n_shards"]
    return os.path.join(d, f"{job['task']}.s{job['shard_id']}of{n}.jsonl")


def _expected(job: dict) -> int:
    prompts = os.path.join(PROMPTS_DIR, f"{job['task']}.jsonl")
    n = sum(1 for line in open(prompts) if line.strip())
    ids = [i for i in range(n) if i % job["n_shards"] == job["shard_id"]]
    if job.get("limit"):
        ids = ids[:job["limit"]]
    return len(ids)


def _build_cmd(job: dict, out_path: str, python: str, max_model_len: int, gpu_mem_util: float) -> list[str]:
    prompts = os.path.join(PROMPTS_DIR, f"{job['task']}.jsonl")
    cmd = [python, "-m", "benchmarks.longbench.worker", "--arm", job["arm"], "--task", job["task"],
           "--prompts", prompts, "--model", job["model"], "--output", out_path,
           "--shard-id", str(job["shard_id"]), "--n-shards", str(job["n_shards"]),
           "--max-model-len", str(max_model_len), "--gpu-mem-util", str(gpu_mem_util)]
    if job.get("limit"):
        cmd += ["--limit", str(job["limit"])]
    return cmd


def claim_next(jobs_path: str, lock_path: str, claimed_dir: str) -> tuple[int, dict] | None:
    with open(lock_path, "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        with open(jobs_path) as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            marker = os.path.join(claimed_dir, str(i))
            if os.path.exists(marker):
                continue
            os.makedirs(claimed_dir, exist_ok=True)
            open(marker, "w").write(str(time.time()))
            return i, json.loads(line)
    return None


def _complete(path: str, need: int) -> bool:
    if not os.path.exists(path):
        return False
    return sum(1 for _ in open(path)) >= need


def drain(gpu: int, jobs_path: str, out_root: str, python: str, max_model_len: int, gpu_mem_util: float,
         log_dir: str, done_dir: str, lock_path: str, claimed_dir: str) -> None:
    while True:
        claim = claim_next(jobs_path, lock_path, claimed_dir)
        if claim is None:
            print(f"[gpu{gpu}] queue empty", flush=True)
            return
        i, job = claim
        out_path = _output_path(out_root, job)
        need = _expected(job)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if _complete(out_path, need):
            os.makedirs(done_dir, exist_ok=True)
            open(os.path.join(done_dir, str(i)), "w").write("skip-preexisting\n")
            print(f"[gpu{gpu}] SKIP job {i} ({job['model']} {job['arm']} {job['task']})", flush=True)
            continue
        cmd = _build_cmd(job, out_path, python, max_model_len, gpu_mem_util)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"job{i}.gpu{gpu}.log")
        t0 = time.time()
        with open(log_path, "w") as logf:
            logf.write("# " + " ".join(cmd) + "\n")
            logf.flush()
            rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        ok = _complete(out_path, need)
        dt = time.time() - t0
        status = "DONE" if (rc == 0 and ok) else f"FAIL(rc={rc},complete={ok})"
        os.makedirs(done_dir, exist_ok=True)
        open(os.path.join(done_dir, str(i)), "w").write(f"{status} {dt:.0f}s\n")
        print(f"[gpu{gpu}] {status} job {i} ({job['model']} {job['arm']} {job['task']}) in {dt:.0f}s", flush=True)
        if not (rc == 0 and ok):
            fail_marker = os.path.join(claimed_dir, f"{i}.fail")
            n = int(open(fail_marker).read()) + 1 if os.path.exists(fail_marker) else 1
            open(fail_marker, "w").write(str(n))
            if n < 2:  # one retry
                os.remove(os.path.join(claimed_dir, str(i)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, help="a make_jobs.py output file")
    ap.add_argument("--out", required=True, help="root directory for per-(model,arm,task) result files")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices; jobs run one at a time per GPU in this process (run one process per GPU for parallel runs)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-mem-util", type=float, default=0.92)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    state_dir = os.path.join(args.out, "_state")
    lock_path = os.path.join(state_dir, "queue.lock")
    claimed_dir = os.path.join(state_dir, "claimed")
    done_dir = os.path.join(state_dir, "done")
    log_dir = os.path.join(state_dir, "logs")
    os.makedirs(state_dir, exist_ok=True)

    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    if args.dry_run:
        with open(args.jobs) as f:
            jobs = [json.loads(line) for line in f if line.strip()]
        for i, job in enumerate(jobs):
            out_path = _output_path(args.out, job)
            cmd = _build_cmd(job, out_path, args.python, args.max_model_len, args.gpu_mem_util)
            print(f"job {i}: CUDA_VISIBLE_DEVICES=<gpu> " + " ".join(cmd))
        return

    for gpu in gpus:
        drain(gpu, args.jobs, args.out, args.python, args.max_model_len, args.gpu_mem_util,
             log_dir, done_dir, lock_path, claimed_dir)


if __name__ == "__main__":
    main()
