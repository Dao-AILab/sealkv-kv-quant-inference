#!/usr/bin/env python3
"""Run GPT-OSS evaluation jobs (one per ``(task, arm, shard)``) on the given GPUs, one ``worker.py``
subprocess per job. Jobs are claimed from a shared queue file under an ``flock`` lock. Re-running is
safe: the worker skips sample ids that already have a record.

Pass the GPU indices to use with ``--gpus`` (for example ``--gpus 0`` or ``--gpus 0,1``). Each GPU
runs its jobs one after another in this process; start one process per GPU to run them in parallel.

Usage:
  python -m benchmarks.gptoss.dispatch --model openai/gpt-oss-20b --gpus 0 \\
      --arms bf16,sealkv --tasks aime25,gpqa,niah16k,niah32k --out outputs/gptoss
  python -m benchmarks.gptoss.dispatch ... --dry-run
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

_TASK_ARGS = {
    "aime25": ["--task", "aime25"],
    "gpqa": ["--task", "gpqa"],
    "niah16k": ["--task", "niah", "--seq-len", "16384"],
    "niah32k": ["--task", "niah", "--seq-len", "32768"],
}


def build_jobs(tasks: list[str], arms: list[str], n_shards: int) -> list[dict]:
    jobs = []
    for task in tasks:
        for arm in arms:
            for shard in range(n_shards):
                jobs.append({"task": task, "arm": arm, "shard_id": shard, "n_shards": n_shards})
    return jobs


def _output_path(out_root: str, model: str, job: dict) -> str:
    short = model.split("/")[-1]
    n = job["n_shards"]
    return os.path.join(out_root, short, job["task"], f"{job['arm']}.shard{job['shard_id']}of{n}.jsonl")


def _build_cmd(job: dict, out_path: str, model: str, python: str, extra: list[str]) -> list[str]:
    cmd = [python, "-m", "benchmarks.gptoss.worker", "--model", model, "--arm", job["arm"],
           "--output", out_path, "--shard-id", str(job["shard_id"]), "--n-shards", str(job["n_shards"])]
    cmd += _TASK_ARGS[job["task"]]
    return cmd + extra


def claim_next(jobs, lock_path: str, claimed_dir: str):
    with open(lock_path, "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        for i, job in enumerate(jobs):
            marker = os.path.join(claimed_dir, str(i))
            if os.path.exists(marker):
                continue
            os.makedirs(claimed_dir, exist_ok=True)
            open(marker, "w").write(str(time.time()))
            return i, job
    return None


def drain(gpu: int, jobs: list[dict], out_root: str, model: str, python: str, extra: list[str],
         log_dir: str, done_dir: str, lock_path: str, claimed_dir: str) -> None:
    while True:
        claim = claim_next(jobs, lock_path, claimed_dir)
        if claim is None:
            print(f"[gpu{gpu}] queue empty", flush=True)
            return
        i, job = claim
        out_path = _output_path(out_root, model, job)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cmd = _build_cmd(job, out_path, model, python, extra)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"job{i}.gpu{gpu}.log")
        t0 = time.time()
        with open(log_path, "w") as logf:
            logf.write("# " + " ".join(cmd) + "\n")
            logf.flush()
            rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        os.makedirs(done_dir, exist_ok=True)
        open(os.path.join(done_dir, str(i)), "w").write(f"rc={rc} {dt:.0f}s\n")
        print(f"[gpu{gpu}] {'DONE' if rc == 0 else f'FAIL(rc={rc})'} job {i} "
             f"({job['task']} {job['arm']}) in {dt:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices, drained one job at a time in this process; run one process per GPU for parallel runs")
    ap.add_argument("--arms", default="bf16,sealkv")
    ap.add_argument("--tasks", default="aime25,gpqa,niah16k,niah32k")
    ap.add_argument("--n-shards", type=int, default=1, help="shard each (task,arm) across this many jobs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="", help="extra worker.py args, e.g. '--n-repeats 1 --limit 2'")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    gpus = [int(g) for g in a.gpus.split(",") if g.strip() != ""]
    if not gpus or any(g < 0 for g in gpus):
        raise SystemExit(f"dispatch: --gpus {a.gpus!r} must list one or more non-negative GPU indices")
    jobs = build_jobs(a.tasks.split(","), a.arms.split(","), a.n_shards)
    extra = a.extra.split() if a.extra else []
    state = os.path.join(a.out, "_state")
    lock_path, claimed_dir = os.path.join(state, "queue.lock"), os.path.join(state, "claimed")
    done_dir, log_dir = os.path.join(state, "done"), os.path.join(state, "logs")
    os.makedirs(state, exist_ok=True)

    if a.dry_run:
        for i, job in enumerate(jobs):
            out_path = _output_path(a.out, a.model, job)
            cmd = _build_cmd(job, out_path, a.model, a.python, extra)
            print(f"job {i}: CUDA_VISIBLE_DEVICES=<gpu> " + " ".join(cmd))
        return 0

    for gpu in gpus:
        drain(gpu, jobs, a.out, a.model, a.python, extra, log_dir, done_dir, lock_path, claimed_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
