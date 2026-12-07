#!/usr/bin/env python3
"""Drain a ``make_jobs.py`` job file across the given GPUs, one worker subprocess per job, with
skip-if-complete and one automatic retry on failure.

Each GPU process claims the next unclaimed line of the job file under an ``flock``, so N GPUs drain the
same file with no pre-sharded per-GPU list. A job whose output file already has the expected record
count is marked done and skipped without launching a worker, so a killed and restarted campaign does
not redo finished work.

Usage:
  python -m benchmarks.qwen3_tasks.run_jobs --jobs outputs/qwen3_tasks/jobs.jsonl \\
      --out outputs/qwen3_tasks/results --data-root outputs/data --gpus 0,1
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time


_WORKER_MODULE = {
    "aime25": "benchmarks.qwen3_tasks.workers.aime",
    "aime26": "benchmarks.qwen3_tasks.workers.aime",
    "gpqa": "benchmarks.qwen3_tasks.workers.gpqa",
    "math500": "benchmarks.qwen3_tasks.workers.math500",
    "humaneval": "benchmarks.qwen3_tasks.workers.humaneval",
    "niah": "benchmarks.qwen3_tasks.workers.niah",
}

_MODEL_TO_HF = {"4B": "Qwen/Qwen3-4B", "8B": "Qwen/Qwen3-8B", "14B": "Qwen/Qwen3-14B",
               "0.6B": "Qwen/Qwen3-0.6B"}


def _expected_records(job: dict) -> int:
    task = job["task"]
    if task == "niah":
        return job.get("num_samples", 100)
    if task == "math500":
        return job["shard_hi"] - job["shard_lo"]
    if task == "humaneval":
        return job.get("num_tasks", 164)
    return job.get("num_items", 30 if task.startswith("aime") else 198)


def _output_path(out_root: str, job: dict) -> str:
    task, model, arm, p = job["task"], job["model"], job["arm"], job["pass"]
    d = os.path.join(out_root, task, model, arm)
    if task == "niah":
        return os.path.join(d, "samples.jsonl")
    if task == "math500":
        return os.path.join(d, f"pass{p}_s{job['shard_lo']}.jsonl")
    return os.path.join(d, f"pass{p}.jsonl")


def _build_cmd(job: dict, out_path: str, data_root: str, model_arg: str, python: str,
              max_tokens: int, max_model_len: int) -> list[str]:
    task, arm, p = job["task"], job["arm"], job["pass"]
    module = _WORKER_MODULE[task]
    base = [python, "-m", module, "--arm", arm, "--model", model_arg, "--data-root", data_root,
           "--output", out_path]
    if arm == "k3v3":
        base += ["--engine", "hf"]   # the plugin has no K3V3 kernel; use the sealkv_hf quantizer
    if task != "niah":
        # niah.py has no --max-tokens/--max-model-len flags: it always generates --max-gen-toks (128,
        # its own default) and derives max_model_len from --seq-len itself.
        base += ["--max-tokens", str(max_tokens), "--max-model-len", str(max_model_len)]
    if task in ("aime25", "aime26"):
        base += ["--year", "25" if task == "aime25" else "26", "--pass-idx", str(p),
                "--num-problems", str(job["num_items"])]
    elif task == "gpqa":
        base += ["--pass-idx", str(p), "--num-questions", str(job["num_items"])]
    elif task == "math500":
        base += ["--pass-idx", str(p), "--shard-lo", str(job["shard_lo"]), "--shard-hi", str(job["shard_hi"])]
    elif task == "humaneval":
        base += ["--pass-idx", str(p), "--num-tasks", str(job["num_tasks"])]
    elif task == "niah":
        base += ["--seq-len", str(job.get("seq_len", 32768)), "--num-samples", str(job.get("num_samples", 100))]
    return base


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
    n = sum(1 for _ in open(path))
    return n >= need


def drain(gpu: int, jobs_path: str, out_root: str, data_root: str, python: str, max_tokens: int,
         max_model_len: int, log_dir: str, done_dir: str, lock_path: str, claimed_dir: str,
         model_map: dict) -> None:
    while True:
        claim = claim_next(jobs_path, lock_path, claimed_dir)
        if claim is None:
            print(f"[gpu{gpu}] queue empty", flush=True)
            return
        i, job = claim
        out_path = _output_path(out_root, job)
        need = _expected_records(job)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if _complete(out_path, need):
            open(os.path.join(done_dir, f"{i}"), "w").write("skip-preexisting\n")
            print(f"[gpu{gpu}] SKIP job {i} ({job['task']} {job['model']} {job['arm']} pass{job['pass']})",
                 flush=True)
            continue
        model_arg = model_map.get(job["model"], job["model"])
        cmd = _build_cmd(job, out_path, data_root, model_arg, python, max_tokens, max_model_len)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["SEALKV_PASS_INDEX"] = str(job["pass"])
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
        open(os.path.join(done_dir, f"{i}"), "w").write(f"{status} {dt:.0f}s\n")
        print(f"[gpu{gpu}] {status} job {i} ({job['task']} {job['model']} {job['arm']} pass{job['pass']}) in {dt:.0f}s",
             flush=True)
        if not (rc == 0 and ok):
            fail_marker = os.path.join(claimed_dir, f"{i}.fail")
            n = int(open(fail_marker).read()) + 1 if os.path.exists(fail_marker) else 1
            open(fail_marker, "w").write(str(n))
            if n < 2:  # one retry
                os.remove(os.path.join(claimed_dir, str(i)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, help="a make_jobs.py output file")
    ap.add_argument("--out", required=True, help="root directory for per-(task,model,arm) result files")
    ap.add_argument("--data-root", default="outputs/data")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices to drain the queue on (sequentially, one at a time, in this process; run one process per GPU for real parallelism)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=33792)
    ap.add_argument("--dry-run", action="store_true", help="print what would run without running it")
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
            cmd = _build_cmd(job, out_path, args.data_root, _MODEL_TO_HF.get(job["model"], job["model"]),
                            args.python, args.max_tokens, args.max_model_len)
            print(f"job {i}: CUDA_VISIBLE_DEVICES=<gpu> " + " ".join(cmd))
        return

    for gpu in gpus:
        drain(gpu, args.jobs, args.out, args.data_root, args.python, args.max_tokens, args.max_model_len,
             log_dir, done_dir, lock_path, claimed_dir, _MODEL_TO_HF)


if __name__ == "__main__":
    main()
