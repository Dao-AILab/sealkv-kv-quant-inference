#!/usr/bin/env python3
"""LongBench v1 worker: greedy generation over frozen prompts (``build_prompts.py``) for one
``(model, arm, task)`` cell, using in-process vLLM. It uses the shared engine helpers in
``benchmarks.qwen3_tasks.workers._engine`` (eager, no prefix caching, no chunked prefill,
``block_size=16``, ``async_scheduling=False``), so the BF16 baseline and every SealKV arm run through
the same engine path.

Each invocation covers one shard of one task's prompts for one model and one arm. It appends
resumable JSONL records (skips ``doc_id``s already in ``--output``). If a non-BF16 arm's quantizer
never fires, it raises an error instead of writing unquantized results as SealKV
(``_engine.fire_check``).

Usage:
  python -m benchmarks.longbench.worker --arm k4v4 --task qasper --model Qwen/Qwen3-0.6B \\
      --prompts benchmarks/longbench/prompts/qasper.jsonl --output outputs/longbench/out/0.6B/k4v4/qasper.jsonl \\
      --limit 2   # a 2-sample smoke
"""
from __future__ import annotations

import argparse
import json
import os
import time

from benchmarks.longbench.arms import ARM_SPECS
from benchmarks.qwen3_tasks.workers import _engine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(ARM_SPECS), help="bf16, k2v2, k3v3, k4v2 or k4v4")
    ap.add_argument("--task", required=True, help="a task name with a prompts/<task>.jsonl file")
    ap.add_argument("--prompts", required=True, help="a build_prompts.py output file (prompts/<task>.jsonl)")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="override the pinned snapshot revision (default: the known pin in workers/_engine.py, if any)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=32768, help="32768 (prompts are at most 31,500 tokens, leaving room for generation)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.92)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: only the first N samples of this shard")
    args = ap.parse_args()

    _engine.setup_environment()
    spec = _engine.resolve_arm(args.arm)
    _engine.install_arm(spec, args.max_model_len)

    rows = [json.loads(line) for line in open(args.prompts) if line.strip()]
    bad = [r for r in rows if r["task"] != args.task]
    if bad:
        raise SystemExit(f"worker: {args.prompts} has {len(bad)} row(s) with task != {args.task!r}; "
                         "did you point --prompts at the wrong file?")
    if args.n_shards > 1:
        rows = [r for r in rows if r["index"] % args.n_shards == args.shard_id]
    if args.limit:
        rows = rows[:args.limit]
    done = _engine.read_done_doc_ids(args.output)
    # LongBench's own "doc_id" is `index` (build_prompts.py); _engine.read_done_doc_ids expects a
    # "doc_id" field, so records are written with both (see below) and this reads the same key back.
    remaining = [r for r in rows if r["index"] not in done]
    print(f"[longbench.worker] {args.model} {args.arm} {args.task} shard {args.shard_id}/{args.n_shards}: "
          f"{len(rows)} samples, {len(done)} done, {len(remaining)} remaining, "
          f"{sum(r['prompt_tokens'] for r in remaining)} prompt tokens", flush=True)
    if not remaining:
        print("nothing to do", flush=True)
        return

    llm = _engine.build_llm(args.model, args.max_model_len, args.gpu_mem_util, revision=args.revision)
    _engine.assert_engine_safe(llm, spec)

    from vllm import SamplingParams

    max_gen = remaining[0]["max_gen"]
    if not all(r["max_gen"] == max_gen for r in remaining):
        raise SystemExit(f"worker: {args.task} prompts do not share one max_gen (a build_prompts.py bug)")
    sp = SamplingParams(temperature=0.0, max_tokens=max_gen)
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in remaining], sampling_params=sp, use_tqdm=False)
    wall = time.time() - t0
    ntok = sum(r["prompt_tokens"] for r in remaining)
    print(f"[longbench.worker] batch wall {wall:.1f}s over {len(remaining)} samples "
          f"({ntok / wall:.0f} prompt tok/s)", flush=True)

    _engine.fire_check(spec)

    records = []
    for r, o in zip(remaining, outs):
        c = o.outputs[0]
        records.append(dict(doc_id=r["index"], index=r["index"], _id=r["_id"], task=args.task,
                            model=args.model, arm=args.arm, pred=c.text, n_gen=len(c.token_ids),
                            finish=c.finish_reason, answers=r["answers"], all_classes=r["all_classes"],
                            length=r["length"], prompt_tokens=r["prompt_tokens"],
                            engine_prompt_tokens=len(o.prompt_token_ids), truncated=r["truncated"]))
    _engine.append_records(args.output, records)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
