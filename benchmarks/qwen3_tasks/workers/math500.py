#!/usr/bin/env python3
"""MATH-500 worker: all 500 problems per pass, thinking-on chat generation.

A pass can be split into shards (``--shard-lo``/``--shard-hi``); shard boundaries do not change doc ids.
Doc id = ``pass*1000 + idx`` (idx 0-499). This worker only extracts the boxed answer. Grading needs
``latex2sympy2``, so it runs offline in ``score.py`` via ``benchmarks/graders/math_eq.py``.
"""
from __future__ import annotations

import argparse
import time

from benchmarks.data.loader import load_jsonl
from benchmarks.graders.math_answer import extract_answer
from benchmarks.qwen3_tasks.workers import _engine


def build_prompts(doc_ids: list[int], data_root: str):
    rows = load_jsonl("math500", root=data_root)
    prompts, ctx = [], []
    for doc_id in doc_ids:
        idx = doc_id % 1000
        ex = rows[idx]
        content = ex["problem"] + _engine.BOXED_INSTRUCTION
        prompts.append([{"role": "user", "content": content}])
        ctx.append((doc_id, ex["problem"], str(ex["answer"])))
    return prompts, ctx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(_engine.ARM_SPECS), help="human-readable arm name")
    ap.add_argument("--kv", default=None, help="expert use: a raw sealkv:k{K}v{V}[,...] spec, overrides --arm")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="override the pinned snapshot revision for --model (default: the known pin in workers/_engine.py, if any)")
    ap.add_argument("--data-root", default="outputs/data")
    ap.add_argument("--pass-idx", type=int, default=None,
                    help="which pass this invocation covers; default: $SEALKV_PASS_INDEX or 0")
    ap.add_argument("--shard-lo", type=int, default=0, help="first problem index this invocation covers")
    ap.add_argument("--shard-hi", type=int, default=500, help="one past the last problem index")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=33792)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=None,
                    help="sampling seed; pass p uses seed + p (default: unseeded)")
    ap.add_argument("--engine", choices=_engine.ENGINES, default="plugin",
                    help="plugin: the served sealkv_vllm plugin (fused kernels, CUDA graphs); hf: the sealkv_hf "
                         "simulated quantizer (any bit width)")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="concurrent requests (plugin engine: also sizes the plugin's slot pool; default 32)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import os as _os

    p = args.pass_idx if args.pass_idx is not None else int(_os.environ.get("SEALKV_PASS_INDEX", "0"))
    seed = _engine.sampling_seed(args.seed, p)

    _engine.setup_environment()
    spec = args.kv if args.kv else _engine.resolve_arm(args.arm or "bf16")
    _engine.install_arm(spec, args.max_model_len, args.engine)

    doc_ids = [p * 1000 + i for i in range(args.shard_lo, args.shard_hi)]
    done = _engine.read_done_doc_ids(args.output)
    remaining = [d for d in doc_ids if d not in done]
    print(f"[math500] arm={args.arm} spec={spec!r} pass={p} {len(done)} done, {len(remaining)} remaining",
         flush=True)
    if not remaining:
        print("nothing to do", flush=True)
        return

    prompts, ctx = build_prompts(remaining, args.data_root)

    llm = _engine.build_llm(args.model, args.max_model_len, args.gpu_mem_util, revision=args.revision,
                             max_num_seqs=args.max_num_seqs, engine=args.engine, spec=spec)
    _engine.assert_engine_safe(llm, spec, args.engine)

    from vllm import SamplingParams

    sp_kwargs = dict(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, seed=seed)
    if args.top_k > 0:
        sp_kwargs["top_k"] = args.top_k
    sp = SamplingParams(**sp_kwargs)
    t0 = time.time()
    outs = llm.chat(messages=prompts, sampling_params=sp, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": True})
    wall = time.time() - t0
    print(f"[math500] batch wall {wall:.1f}s over {len(remaining)} requests", flush=True)

    _engine.fire_check(spec, args.engine)

    records = []
    for (doc_id, problem, target), out in zip(ctx, outs):
        response = out.outputs[0].text
        extracted = extract_answer(response)
        records.append({
            "doc_id": doc_id, "problem_idx": doc_id % 1000, "repeat": doc_id // 1000,
            "problem": problem, "response": response, "target": target,
            "extracted": extracted,
            "correct": None,  # graded offline (needs latex2sympy2); see score.py
            "n_gen_tokens": len(out.outputs[0].token_ids), "model": args.model, "arm": args.arm, "engine": args.engine,
            "task": "math500",
        })
    _engine.append_records(args.output, records)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
