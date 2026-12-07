#!/usr/bin/env python3
"""GPQA-Diamond worker: all 198 questions per pass, thinking-on chat generation, last-letter grading.

Doc id = ``pass_idx*1000 + question_idx``. Answer choices are shuffled into A/B/C/D order by one fixed
``random.Random(0)`` draw over all (question, repeat) pairs, following OpenAI's simple-evals convention.
The draw covers up to 16 repeats, so every pass index gets the same permutation.
"""
from __future__ import annotations

import argparse
import random
import time

from benchmarks.data.loader import load_csv
from benchmarks.graders.gpqa import build_prompt, extract_gpqa_letter
from benchmarks.qwen3_tasks.workers import _engine

_N_REPEATS_MAX = 16


def _permutation_table(rows):
    rng = random.Random(0)
    all_examples = [(i + r * 1000, ex) for r in range(_N_REPEATS_MAX) for i, ex in enumerate(rows)]
    perms = [rng.sample(range(4), 4) for _ in all_examples]
    return {doc_id: perm for (doc_id, _ex), perm in zip(all_examples, perms)}, {
        doc_id: ex for doc_id, ex in all_examples
    }


def build_prompts(doc_ids: list[int], data_root: str):
    rows = load_csv("gpqa_diamond", root=data_root)
    perm_by_doc, ex_by_doc = _permutation_table(rows)
    prompts, targets = [], []
    for doc_id in doc_ids:
        ex = ex_by_doc[doc_id]
        perm = perm_by_doc[doc_id]
        choices = [ex["Correct Answer"], ex["Incorrect Answer 1"],
                   ex["Incorrect Answer 2"], ex["Incorrect Answer 3"]]
        choices = [choices[i] for i in perm]
        correct_letter = "ABCD"[choices.index(ex["Correct Answer"])]
        prompt = build_prompt(ex["Question"], tuple(choices))
        prompts.append([{"role": "user", "content": prompt}])
        targets.append((doc_id, prompt, correct_letter))
    return prompts, targets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(_engine.ARM_SPECS), help="human-readable arm name")
    ap.add_argument("--kv", default=None, help="expert use: a raw sealkv:k{K}v{V}[,...] spec, overrides --arm")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="override the pinned snapshot revision for --model (default: the known pin in workers/_engine.py, if any)")
    ap.add_argument("--data-root", default="outputs/data")
    ap.add_argument("--pass-idx", type=int, default=None,
                    help="which pass this invocation covers; default: $SEALKV_PASS_INDEX or 0")
    ap.add_argument("--num-questions", type=int, default=198, help="questions this pass covers (default: all 198)")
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

    _engine.setup_environment()
    spec = args.kv if args.kv else _engine.resolve_arm(args.arm or "bf16")
    _engine.install_arm(spec, args.max_model_len, args.engine)

    doc_ids = [p * 1000 + i for i in range(args.num_questions)]
    done = _engine.read_done_doc_ids(args.output)
    remaining = [d for d in doc_ids if d not in done]
    print(f"[gpqa] arm={args.arm} spec={spec!r} pass={p} {len(done)} done, {len(remaining)} remaining", flush=True)
    if not remaining:
        print("nothing to do", flush=True)
        return

    prompts, ctx = build_prompts(remaining, args.data_root)

    llm = _engine.build_llm(args.model, args.max_model_len, args.gpu_mem_util, revision=args.revision,
                             max_num_seqs=args.max_num_seqs, engine=args.engine, spec=spec)
    _engine.assert_engine_safe(llm, spec, args.engine)

    from vllm import SamplingParams

    sp_kwargs = dict(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens,
                     seed=_engine.sampling_seed(args.seed, p))
    if args.top_k > 0:
        sp_kwargs["top_k"] = args.top_k
    sp = SamplingParams(**sp_kwargs)
    t0 = time.time()
    outs = llm.chat(messages=prompts, sampling_params=sp, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": True})
    wall = time.time() - t0
    print(f"[gpqa] batch wall {wall:.1f}s over {len(remaining)} requests", flush=True)

    _engine.fire_check(spec, args.engine)

    records = []
    for (doc_id, prompt, target), out in zip(ctx, outs):
        response = out.outputs[0].text
        extracted = extract_gpqa_letter(response)
        records.append({
            "doc_id": doc_id, "question_idx": doc_id % 1000, "repeat": doc_id // 1000,
            "prompt": prompt, "response": response, "target_letter": target,
            "extracted": extracted, "correct": 1 if extracted == target else 0,
            "n_gen_tokens": len(out.outputs[0].token_ids), "model": args.model, "arm": args.arm, "engine": args.engine,
            "task": "gpqa",
        })
    _engine.append_records(args.output, records)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
