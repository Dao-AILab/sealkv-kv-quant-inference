#!/usr/bin/env python3
"""HumanEval worker: all 164 tasks per pass, raw code-completion chat generation.

Doc id = the task index (0-163); one output file per pass (the file name already encodes the pass, so
doc ids do not need to). Grading is sandboxed code execution, done offline by ``score.py``
(``benchmarks/graders/humaneval_exec.py``) rather than in this process, which never executes
model-written code itself.
"""
from __future__ import annotations

import argparse
import time

from benchmarks.data.loader import load_jsonl
from benchmarks.graders.humaneval_exec import extract_code
from benchmarks.qwen3_tasks.workers import _engine

_INSTRUCTION = ("\nComplete the function. Provide the full implementation inside a single "
               "```python code block, including the function signature.")


def build_prompts(idxs: list[int], data_root: str):
    rows = load_jsonl("humaneval", root=data_root)
    prompts, ctx = [], []
    for idx in idxs:
        ex = rows[idx]
        prompts.append([{"role": "user", "content": ex["prompt"] + _INSTRUCTION}])
        ctx.append((idx, ex["task_id"], ex["prompt"], ex["test"], ex["entry_point"]))
    return prompts, ctx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(_engine.ARM_SPECS), help="human-readable arm name")
    ap.add_argument("--kv", default=None, help="expert use: a raw sealkv:k{K}v{V}[,...] spec, overrides --arm")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="override the pinned snapshot revision for --model (default: the known pin in workers/_engine.py, if any)")
    ap.add_argument("--data-root", default="outputs/data")
    ap.add_argument("--pass-idx", type=int, default=0, help="which pass this invocation is; with --seed, the sampling seed is seed + pass")
    ap.add_argument("--num-tasks", type=int, default=164, help="tasks to run (default: all 164)")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=33792)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="sampling seed; pass p uses seed + p (default: unseeded)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--engine", choices=_engine.ENGINES, default="plugin",
                    help="plugin: the served sealkv_vllm plugin (fused kernels, CUDA graphs); hf: the sealkv_hf "
                         "simulated quantizer (any bit width)")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="concurrent requests (plugin engine: also sizes the plugin's slot pool; default 32)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    _engine.setup_environment()
    spec = args.kv if args.kv else _engine.resolve_arm(args.arm or "bf16")
    _engine.install_arm(spec, args.max_model_len, args.engine)

    idxs = list(range(args.num_tasks))
    done = _engine.read_done_doc_ids(args.output)
    remaining = [i for i in idxs if i not in done]
    print(f"[humaneval] arm={args.arm} spec={spec!r} {len(done)} done, {len(remaining)} remaining", flush=True)
    if not remaining:
        print("nothing to do", flush=True)
        return

    prompts, ctx = build_prompts(remaining, args.data_root)

    llm = _engine.build_llm(args.model, args.max_model_len, args.gpu_mem_util, revision=args.revision,
                             max_num_seqs=args.max_num_seqs, engine=args.engine, spec=spec)
    _engine.assert_engine_safe(llm, spec, args.engine)

    from vllm import SamplingParams

    seed = _engine.sampling_seed(args.seed, args.pass_idx)
    sp_kwargs = dict(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, seed=seed)
    if args.top_k > 0:
        sp_kwargs["top_k"] = args.top_k
    sp = SamplingParams(**sp_kwargs)
    t0 = time.time()
    outs = llm.chat(messages=prompts, sampling_params=sp, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": True})
    wall = time.time() - t0
    print(f"[humaneval] batch wall {wall:.1f}s over {len(remaining)} requests", flush=True)

    _engine.fire_check(spec, args.engine)

    records = []
    for (idx, task_id, prompt, test, entry_point), out in zip(ctx, outs):
        response = out.outputs[0].text
        code = extract_code(response, entry_point)
        records.append({
            "doc_id": idx, "task_id": task_id, "prompt": prompt, "response": response,
            "completion_code": code, "test": test, "entry_point": entry_point,
            "correct": None,  # graded offline (sandboxed exec); see score.py
            "n_gen_tokens": len(out.outputs[0].token_ids), "model": args.model, "arm": args.arm, "engine": args.engine,
            "task": "humaneval",
        })
    _engine.append_records(args.output, records)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
