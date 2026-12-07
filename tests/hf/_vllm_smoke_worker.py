#!/usr/bin/env python3
"""Worker for ``test_vllm_stream_smoke.py``: builds one in-process vLLM engine for one arm,
generates, and prints one ``SMOKE {json}`` line. Run as a subprocess (one process per arm)
so each engine's GPU memory is fully released when the process exits, instead of
accumulating across parametrized cases in one pytest process.
"""
from __future__ import annotations

import argparse
import json
import os

MODEL = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def main():
    # HF_HOME is left to the caller's environment (default ~/.cache/huggingface/). The
    # offline flags are set here, not at module level, so that importing this module leaves
    # os.environ unchanged.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--gpu-mem-frac", type=float, default=0.35)
    ap.add_argument("--prompt-repeats", type=int, default=130,
                    help="repeats of the smoke prompt sentence (~7-8 tokens each); the "
                         "reference trellis backend (K=3) is much slower per sealed block "
                         "than the CUDA encoders (K=2, K=4), so a reference-backend arm may "
                         "want a shorter prompt")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    from sealkv import trellis
    from sealkv_hf import vllm_stream
    from sealkv_hf.spec import parse

    spec = parse(args.spec)
    vllm_stream.install(spec, head_dim=128, max_model_len=4096)
    llm = LLM(model=MODEL, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
             enforce_eager=True, block_size=spec.block,
             enable_prefix_caching=False, enable_chunked_prefill=False,
             max_model_len=4096, gpu_memory_utilization=args.gpu_mem_frac)
    vllm_stream.assert_engine_safe(llm, spec.block)

    # Both prompts are well past sink=128 + window=256, so at least one 16-token block is
    # sealed before generation starts.
    prompt = "The history of numerical computation spans many centuries. " * args.prompt_repeats
    prompts = [prompt, prompt.replace("history", "story")]
    params = SamplingParams(max_tokens=64, temperature=0.0)
    outputs = llm.generate(prompts, params)

    result = {
        "spec": args.spec,
        "n_outputs": len(outputs),
        "gen_lens": [len(o.outputs[0].token_ids) for o in outputs],
        "stats": vllm_stream.block_streaming_stats(),
        "trellis_backends": trellis.backend_report(),
    }
    print("SMOKE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
