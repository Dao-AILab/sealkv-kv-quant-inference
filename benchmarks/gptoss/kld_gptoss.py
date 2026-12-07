#!/usr/bin/env python3
"""WikiText-2 teacher-forced KL divergence for GPT-OSS: BF16 reference vs SealKV K4V4 (head_dim 64).

Uses the same statistics and chunking as the other KL-divergence runs (``benchmarks.kld.harness``:
``KLDStats``, ``load_wikitext2_tokens``, 16-token pieces, 32 chunks of 4,096 tokens, second half scored),
with a GPT-OSS quantization hook (``sealkv_hf.hf_gptoss``). Sliding-window layers (every even layer,
128-token window) are bypassed rather than sealed, as in the vLLM path (``benchmarks.gptoss.worker``).

Two GPT-OSS adaptations, both specific to this script:

- MXFP4 weights are dequantized to BF16 on load (``transformers.Mxfp4Config(dequantize=True)``). The
  quantized path runs through the HF reference quantizer (``sealkv_hf``), not the fused vLLM kernels,
  which support head dimension 128 only.
- The 120B model is sharded across all visible GPUs (``device_map="auto"``) because its BF16 weights do
  not fit on one GPU. The 20B model runs on one GPU.

Framing: gpt-oss is instruction-tuned, so raw WikiText-2 text is far out of its distribution (perplexity
on the order of 10^3). ``--framing raw`` (the default) scores raw WikiText-2 chunks the same way as the
other KL-divergence runs. ``--framing harmony`` places each chunk in the assistant final channel of a
minimal harmony conversation, which is closer to gpt-oss's chat format but differs from the other runs.

Usage:
  python -m benchmarks.gptoss.kld_gptoss --model openai/gpt-oss-20b --wikitext outputs/data/wikitext2/wiki.test.raw \\
      --chunks 32 --out outputs/gptoss/kld_20b.json
  python -m benchmarks.gptoss.kld_gptoss --help          # every flag, no GPU or network needed
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time


def _build_model_kwargs(n_gpu: int):
    import torch
    from transformers import Mxfp4Config

    kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation="eager",
                 quantization_config=Mxfp4Config(dequantize=True))
    kwargs["device_map"] = "auto" if n_gpu > 1 else "cuda:0"
    return kwargs


def chunk_logprobs(model, chunk, first: int, piece: int):
    """Teacher-forced forward in ``piece``-token steps with a GPT-OSS cache that knows the per-layer
    sliding windows (``sealkv_hf.hf_gptoss.build_gptoss_cache``). Returns fp32 log-probs for positions
    ``[first, n_ctx - 2]``."""
    import torch
    import torch.nn.functional as F

    from sealkv_hf.hf_gptoss import build_gptoss_cache

    n_ctx = chunk.numel()
    cache = build_gptoss_cache(model)
    rows = []
    with torch.no_grad():
        for start in range(0, n_ctx, piece):
            ids = chunk[start:start + piece].unsqueeze(0).to(model.device)
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits[0]
            for j in range(logits.shape[0]):
                pos = start + j
                if first <= pos <= n_ctx - 2:
                    rows.append(logits[j].float())
    return F.log_softmax(torch.stack(rows, dim=0), dim=-1)


def harmony_wrap(tok, n_ctx: int, wikitext_path: str, n_chunks: int, piece: int):
    """Wrap each WikiText-2 chunk in the assistant FINAL channel of a minimal harmony conversation
    (``--framing harmony``; see the module docstring)."""
    from benchmarks.kld.harness import load_wikitext2_tokens

    import torch

    prefix = tok.apply_chat_template([{"role": "user", "content": "Write an encyclopedia article."}],
                                     add_generation_prompt=True, tokenize=True)
    prefix = list(prefix) + tok.encode("<|channel|>final<|message|>", add_special_tokens=False)
    body = load_wikitext2_tokens(tok, wikitext_path, n_ctx=n_ctx - len(prefix), n_chunks=n_chunks)
    return [torch.cat([torch.tensor(prefix, dtype=c.dtype), c]) for c in body], len(prefix)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--gpus", default="0", help="visible GPU indices, e.g. '0' or '0,1' (the 120B model needs several GPUs)")
    ap.add_argument("--wikitext", default=None, help="path to wiki.test.raw (benchmarks/kld/fetch_wikitext2.py); required unless --dry-run")
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--bits", type=int, default=4, help="SealKV K=V bits (default 4, i.e. K4V4)")
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--framing", default="raw", choices=["raw", "harmony"],
                    help="raw (default): plain WikiText-2, as in the other KL-divergence runs. "
                         "harmony: wrap each chunk in gpt-oss's chat format (see the module docstring).")
    ap.add_argument("--out", default=None, help="output JSON path (required unless --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved configuration and exit; no GPU, network or model load")
    a = ap.parse_args()
    if not a.dry_run and not a.out:
        ap.error("--out is required unless --dry-run is given")

    piece = 16  # same value as benchmarks.kld.harness.PIECE; a local copy so --dry-run needs no torch
    first = a.n_ctx // 2
    spec_str = f"sealkv:k{a.bits}v{a.bits},T={a.head_dim},L=10,sink={a.sink},window={a.window}"
    config = dict(model=a.model, n_ctx=a.n_ctx, chunks=a.chunks, bits=a.bits, sink=a.sink,
                 window=a.window, head_dim=a.head_dim, framing=a.framing, piece=piece, first=first,
                 spec=spec_str, weights="mxfp4->bf16 dequant", attn="eager")
    print(f"[kld_gptoss] config: {config}", flush=True)
    if a.dry_run:
        return 0
    if not a.wikitext:
        raise SystemExit("kld_gptoss: --wikitext PATH is required (see benchmarks/kld/fetch_wikitext2.py); pass --dry-run to only print the configuration")

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus
    n_gpu = len([g for g in a.gpus.split(",") if g])
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.kld.harness import KLDStats, load_wikitext2_tokens
    from sealkv_hf import hf_gptoss
    from sealkv_hf.spec import parse

    spec = parse(spec_str)
    if spec.T != a.head_dim:
        raise SystemExit(f"kld_gptoss: spec.T={spec.T} != --head-dim {a.head_dim}")

    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, **_build_model_kwargs(n_gpu))
    model.eval()
    print(f"[kld_gptoss] loaded {a.model} in {time.time() - t0:.0f}s; head_dim={model.config.head_dim} "
         f"layer_types[:4]={list(model.config.layer_types)[:4]}", flush=True)
    if model.config.head_dim != a.head_dim:
        raise SystemExit(f"kld_gptoss: model.config.head_dim={model.config.head_dim} != --head-dim {a.head_dim}")

    if a.framing == "harmony":
        chunks, prefix_len = harmony_wrap(tok, a.n_ctx, a.wikitext, a.chunks, piece)
        print(f"[kld_gptoss] harmony-wrapped: {prefix_len}-token prefix + {a.n_ctx - prefix_len} wiki tokens/chunk", flush=True)
    else:
        chunks = load_wikitext2_tokens(tok, a.wikitext, n_ctx=a.n_ctx, n_chunks=a.chunks)
    print(f"[kld_gptoss] {len(chunks)} chunk(s) x {a.n_ctx}; piece={piece}; scoring [{first}, {a.n_ctx - 2}]", flush=True)

    stats = KLDStats()
    t0 = time.time()
    for i, chunk in enumerate(chunks):
        lp_ref = chunk_logprobs(model, chunk, first, piece)
        with hf_gptoss.install(spec, model, head_dim=a.head_dim):
            lp_q = chunk_logprobs(model, chunk, first, piece)
        stats.update(lp_ref, lp_q, chunk[first + 1:].to(lp_ref.device))
        del lp_ref, lp_q
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[kld_gptoss] {i + 1}/{len(chunks)} mean_kld={np.mean(stats.kld):.6f} "
             f"({time.time() - t0:.0f}s)", flush=True)

    res = stats.report()
    res["config"] = config
    res["timing_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=1), flush=True)
    print(f"[kld_gptoss] wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
