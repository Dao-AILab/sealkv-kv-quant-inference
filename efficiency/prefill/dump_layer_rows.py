#!/usr/bin/env python3
"""Capture the prefill encoder's real input for whole layers. Runs one long prompt through the served
plugin (exact path, ``SEALKV_ENC_CTX`` unset or 64) with a hook on
``sealkv_vllm.backend.SealKVPool._seal44``, and saves the flat ``[K;V]`` residual rows of the layers
named by ``--layers``. The rows are rotated, mean-subtracted and scaled to the codebook's N(0,4)
target, which is the input ``encoder_bench.py --rows FILE.pt`` and ``onepass_mse.py --rows FILE.pt``
expect.

The prompt must be at least ``--prompt-tokens`` tokens (default 31,248) so the layers reach a sealed
block. Pass ``--text-file``: any long plain-text file, such as a document, a book or a transcript.

usage: python -m efficiency.prefill.dump_layer_rows --gpu 0 --text-file DOC.txt \
           --layers 0,17,35 --out rows.pt
"""
from __future__ import annotations

import argparse
import math
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None,
                    help="override the pinned snapshot revision for --model (default: the pin in "
                         "benchmarks/qwen3_tasks/workers/_engine.py, if any)")
    ap.add_argument("--text-file", required=True,
                    help="a long plain-text file to build the prompt from (repeated or truncated to --prompt-tokens tokens)")
    ap.add_argument("--prompt-tokens", type=int, default=31248)
    ap.add_argument("--layers", default="0,17,35", help="comma-separated decoder layer indices to capture")
    ap.add_argument("--kbits", type=int, default=4)
    ap.add_argument("--vbits", type=int, default=4)
    ap.add_argument("--out", required=True, help="output .pt path: a dict {'layer<i>': tensor[R,128] fp32}")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    layers = {int(x) for x in args.layers.split(",")}

    if args.dry_run:
        print(f"[dry-run] would run {args.model} on GPU {args.gpu}, prompt {args.prompt_tokens} tokens, "
              f"capture layers {sorted(layers)} of a K{args.kbits}V{args.vbits} SealKV pool -> {args.out}")
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", str(args.gpu))
    os.environ.setdefault("SEALKV_KBITS", str(args.kbits))
    os.environ.setdefault("SEALKV_VBITS", str(args.vbits))

    import torch
    import sealkv_vllm as sv
    sv.install()
    import sealkv_vllm.backend as B
    from vllm import LLM, SamplingParams
    from benchmarks.qwen3_tasks.workers._engine import resolve_revision

    # Load the pinned snapshot by name: a download by commit hash writes no refs/main.
    rev = resolve_revision(args.model, args.revision)

    if args.kbits != 4 or args.vbits != 4:
        raise SystemExit("dump_layer_rows: only --kbits 4 --vbits 4 is supported (the hooked whole-layer "
                          "_seal44 path is used only when K and V are both 4-bit)")

    SAVE = {}
    KEEP = {li: f"layer{li}" for li in layers}
    # _seal44(self, enc, li, j, xk, xv, cb, s_full). `enc` is sealkv.kernels.encoders, which
    # provides block_mean_residual.
    orig = B.SealKVPool._seal44

    def hook(self, enc, li, j, xk, xv, cb, s_full):
        if li in KEEP and KEEP[li] not in SAVE:
            nb = s_full // 16
            G, D = xk.shape[0], xk.shape[-1]
            base = torch.empty(2, G, nb * 16, D, dtype=torch.float32, device=xk.device)
            u = torch.empty(2, G, nb, D, dtype=torch.uint8, device=xk.device)
            mus = torch.empty(2, G, nb, dtype=torch.bfloat16, device=xk.device)
            enc.block_mean_residual(xk, nb, base[0], u[0], mus[0])
            enc.block_mean_residual(xv, nb, base[1], u[1], mus[1])
            SAVE[KEEP[li]] = base.view(-1, D).cpu()
        return orig(self, enc, li, j, xk, xv, cb, s_full)

    B.SealKVPool._seal44 = hook
    try:
        tok_text = open(args.text_file, encoding="utf-8", errors="ignore").read()
        mml = args.prompt_tokens + 104 + 512 + 64
        llm = LLM(model=args.model, revision=rev, tokenizer_revision=rev,
                  enforce_eager=True, gpu_memory_utilization=0.93, max_model_len=mml,
                  dtype="bfloat16", max_num_seqs=1, enable_prefix_caching=False, enable_chunked_prefill=False,
                  max_num_batched_tokens=mml + 64, kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=math.ceil(mml / 16) + 256)
        tok = llm.get_tokenizer()
        ids = tok.encode(tok_text)
        while len(ids) < args.prompt_tokens:
            ids = ids + ids
        ids = ids[: args.prompt_tokens]
        llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    finally:
        B.SealKVPool._seal44 = orig

    missing = [KEEP[li] for li in sorted(layers) if KEEP[li] not in SAVE]
    if missing:
        print(f"WARNING: no rows captured for {missing}; the prompt likely did not reach a sealed "
              f"block at those layers (the pool only seals once the prompt exceeds its 353-token "
              f"head+tail window by at least one 16-row block) -- try a longer --text-file or "
              f"--prompt-tokens")
    torch.save(SAVE, args.out)
    print("saved", {k: tuple(v.shape) for k, v in SAVE.items()}, "->", args.out)


if __name__ == "__main__":
    main()
