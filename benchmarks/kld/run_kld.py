#!/usr/bin/env python3
"""Run one preset of the WikiText-2 KL-divergence harness against a live model, writing one JSON per arm.

Each arm's JSON reports mean KL, perplexity and same-top-1 agreement against the BF16 reference.

Examples:
  # Smoke test: 2 chunks, the first arm of a preset, on a small model.
  python benchmarks/kld/run_kld.py --preset widths --model Qwen/Qwen3-0.6B \\
      --n-chunks 2 --first-only --wikitext /path/to/wiki.test.raw --out /tmp/kld_smoke

  # Full width sweep on Qwen3-8B (one H100, about 25 minutes per arm).
  python benchmarks/kld/run_kld.py --preset widths --model Qwen/Qwen3-8B \\
      --wikitext /path/to/wiki.test.raw --out outputs/kld --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import arms as arms_mod          # noqa: E402
import harness as H              # noqa: E402


def _wikitext_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    # Fall back to the default data root that fetch_wikitext2.py writes to.
    for cand in (
        os.environ.get("SEALKV_DATA_ROOT", ""),
        os.path.expanduser("~/.cache/sealkv/data"),
    ):
        if not cand:
            continue
        p = os.path.join(cand, "wikitext2", "wiki.test.raw")
        if os.path.isfile(p):
            return p
    raise SystemExit(
        "run_kld.py: no --wikitext given and no cached copy found under $SEALKV_DATA_ROOT or "
        "~/.cache/sealkv/data/wikitext2/wiki.test.raw; run benchmarks/kld/fetch_wikitext2.py "
        "first or pass --wikitext PATH directly (see benchmarks/kld/datasets.json)")


def run_arm(model, tokenizer, chunks, arm, first: int, ref_cache: dict, log=print) -> dict:
    t0 = time.time()
    quant_block_fn, rotation = arm.instantiate()
    stats = H.KLDStats()
    for i, c in enumerate(chunks):
        if i not in ref_cache:
            ref_cache[i] = H.chunk_logprobs_streamed(model, c, first).cpu()
        logp_ref = ref_cache[i].to(model.device)
        with H.install_swbms_streaming(model, arms_mod.HEAD_DIM, quant_block_fn, rotation,
                                       window=arms_mod.WINDOW, block_size=arms_mod.BLOCK,
                                       sink=arms_mod.SINK):
            logp_q = H.chunk_logprobs_streamed(model, c, first)
        targets = c[first + 1:].to(model.device)
        stats.update(logp_ref, logp_q, targets)
        del logp_q, targets
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (i + 1) % 4 == 0 or i == len(chunks) - 1:
            log(f"[{arm.name}] {i + 1}/{len(chunks)} mean_kld={np.mean(stats.kld):.6f} "
                f"({time.time() - t0:.0f}s)")
    result = stats.report()
    result["config"] = {"name": arm.name, "preset": arm.preset, "eff_bits": round(arm.bits, 4),
                        "note": arm.note, "window": arms_mod.WINDOW, "block_size": arms_mod.BLOCK,
                        "piece": H.PIECE, "sink": arms_mod.SINK, "n_chunks": len(chunks)}
    result["timing_seconds"] = time.time() - t0
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 2)[-1])
    ap.add_argument("--preset", required=True, choices=sorted(arms_mod.PRESETS),
                   help="which arm group to run (see the module docstring of arms.py)")
    ap.add_argument("--arms", default=None,
                   help="comma-separated arm names to run (default: every arm in --preset)")
    ap.add_argument("--first-only", action="store_true",
                   help="run only the first arm of the preset (smoke test)")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--wikitext", default=None, metavar="PATH",
                   help="path to wiki.test.raw (default: look under $SEALKV_DATA_ROOT or "
                        "~/.cache/sealkv/data; see datasets.json)")
    ap.add_argument("--n-ctx", type=int, default=H.N_CTX)
    ap.add_argument("--n-chunks", type=int, default=H.N_CHUNKS)
    ap.add_argument("--out", default="outputs/kld", metavar="DIR")
    ap.add_argument("--gpu", type=int, default=None, help="sets CUDA_VISIBLE_DEVICES")
    ap.add_argument("--force", action="store_true", help="re-run an arm even if its JSON exists")
    a = ap.parse_args(argv)

    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    wikitext = _wikitext_path(a.wikitext)
    arm_list = arms_mod.arms_for(a.preset)
    if a.arms:
        wanted = set(a.arms.split(","))
        arm_list = [x for x in arm_list if x.name in wanted]
        missing = wanted - {x.name for x in arm_list}
        if missing:
            ap.error(f"unknown arm name(s) for preset {a.preset!r}: {sorted(missing)}")
    if a.first_only:
        arm_list = arm_list[:1]
    if not arm_list:
        ap.error("nothing to run: --arms selected 0 arms")

    os.makedirs(a.out, exist_ok=True)
    todo = [x for x in arm_list if a.force or not os.path.exists(os.path.join(a.out, f"{x.name}.json"))]
    if not todo:
        print(f"run_kld.py: every arm of preset {a.preset!r} already has a JSON under {a.out}; "
              f"pass --force to re-run")
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"run_kld.py: preset={a.preset} arms={[x.name for x in todo]} model={a.model} "
          f"n_ctx={a.n_ctx} n_chunks={a.n_chunks}")
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        attn_implementation="sdpa").to(device)
    model.eval()

    chunks = H.load_wikitext2_tokens(tokenizer, wikitext, a.n_ctx, a.n_chunks)
    first, last, n_scored = H.scored_positions(a.n_ctx)
    print(f"run_kld.py: {len(chunks)} chunk(s) x {a.n_ctx} tokens, scored positions "
          f"[{first}, {last}] = {n_scored} targets/chunk, {n_scored * len(chunks)} total")

    ref_cache: dict = {}
    for arm in todo:
        result = run_arm(model, tokenizer, chunks, arm, first, ref_cache)
        out_path = os.path.join(a.out, f"{arm.name}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"run_kld.py: DONE {arm.name}: mean_kld={result['mean_kld']:.6f} "
              f"same_top1={result['same_top1_pct']:.2f}% -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
