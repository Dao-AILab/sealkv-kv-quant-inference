#!/usr/bin/env python3
"""NIAH (RULER ``niah_multikey_2``) worker: one run of 100 samples at 32,768 tokens, raw completion
(no chat template), greedy, 128 tokens.

RULER's ``niah_multikey_2`` uses the "needle" haystack type (a template sentence repeated with fresh
random keys/values, not the essay haystack), so this worker needs no essay data and no NLTK sentence
tokenizer -- only ``benchmarks/ruler/{niah_utils,common_utils,prepare_niah}.py``.

Pass the same ``--data-seed`` to every arm to score the same samples. Without it, each arm draws its own
needles from the unseeded global RNG.
"""
from __future__ import annotations

import argparse
import random
import time

from benchmarks.qwen3_tasks.workers import _engine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(_engine.ARM_SPECS), help="human-readable arm name")
    ap.add_argument("--kv", default=None, help="expert use: a raw sealkv:k{K}v{V}[,...] spec, overrides --arm")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="override the pinned snapshot revision for --model (default: the known pin in workers/_engine.py, if any)")
    ap.add_argument("--data-root", default="outputs/data")
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--num-samples", type=int, default=100)
    ap.add_argument("--max-gen-toks", type=int, default=128)
    ap.add_argument("--data-seed", type=int, default=None,
                    help="seed Python's and numpy's RNG before RULER data generation; give every arm the same "
                         "value to score the same samples (default: unseeded)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.92)
    ap.add_argument("--engine", choices=_engine.ENGINES, default="plugin",
                    help="hf: the sealkv_hf simulated quantizer (any bit width); plugin: the served "
                         "sealkv_vllm plugin with fused kernels and CUDA graphs")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="concurrent requests (plugin engine: also sizes the plugin's slot pool; default 32)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    _engine.setup_environment()
    spec = args.kv if args.kv else _engine.resolve_arm(args.arm or "bf16")
    max_model_len = args.seq_len + args.max_gen_toks + 64
    _engine.install_arm(spec, max_model_len, args.engine)

    if args.data_seed is not None and args.data_seed >= 0:
        random.seed(args.data_seed)
        try:
            import numpy as np

            np.random.seed(args.data_seed)
        except ImportError:
            pass
        print(f"[niah] data-seed={args.data_seed}", flush=True)
    else:
        print("[niah] no data-seed", flush=True)

    import os as _os

    _os.environ.setdefault("SEALKV_DATA_ROOT", args.data_root)  # only used if an essay-haystack task runs
    from benchmarks.ruler.niah_utils import niah_multikey_2

    # `benchmarks.ruler.common_utils.get_tokenizer` calls `AutoTokenizer.from_pretrained` with no
    # `revision`, which fails under `HF_HUB_OFFLINE=1` because the cache holds only the pinned snapshot
    # (see `_engine.MODEL_REVISIONS`). Pin the revision for this one call by wrapping
    # `AutoTokenizer.from_pretrained`, then restore it.
    _niah_rev = _engine.resolve_revision(args.model, args.revision)
    if _niah_rev:
        import transformers

        _orig_from_pretrained = transformers.AutoTokenizer.from_pretrained

        def _patched_from_pretrained(*fargs, **fkwargs):
            fkwargs.setdefault("revision", _niah_rev)
            return _orig_from_pretrained(*fargs, **fkwargs)

        transformers.AutoTokenizer.from_pretrained = _patched_from_pretrained
        try:
            ds_dict = niah_multikey_2(max_seq_lengths=[args.seq_len], tokenizer=args.model,
                                      pretrained=args.model, num_samples=args.num_samples)
        finally:
            transformers.AutoTokenizer.from_pretrained = _orig_from_pretrained
    else:
        ds_dict = niah_multikey_2(max_seq_lengths=[args.seq_len], tokenizer=args.model, pretrained=args.model,
                                  num_samples=args.num_samples)
    samples = list(ds_dict["test"])
    if args.num_samples and len(samples) > args.num_samples:
        samples = samples[: args.num_samples]
    print(f"[niah] generated {len(samples)} samples @ {args.seq_len} tokens", flush=True)

    done = set()
    import json
    import os

    if os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(int(json.loads(line)["doc_id"]))
                    except Exception:
                        pass
    remaining = [s for s in samples if s["index"] not in done]
    print(f"[niah] {len(done)} done, {len(remaining)} remaining", flush=True)
    if not remaining:
        print("nothing to do", flush=True)
        return

    llm = _engine.build_llm(args.model, max_model_len, args.gpu_mem_util, revision=args.revision,
                             max_num_seqs=args.max_num_seqs, engine=args.engine, spec=spec)
    _engine.assert_engine_safe(llm, spec, args.engine)

    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_gen_toks)
    prompts = [s["input"] + " " + s["gen_prefix"] for s in remaining]
    t0 = time.time()
    outs = llm.generate(prompts, sampling_params=sp, use_tqdm=False)  # raw completion, no chat template
    wall = time.time() - t0
    print(f"[niah] batch wall {wall:.1f}s over {len(remaining)} samples", flush=True)

    _engine.fire_check(spec, args.engine)

    from benchmarks.ruler.common_utils import postprocess_pred, string_match_all

    records = []
    for sample, out in zip(remaining, outs):
        response = out.outputs[0].text
        pred = postprocess_pred([response])
        score = string_match_all(pred, [sample["outputs"]])
        records.append({
            "doc_id": sample["index"], "task": "niah_multikey_2", "seq_len": args.seq_len,
            "input_len_tok": sample["length"], "outputs": sample["outputs"], "response": response,
            "pred_clean": pred[0] if pred else "", "score": score,
            "n_gen_tokens": len(out.outputs[0].token_ids), "model": args.model, "arm": args.arm, "engine": args.engine,
        })
    _engine.append_records(args.output, records)
    acc = 100.0 * sum(r["score"] for r in records) / max(len(records), 1)
    print(f"[niah] this batch: string_match_all = {acc:.2f}% over {len(records)} samples", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
