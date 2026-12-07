"""End-to-end proof that the SEALED middle is read AND semantically intact: a needle buried
at 50% depth of a long context, which at this length lands inside the sealed middle
(sink = first 128 tokens, ring = last 256, everything between is trellis-coded).

Why this prompt and not a repeated sentence: with redundant filler, destroying the K codes
only makes attention UNIFORM over a middle whose values are all alike, so the model's answer
barely moves and an ablation looks like a null. Here every filler line is distinct, so
retrieving the needle REQUIRES selective attention into the coded region.

What each arm must show:
  * the needle is answered  -> the sealed middle is read and its content survives the codec
  * logprobs differ from BF16 bit-for-bit -> this is NOT BF16 attention with extra steps
  * with mid_kc randomised, retrieval must BREAK -> the answer really came from the codes

Usage: verify_niah.py --arm {bf16,k4v4,k4v2,k2v2} [--ablate-kc] [--depth 0.5]
      [--model Qwen/Qwen3-8B] [--revision REV]
"""
from __future__ import annotations
import argparse, json, math, os


def main():
    """Everything below runs inside main(), not at import time, so importing this module has no
    side effects. The vLLM engine-core child re-imports the module under the name __mp_main__,
    which is why the guard below accepts both names."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["bf16", "k4v4", "k4v2", "k2v2"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--ablate-kc", action="store_true", help="feed the kernel randomised K codes")
    ap.add_argument("--ablate-vc", action="store_true", help="feed the kernel randomised V codes")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--tokens", type=int, default=15000)
    ap.add_argument("--graphs", action="store_true",
                    help="run with CUDA graphs instead of eager; a replayed graph ignores "
                         "the --ablate patches")
    A = ap.parse_args()

    OWN = A.arm != "bf16"
    # In-process EngineCore: the script reads sealkv_vllm.backend._POOL after generate(), which
    # exists only in the process that ran attention.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if OWN:
        os.environ["SEALKV_KBITS"] = "2" if A.arm == "k2v2" else "4"
        os.environ["SEALKV_VBITS"] = "4" if A.arm == "k4v4" else "2"
        import sealkv_vllm
        sealkv_vllm.install()

    import torch                                                       # noqa: E402
    from vllm import LLM, SamplingParams                               # noqa: E402

    NEEDLE = "The secret access code for the Zurich vault is 74-ALPHA-92."
    QUESTION = ("\n\nQuestion: What is the secret access code for the Zurich vault? "
                "Answer with the code only.\nAnswer:")
    ANSWER_KEY = "74-ALPHA-92"

    CITIES = ["Oslo", "Lima", "Cairo", "Perth", "Dakar", "Kyoto", "Boston", "Vienna",
              "Madras", "Quito", "Bergen", "Tunis", "Mumbai", "Ankara", "Lisbon"]
    GOODS = ["bearings", "resistors", "pigments", "alloys", "gaskets", "ceramics",
             "polymers", "filaments", "adhesives", "capacitors", "membranes", "abrasives"]


    def filler_lines(n):
        """Distinct lines: retrieving the needle requires selective attention, not averaging."""
        out = []
        for i in range(n):
            c = CITIES[i % len(CITIES)]
            g = GOODS[(i * 7) % len(GOODS)]
            out.append(f"Record {i:05d}: the {c} depot shipped {1000 + (i * 37) % 8000} "
                       f"crates of {g} on day {1 + (i * 13) % 365} of the fiscal year.")
        return out


    mml = A.tokens + 512
    kw = dict(model=A.model, enforce_eager=not A.graphs, gpu_memory_utilization=0.93,
              max_model_len=mml, dtype="bfloat16", max_num_seqs=1,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=mml + 64,
              **({"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                         "cudagraph_capture_sizes": [1, 2]}} if A.graphs else {}))
    if A.revision:
        kw["revision"] = A.revision
    if OWN:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=math.ceil(mml / 16) * 2 + 256)
    llm = LLM(**kw)
    tok = llm.get_tokenizer()

    lines = filler_lines(4000)
    # grow the filler until the prompt is the requested length, needle at `depth`
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi) // 2
        body = "\n".join(lines[:mid])
        if len(tok.encode(body)) < A.tokens:
            lo = mid + 1
        else:
            hi = mid
    use = lines[:lo]
    cut = int(len(use) * A.depth)
    prompt = "\n".join(use[:cut] + [NEEDLE] + use[cut:]) + QUESTION
    n_tok = len(tok.encode(prompt))
    needle_tok = len(tok.encode("\n".join(use[:cut])))

    if OWN and (A.ablate_kc or A.ablate_vc):
        # feed the fused kernel randomised codes: the store is untouched, only what the kernel
        # is handed changes, so this isolates "does the answer come from the codes".
        import sealkv_vllm.backend as _B
        _orig = _B._DECODE
        _R = {}

        def rnd_like(t):
            k = (tuple(t.shape), t.dtype)
            if k not in _R:
                g = torch.Generator(device=t.device).manual_seed(3)
                _R[k] = torch.randint(-2**31, 2**31 - 1, t.shape, dtype=torch.int32,
                                      device=t.device, generator=g)
            return _R[k]

        def patched(*args, **kw_):
            args = list(args)
            if A.ablate_kc:
                args[3] = rnd_like(args[3])
            if A.ablate_vc:
                args[5] = rnd_like(args[5])
            return _orig(*args, **kw_)

        _B._DECODE = patched

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=24, ignore_eos=True, logprobs=0)
    out = llm.generate([prompt], sp, use_tqdm=False)[0].outputs[0]
    text = out.text
    ids = list(out.token_ids)
    lps = []
    for step, d in enumerate(out.logprobs or []):
        t = ids[step]
        lps.append(float(d[t].logprob) if t in d else float("nan"))

    res = {"arm": A.arm, "model": A.model, "graphs": bool(A.graphs), "ablate_kc": A.ablate_kc,
           "ablate_vc": A.ablate_vc, "prompt_tokens": n_tok, "needle_at_token": needle_tok,
           "depth": A.depth, "answer_text": text.strip()[:120], "needle_found": ANSWER_KEY in text,
           "token_ids": ids, "logprobs": lps}
    if OWN:
        import sealkv_vllm.backend as _B
        pool = list(_B._POOL.values())[0]
        res["L"] = pool.b["L"][:1].tolist()
        res["sealed_rows"] = pool.b["s"][:1].tolist()
        res["needle_in_sealed_middle"] = bool(
            _B.HEAD_TOK <= needle_tok < pool.b["s"][0].item() + _B.HEAD_TOK)
        res["decode_calls"] = _B._CALLS[0]
    print("NIAH " + json.dumps(res))


if __name__ in ("__main__", "__mp_main__"):
    main()
