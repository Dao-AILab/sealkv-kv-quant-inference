"""Adversarial verification that the SealKV vLLM integration is REAL -- i.e. that the served
model actually reads a quantised KV cache through the fused kernel, and is not silently
running BF16 attention with extra steps.

One process = one arm. Writes a JSON line "VERIFY {...}".

The tests, and what each would show if the integration were a sham:

  T1 kernel-is-called   the plugin's decode counter and its CUDA-graph-capture counter.
                        A sham that never entered the SealKV forward would show 0.
  T2 store-accounting   every tensor the plugin allocates, with bytes, compared against the
                        analytic coded footprint (141 / 109 / 77 B per token per head) AND
                        against what a BF16 cache for the same context would cost. A sham
                        that kept a full BF16 pool would show the BF16 number.
  T3 sealed-fraction    the runtime L and sealed-row counters: at a long context, most tokens
                        must be in the SEALED middle, not in the dense sink/ring. A sham that
                        left everything dense would show a tiny sealed fraction.
  T4 ablations          re-run the SAME prompt with the fused kernel fed a ZEROED copy of
                        (a) the K codes, (b) the V codes, (c) the mean records, (d) the dense
                        ring, (e) the dense sink. Each must change the output. If zeroing the
                        K codes changes NOTHING, the model is not reading them -- that is the
                        scandal case. Ablations are eager-only: a replayed CUDA graph ignores a
                        Python monkeypatch, which would make a tampered tensor look inert.
  T5 restore            after the ablations, the un-tampered run must reproduce the original
                        token ids EXACTLY, so the T4 deltas are attributable to the tampering
                        and not to nondeterminism.
  T6 logprob-identity   greedy token ids AND per-token logprobs are recorded so the caller can
                        compare arms. Two different attention implementations essentially
                        never agree to the last bit over hundreds of floats; if SealKV's
                        logprobs are bit-identical to BF16's, it IS BF16.

Usage: verify_sealkv_live.py --arm {bf16,k4v4,k4v2,k2v2} [--n 4] [--gen 48]
      [--model Qwen/Qwen3-8B] [--revision REV] [--legacy-mode]
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time


def main():
    """Everything below runs inside main(), not at import time, so importing this module has no
    side effects. The vLLM engine-core child re-imports the module under the name __mp_main__,
    which is why the guard below accepts both names."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["bf16", "k4v4", "k4v2", "k2v2"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--prompt-tok", type=int, default=15768)
    ap.add_argument("--legacy-mode", action="store_true",
                    help="SEALKV_LEGACY_MODE=1: restore the production-tree paths before the "
                         "plugin installs")
    ap.add_argument("--eager", action="store_true",
                    help="force eager decode so every step re-enters the Python forward -- "
                         "REQUIRED for the ablations: a replayed CUDA graph ignores a Python "
                         "monkeypatch, which makes a tampered tensor look like it has no effect")
    A = ap.parse_args()

    OWN = A.arm != "bf16"
    # In-process EngineCore: the script reads sealkv_vllm.backend._POOL after generate(), which
    # exists only in the process that ran attention.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if A.legacy_mode:
        os.environ["SEALKV_LEGACY_MODE"] = "1"
    if OWN:
        os.environ["SEALKV_KBITS"] = "2" if A.arm == "k2v2" else "4"
        os.environ["SEALKV_VBITS"] = "4" if A.arm == "k4v4" else "2"
        import sealkv_vllm
        _resolved = sealkv_vllm.install()

    import torch                                                       # noqa: E402
    from vllm import LLM, SamplingParams                               # noqa: E402

    SENT = ("The transformer architecture processes tokens through stacked attention "
            "and feed-forward layers, and the key-value cache stores past keys and "
            "values so each new token attends to the full history without recomputation. ")
    D = 128           # kernel constraint (head_size); layer/head counts come from the live pool


    def smi():
        try:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            if vis:
                cmd = cmd[:1] + ["-i", vis] + cmd[1:]
            return int(subprocess.run(cmd, capture_output=True, text=True).stdout.split()[0])
        except Exception:
            return -1


    N, GEN = A.n, A.gen
    mml = A.prompt_tok + GEN + 128
    need_blocks = N * math.ceil(mml / 16)
    kw = dict(model=A.model, enforce_eager=A.eager,
              gpu_memory_utilization=float(os.environ.get("SW_UTIL", "0.93")),
              max_model_len=mml, dtype="bfloat16", max_num_seqs=N,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=mml + 64,
              **({} if A.eager else
                 {"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                         "cudagraph_capture_sizes": sorted({1, 2, 4, 8, N})}}))
    if A.revision:
        kw["revision"] = A.revision
    if OWN:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=need_blocks + 256)

    llm = LLM(**kw)
    mem_after_init = smi()
    tok = llm.get_tokenizer()
    prompt = (SENT * max(1, A.prompt_tok // len(tok.encode(SENT)))).strip()
    n_prompt = len(tok.encode(prompt))
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=GEN, ignore_eos=True, logprobs=0)


    def run(tag):
        t0 = time.perf_counter()
        outs = llm.generate([prompt] * N, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        ids, lps = [], []
        for o in outs:
            c = o.outputs[0]
            ids.append(list(c.token_ids))
            # logprob of each CHOSEN token: a float that depends on the whole attention path
            lp = []
            for step, d in enumerate(c.logprobs or []):
                t = c.token_ids[step]
                lp.append(float(d[t].logprob) if t in d else float("nan"))
            lps.append(lp)
        return dict(tag=tag, ids=ids, logprobs=lps, text=outs[0].outputs[0].text[:160],
                    wall_s=dt, ms_per_step=1000.0 * dt / GEN)


    res = {"arm": A.arm, "model": A.model, "eager": bool(A.eager), "legacy_mode": bool(A.legacy_mode),
           "n": N, "gen": GEN, "prompt_tokens": n_prompt, "mem_after_init_MiB": mem_after_init}
    if OWN:
        res["resolved_mode"] = _resolved

    # ---------------------------------------------------------------- baseline generation
    base = run("base")
    res["base"] = {k: base[k] for k in ("text", "wall_s", "ms_per_step")}
    res["mem_peak_MiB"] = smi()

    # ---------------------------------------------------------------- T1/T2/T3 (SealKV only)
    if OWN:
        import sealkv_vllm.backend as _B
        pool = list(_B._POOL.values())[0]
        b = pool.b
        LAYERS, HKV = pool.nL, pool.nkh
        # T1 -- the fused decode path really ran, and ran inside CUDA graphs
        res["T1_decode_forward_calls"] = _B._CALLS[0]
        res["T1_calls_during_graph_capture"] = _B._CALLS[1]
        res["T1_expected_calls_ge"] = LAYERS * GEN
        # T2 -- every allocation the plugin owns
        store = {}
        for k, v in b.items():
            if torch.is_tensor(v):
                store[k] = {"shape": list(v.shape), "dtype": str(v.dtype),
                            "MiB": v.numel() * v.element_size() / 2**20}
        res["T2_store"] = store
        res["T2_store_total_MiB"] = sum(x["MiB"] for x in store.values())
        nslot, SM = pool.nslot, pool.SM
        slot_b = _B.SLOT_B
        coded = LAYERS * nslot * pool.nkh * (SM * slot_b + (_B.HEAD_TOK + _B.TAIL_TOK) * D * 2 * 2)
        res["T2_analytic_coded_MiB"] = coded / 2**20
        res["T2_slot_bytes_per_token_head"] = slot_b
        # what a dense bf16 cache for the same slots+context would have cost
        res["T2_bf16_equivalent_MiB"] = (
            LAYERS * nslot * pool.nkh * (SM + _B.HEAD_TOK + _B.TAIL_TOK) * D * 2 * 2) / 2**20
        # vLLM's own paged pool (should be bookkeeping only when SEALKV_POOL_BYTES_PER_TOK=1)
        try:
            from sealkv_vllm import spec as _S
            res["T2_declared_page_bytes_per_tok"] = _S._DECL or _S.SLOT_B
        except Exception as e:
            res["T2_declared_page_bytes_per_tok"] = f"unavailable: {e}"
        # T3 -- how much of the context is actually SEALED
        L = b["L"][: pool.N].tolist()
        s = b["s"][: pool.N].tolist()
        res["T3_L_per_slot"] = L
        res["T3_sealed_rows_per_slot"] = s
        res["T3_sealed_fraction"] = [round(si / li, 4) if li else 0.0 for si, li in zip(s, L)]

        # ------------------------------------------------------------ T4 ablations
        _orig = _B._DECODE
        _ZERO = {}

        def zero_like(t):
            k = (tuple(t.shape), t.dtype)
            if k not in _ZERO:
                _ZERO[k] = torch.zeros_like(t)
            return _ZERO[k]

        def patched(idx):
            def f(*args, **kw_):
                args = list(args)
                for i in idx:
                    args[i] = zero_like(args[i])
                return _orig(*args, **kw_)
            return f

        # positional order: 0 q, 1 sink_k, 2 sink_v, 3 mid_kc, 4 mid_ks, 5 mid_vc,
        #                   6 mid_vs, 7 ring_k, 8 ring_v, 9 mid_mean, 10 codebook
        ABL = {"zero_K_codes": [3], "zero_V_codes": [5], "zero_mean_records": [9],
               "zero_ring": [7, 8], "zero_sink": [1, 2]}
        res["T4"] = {}
        for name, idx in ABL.items():
            _B._DECODE = patched(idx)
            try:
                r = run(name)
                same = [a == bb for a, bb in zip(r["ids"], base["ids"])]
                first_div = []
                for a, bb in zip(r["ids"], base["ids"]):
                    d = next((i for i, (x, y) in enumerate(zip(a, bb)) if x != y), None)
                    first_div.append(d)
                res["T4"][name] = {"identical_sequences": sum(same), "of": N,
                                   "first_divergence_step": first_div,
                                   "text": r["text"][:110]}
            finally:
                _B._DECODE = _orig
            _ZERO.clear()
            torch.cuda.empty_cache()

        # ------------------------------------------------------------ T5 restore
        again = run("restore")
        res["T5_restore_identical"] = sum(a == bb for a, bb in zip(again["ids"], base["ids"]))
        res["T5_of"] = N

    # ---------------------------------------------------------------- T6 payload for cross-arm
    res["T6_token_ids"] = base["ids"]
    res["T6_logprobs"] = base["logprobs"]
    print("VERIFY " + json.dumps(res))


if __name__ in ("__main__", "__mp_main__"):
    main()
