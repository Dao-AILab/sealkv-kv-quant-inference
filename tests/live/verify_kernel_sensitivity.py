"""Direct sensitivity test of the fused kernel to each of its inputs, measured on the live server
state after a real generation.

An end-to-end ablation through the model can be confounded. If the prompt is redundant (e.g.
one sentence repeated), destroying the K codes only makes attention uniform over a middle whose
values are all alike, so the model's output barely moves. That looks like "the kernel ignores K".
This test avoids the confound by calling the kernel directly: hold q and every other input fixed,
perturb ONE input, and measure how far the kernel's output moves. A tensor the kernel does not
read gives exactly 0.

Perturbations are random codes rather than zeros. Zeroed trellis codes decode to one constant
codebook entry, which is a degenerate perturbation. Random codes give K/V of the right magnitude
and the wrong content.

Usage: verify_kernel_sensitivity.py --arm {k4v4,k4v2,k2v2} [--n 2] [--prompt-tok 15768]
      [--model Qwen/Qwen3-8B] [--revision REV]
"""
from __future__ import annotations
import argparse, json, math, os


def main():
    """Everything below runs inside main(), not at import time, so importing this module has no
    side effects. The vLLM engine-core child re-imports the module under the name __mp_main__,
    which is why the guard below accepts both names."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["k4v4", "k4v2", "k2v2"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--prompt-tok", type=int, default=15768)
    A = ap.parse_args()

    os.environ["SEALKV_KBITS"] = "2" if A.arm == "k2v2" else "4"
    os.environ["SEALKV_VBITS"] = "4" if A.arm == "k4v4" else "2"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # in-process EngineCore, so _POOL is readable
    import sealkv_vllm                                                 # noqa: E402
    sealkv_vllm.install()
    import sealkv_vllm.backend as _B                                   # noqa: E402

    import torch                                                       # noqa: E402
    from vllm import LLM, SamplingParams                               # noqa: E402

    SENT = ("The transformer architecture processes tokens through stacked attention "
            "and feed-forward layers, and the key-value cache stores past keys and "
            "values so each new token attends to the full history without recomputation. ")

    N = A.n
    mml = A.prompt_tok + 160
    kw = dict(model=A.model, enforce_eager=True, gpu_memory_utilization=0.93,
              max_model_len=mml, dtype="bfloat16", max_num_seqs=N,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=mml + 64, attention_backend="CUSTOM",
              kv_cache_dtype="sealkv", num_gpu_blocks_override=N * math.ceil(mml / 16) + 256)
    if A.revision:
        kw["revision"] = A.revision
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    prompt = (SENT * max(1, A.prompt_tok // len(tok.encode(SENT)))).strip()
    llm.generate([prompt] * N, SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
                 use_tqdm=False)

    pool = list(_B._POOL.values())[0]
    b = pool.b
    li = 0                                    # layer 0's stores
    dev = b["L"].device
    nkh, D, Hq = pool.nkh, pool.D, pool.Hq
    G = Hq // nkh
    L = b["L"][:N].tolist()
    print(f"arm={A.arm} model={A.model} L={L} sealed={b['s'][:N].tolist()} nkh={nkh} Hq={Hq} SM={pool.SM}")

    # the kernel's own workspace, exactly as SealKVStore.attend builds it
    cfg = _B._K.DEFAULT_CFG
    op, lse, ptab = _B._K.alloc_workspace(N, nkh, G, cfg, dev)
    out = torch.empty(N, Hq, D, dtype=torch.bfloat16, device=dev)
    gen = torch.Generator(device=dev).manual_seed(7)
    q = (torch.randn(N, Hq, D, generator=gen, device=dev) * 0.3).to(torch.bfloat16)
    slots = torch.arange(N, dtype=torch.int32, device=dev)
    cb = _B._codebook(dev)
    sm = float(D) ** -0.5

    ARGS = ["sink_k", "sink_v", "mid_kc", "mid_ks", "mid_vc", "mid_vs",
            "ring_k", "ring_v", "mid_mean"]


    def call(**override):
        a = {k: b[k][li] for k in ARGS}
        a.update(override)
        o = torch.empty_like(out)
        _B._DECODE(q, a["sink_k"], a["sink_v"], a["mid_kc"], a["mid_ks"],
                  a["mid_vc"], a["mid_vs"], a["ring_k"], a["ring_v"],
                  a["mid_mean"], cb, sm_scale=sm, balanced=True, out=o, cfg=cfg,
                  seqlen=pool.SM + _B.HEAD_TOK + _B.TAIL_TOK, seq_lens=b["L"],
                  op=op, lse=lse, ptab=ptab, slot_map=slots)
        return o.float()


    def rel(x, y):
        return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


    ref = call()
    ref2 = call()
    print(f"\ndeterminism (same inputs twice): rel diff {rel(ref2, ref):.3e}   (must be 0)")

    res = {"arm": A.arm, "model": A.model, "determinism": rel(ref2, ref), "sensitivity": {}}
    print(f"\n{'perturbed input':14s} {'rel output change':>18s}   verdict")
    for name in ARGS:
        t = b[name][li]
        if t.dtype == torch.int32:                       # codes / mean records -> random codes
            pert = torch.randint(-2**31, 2**31 - 1, t.shape, dtype=torch.int32,
                                 device=dev, generator=gen)
            if name == "mid_mean":
                # words 0..31 are the INT4 nibbles (any bit pattern is legal); word 32 packs the
                # two bf16 block-mean scales and 33..35 are zero pad. Randomising word 32 would
                # produce inf/NaN scales, so perturb only the nibbles -- a legal record whose
                # means are wrong, which is what we want to test.
                pert = t.clone()
                pert[..., :32] = torch.randint(-2**31, 2**31 - 1, pert[..., :32].shape,
                                               dtype=torch.int32, device=dev, generator=gen)
        else:                                            # bf16 scales / dense sink+ring
            pert = (torch.randn(t.shape, generator=gen, device=dev) * 0.3).to(t.dtype)
            if name in ("mid_ks", "mid_vs"):
                pert = pert.abs() + 0.05                 # scales are positive
        o = call(**{name: pert})
        r = rel(o, ref)
        same = torch.equal(o, ref)
        verdict = ("*** NOT READ -- output bit-identical, kernel ignores this input ***" if same
                   else f"READ (finite={bool(torch.isfinite(o).all())})")
        res["sensitivity"][name] = {"rel": r, "bit_identical": same}
        print(f"{name:14s} {r:18.6f}   {verdict}")

    print("\nSENSITIVITY " + json.dumps(res))


if __name__ in ("__main__", "__mp_main__"):
    main()
