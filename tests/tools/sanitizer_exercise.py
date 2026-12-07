"""Small, self-contained exercise of every SealKV device kernel, for compute-sanitizer.

Runs the fused decode kernel (both schedules, both block sizes, with and without a slot
map, ragged/short/long contexts, a zero-length row), the balanced-mode merge kernel, and
the Triton glue (rot_qkv with sink writes, bump_L, seal_mean, rot_rows) plus one full
decode step through SealKVPool. No model, no cuBLAS: everything the sanitizer sees is ours.
Width from SEALKV_KBITS/SEALKV_VBITS (default K4V4).

  compute-sanitizer --tool memcheck   python -m tests.tools.sanitizer_exercise
  compute-sanitizer --tool initcheck  python -m tests.tools.sanitizer_exercise
  compute-sanitizer --tool synccheck  python -m tests.tools.sanitizer_exercise
  compute-sanitizer --tool racecheck  python -m tests.tools.sanitizer_exercise --tiny

``scripts/run_sanitizer.sh`` drives this file with each tool in turn.
"""
import argparse

import torch

from sealkv_vllm import backend as B
from sealkv_vllm.backend import SealKVPool, HEAD_TOK, TAIL_TOK

if B.VBITS == 4:
    from sealkv.kernels.k4v4 import pack_sealkv_middle
elif B.KBITS == 4:
    from sealkv.kernels.k4v2 import pack_sealkv_middle_v2 as pack_sealkv_middle
else:
    from sealkv.kernels.k2v2 import pack_sealkv_middle_k2v2 as pack_sealkv_middle

sealkv_decode = B._DECODE

DEV = torch.device("cuda")


def stores(B_, Hkv, SM_alloc, seed=0):
    g = torch.Generator("cpu").manual_seed(seed)
    rn = lambda *sh, sc=1.0: (torch.randn(*sh, generator=g) * sc).to(torch.bfloat16).to(DEV)
    kmid, vmid = rn(B_, Hkv, SM_alloc, 128, sc=0.4), rn(B_, Hkv, SM_alloc, 128, sc=0.4)
    a = pack_sealkv_middle(kmid, vmid, B._codebook(DEV))
    a.update(kh=rn(B_, Hkv, HEAD_TOK, 128), vh=rn(B_, Hkv, HEAD_TOK, 128),
             kt=rn(B_, Hkv, TAIL_TOK, 128), vt=rn(B_, Hkv, TAIL_TOK, 128))
    return a


def main():
    """Argument parsing lives here (not at module level) so importing this module (a hygiene
    check, ``pkgutil.walk_packages``) has no side effects and does not read ``sys.argv``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true",
                    help="much smaller shapes (needed for racecheck, far slower than the other tools)")
    TINY = ap.parse_args().tiny
    torch.manual_seed(0)
    Hkv, Hq = (2, 8) if TINY else (8, 32)
    SM_alloc = 128 if TINY else 512
    lens = [416] if TINY else [1, 129, 384, 415, 640, 0]
    B_ = 1 if TINY else len(lens)
    cfgs = [(32, 2, 12)] if TINY else [(32, 2, 12), (16, 3, 12), (32, 3, 8)]
    a = stores(B_ + 2, Hkv, SM_alloc, seed=1)             # 2 spare slots for the slot map
    q = torch.randn(B_, Hq, 128, device=DEV).to(torch.bfloat16)
    if TINY:
        lens = [416]
    seq_ident = torch.tensor(lens[:B_], dtype=torch.int32, device=DEV)
    ident = {k: v[:B_].contiguous() for k, v in a.items()}
    slots = torch.tensor(list(range(B_ - 1, -1, -1)), dtype=torch.int32, device=DEV)
    seq_slot = torch.zeros(B_ + 2, dtype=torch.int32, device=DEV)
    seq_slot[slots.long()] = seq_ident
    print(f"[sanitizer] K{B.KBITS}V{B.VBITS} Hkv={Hkv} Hq={Hq} SM_alloc={SM_alloc} "
         f"lens={lens[:B_]} cfgs={cfgs}", flush=True)
    for cfg in cfgs:
        for bal in (True, False):
            sealkv_decode(q, ident["kh"], ident["vh"], ident["kc"], ident["ks"], ident["vc"],
                          ident["vs"], ident["kt"], ident["vt"], ident["mean"], B._codebook(DEV),
                          balanced=bal, cfg=cfg, seqlen=SM_alloc + HEAD_TOK + TAIL_TOK,
                          seq_lens=seq_ident)             # identity slots
            sealkv_decode(q, a["kh"], a["vh"], a["kc"], a["ks"], a["vc"], a["vs"], a["kt"],
                          a["vt"], a["mean"], B._codebook(DEV), balanced=bal, cfg=cfg,
                          seqlen=SM_alloc + HEAD_TOK + TAIL_TOK, seq_lens=seq_slot,
                          slot_map=slots)                 # permuted slots + unused slots
    torch.cuda.synchronize()
    print("[sanitizer] fused kernel + merge done", flush=True)

    # ---- Triton glue + one full decode step through the pool
    nL, N, maxL = (1, 1, 512) if TINY else (2, 3, 1024)
    pool = SealKVPool(nL, N, maxL, Hkv, 128, Hq, DEV)
    pool.init_lut(256)
    cb = B._codebook(DEV)
    st0 = pool.layers[0]
    for stx in pool.layers:
        stx.cfg = (32, 2, 12)
        stx.op, stx.lse, stx.ptab, stx.obuf, stx.qbuf = B._scratch(DEV, N, Hkv, Hq, 128, stx.cfg)
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale, impl._st = 128 ** -0.5, None
    k = torch.randn(Hkv, maxL - 8, 128, device=DEV).to(torch.bfloat16)
    v = torch.randn_like(k)
    L0s = [100] if TINY else [1, 200, 500]
    for j, L0 in enumerate(L0s[:N]):
        st0.prefill_store(j, B.rotate_bf16(k[:, :L0]), B.rotate_bf16(v[:, :L0]), cb)
        for stx in pool.layers[1:]:
            stx.prefill_store(j, B.rotate_bf16(k[:, :L0]), B.rotate_bf16(v[:, :L0]), cb)
    out = torch.zeros(N, Hq, 128, dtype=torch.bfloat16, device=DEV)
    sl = torch.cat([pool.ident[:N - 1], torch.tensor([pool.dummy], dtype=torch.int32, device=DEV)]) \
        if N > 1 else pool.ident[:1]                      # include a DUMMY (padding) row
    nstep = 1 if TINY else 4
    # Decode from the last `nstep` rows of k/v, which stays in bounds for both the tiny and the
    # full shapes. The exact position does not matter; the kernels just need to run on real data.
    base = (maxL - 8) - nstep
    for t in range(nstep):
        qq = torch.randn(N, Hq, 128, device=DEV).to(torch.bfloat16)
        for stx in pool.layers:
            impl._decode_rows(stx, cb, qq, k[:, base + t].expand(N, Hkv, 128).contiguous(),
                              v[:, base + t].expand(N, Hkv, 128).contiguous(), N, out, 0, sl)
    torch.cuda.synchronize()
    print("[sanitizer] glue + decode steps done", flush=True)


if __name__ == "__main__":
    main()
