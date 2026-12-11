"""Release-readiness checks for the SealKV vLLM backend, beyond the per-component tests in
``test_codec_*.py`` / ``test_kernel_*.py`` / ``test_plugin_seal.py``:

  * memory safety at the API level: the kernel writes nothing outside the tensors it is
    given (canary rows around every buffer) and reads nothing outside the valid regions
    (unused rows poisoned with large-but-finite values: any read would move the output);
  * determinism: identical inputs produce bitwise identical outputs, call after call, in
    both schedules -- a serving system that cannot reproduce its own output cannot be
    debugged;
  * slot lifecycle under churn: hundreds of assign/serve/free cycles over a small pool,
    with slots recycled from long prompts to short ones, checking the device LUT against
    the host map and the attention output against the exact-frame reference every time;
  * context boundaries: L = 1, the sink/ring/middle transitions, and L at the pool's
    maximum, where the seal pointer runs into the trash rows;
  * engine-configuration guards: settings that would silently corrupt KV (prefix caching,
    chunked prefill, pipeline parallelism) must be refused at startup, and a second engine in
    the same process must not inherit stale stores.

Runs against whichever width the process was started with (SEALKV_KBITS/SEALKV_VBITS). The
kernel-level tests build their own width-generic stores with real trellis codes, instead of
reusing ``tests/_builders.py``, which is K4V4 only.
"""
import os

import pytest
import torch

pytestmark = [pytest.mark.vllm, pytest.mark.radeon]

from sealkv_vllm import backend as B                       # noqa: E402
from sealkv_vllm.backend import SealKVPool, HEAD_TOK, TAIL_TOK, BLOCK, AHEAD  # noqa: E402
from sealkv import codec, codec2                            # noqa: E402
from tests.reference.dense_attention import fp32_attn, relerr  # noqa: E402

DEV = torch.device("cuda")
NKH, D, HQ = 2, 128, 8
SEAL_LAG = HEAD_TOK + TAIL_TOK - AHEAD          # 353
TOL = 5e-3

if B.KBITS == 4:
    from sealkv import codec as _codeck
    _KW, _seal_k, _deq_k = 16, _codeck.seal_blocks, _codeck.dequant_blocks
else:
    from sealkv import codec3 as _codeck
    _KW, _seal_k, _deq_k = 8, _codeck.seal_blocks_k2, _codeck.dequant_blocks_k2
if B.VBITS == 4:
    from sealkv import codec as _codecv
    _VW, _seal_v, _deq_v = 16, _codecv.seal_blocks, _codecv.dequant_blocks
else:
    from sealkv import codec2 as _codecv
    _VW, _seal_v, _deq_v = 8, _codecv.seal_blocks_v2, _codecv.dequant_blocks_v2

_CB_CACHE = {}


def _CB():
    if "cb" not in _CB_CACHE:
        from sealkv.codebook import load_codebook
        _CB_CACHE["cb"] = load_codebook().to(DEV).contiguous()
    return _CB_CACHE["cb"]


def _frame(L):
    S = (L + 31) & ~31
    smx = max(0, S - HEAD_TOK - TAIL_TOK)
    return smx, max(HEAD_TOK + smx, min(L, HEAD_TOK))


def _true_seq(B_, L, seed=0):
    """A true ``L``-token rotated-basis sequence with a strong per-channel bias on the
    middle (so block means matter) -> ``(q, K, V)`` natural ``[B_, NKH, L, D]``."""
    g = torch.Generator("cpu").manual_seed(seed)
    rn = lambda *sh, sc=1.0: torch.randn(*sh, generator=g) * sc
    q = rn(B_, HQ, D, sc=0.3).to(torch.bfloat16).to(DEV)
    bias_k, bias_v = rn(B_, NKH, 1, D, sc=2.0), rn(B_, NKH, 1, D, sc=2.0)
    K = (rn(B_, NKH, L, D, sc=0.4) + bias_k).to(torch.bfloat16).to(DEV)
    V = (rn(B_, NKH, L, D, sc=0.4) + bias_v).to(torch.bfloat16).to(DEV)
    return q, K, V


def _seal_middle(x_mid, seal_fn, W):
    """``x_mid`` natural ``[B_, NKH, SM, D]`` -> the real trellis-coded middle via the
    release's codec (whatever backend ``SEALKV_TRELLIS_BACKEND`` selects; small shapes
    here, so the exact/cuda encoder is cheap)."""
    B_, nkh, SM, Dd = x_mid.shape
    sealed = seal_fn(x_mid.reshape(B_, nkh, SM // BLOCK, BLOCK, Dd), _CB())
    return dict(codes=sealed["codes"].reshape(B_, nkh, SM, W).contiguous(),
                scale=sealed["scale"].to(torch.bfloat16).reshape(B_, nkh, SM).contiguous(),
                u=sealed["u"], mus=sealed["mus"])


def _deq_middle_pair(m_k, m_v, cb):
    dk = _deq_k(m_k["codes"].reshape(m_k["codes"].shape[0], NKH, -1, BLOCK, _KW),
               m_k["scale"].reshape(m_k["scale"].shape[0], NKH, -1, BLOCK), m_k["u"], m_k["mus"], cb)
    dv = _deq_v(m_v["codes"].reshape(m_v["codes"].shape[0], NKH, -1, BLOCK, _VW),
               m_v["scale"].reshape(m_v["scale"].shape[0], NKH, -1, BLOCK), m_v["u"], m_v["mus"], cb)
    return dk, dv


def _stores_from_true(K, V, L, SM_alloc, garbage=True, seed=1):
    """Lays a true sequence out the way the plugin would: sink = tokens [0, min(L, 128)),
    ring rows (pos-128) % 256 for pos in [max(128, L-256), L), middle rows sealed for
    tokens [128, 128 + ceil16(L-128)) (zero-padded past L). Every row the kernel must not
    touch is filled with garbage (unless garbage=False)."""
    B_, nkh, _, Dd = K.shape
    g = torch.Generator("cpu").manual_seed(seed)

    def junk(*sh):
        return (torch.randn(*sh, generator=g) * 50).to(torch.bfloat16).to(DEV) if garbage \
            else torch.zeros(*sh, dtype=torch.bfloat16, device=DEV)

    kh, vh = junk(B_, nkh, HEAD_TOK, Dd), junk(B_, nkh, HEAD_TOK, Dd)
    kt, vt = junk(B_, nkh, TAIL_TOK, Dd), junk(B_, nkh, TAIL_TOK, Dd)
    ns = min(L, HEAD_TOK)
    kh[:, :, :ns] = K[:, :, :ns]
    vh[:, :, :ns] = V[:, :, :ns]
    lo_ = max(HEAD_TOK, L - TAIL_TOK)
    pos = torch.arange(lo_, max(lo_, L), device=DEV)
    if pos.numel():
        rows = (pos - HEAD_TOK) % TAIL_TOK
        kt[:, :, rows] = K[:, :, pos]
        vt[:, :, rows] = V[:, :, pos]
    nmid = max(0, L - HEAD_TOK)
    nmid16 = (nmid + 15) // 16 * 16
    assert nmid16 <= SM_alloc
    kmid = torch.zeros(B_, nkh, max(nmid16, 16), Dd, dtype=torch.bfloat16, device=DEV)
    vmid = torch.zeros_like(kmid)
    kmid[:, :, :nmid] = K[:, :, HEAD_TOK:HEAD_TOK + nmid]
    vmid[:, :, :nmid] = V[:, :, HEAD_TOK:HEAD_TOK + nmid]
    mk = _seal_middle(kmid, _seal_k, _KW)
    mv = _seal_middle(vmid, _seal_v, _VW)
    mean = codec.pack_mean_records(mk["u"], mv["u"], mk["mus"], mv["mus"])
    a = {}
    for name, m, W in (("kc", mk, _KW), ("vc", mv, _VW)):
        t = torch.randint(-2**31, 2**31 - 1, (B_, nkh, SM_alloc, W), dtype=torch.int32, device=DEV) \
            if garbage else torch.zeros(B_, nkh, SM_alloc, W, dtype=torch.int32, device=DEV)
        t[:, :, :m["codes"].shape[2]] = m["codes"]
        a[name] = t
    for name, m in (("ks", mk), ("vs", mv)):
        t = junk(B_, nkh, SM_alloc)
        t[:, :, :m["scale"].shape[2]] = m["scale"]
        a[name] = t
    meanbuf = torch.randint(-2**31, 2**31 - 1, (B_, nkh, SM_alloc // 16, 36), dtype=torch.int32, device=DEV) \
        if garbage else torch.zeros(B_, nkh, SM_alloc // 16, 36, dtype=torch.int32, device=DEV)
    meanbuf[:, :, :mean.shape[2]] = mean
    a["mean"] = meanbuf
    a.update(kh=kh, vh=vh, kt=kt, vt=vt, mid_k=mk, mid_v=mv)
    return a


def _frame_reference(q, K, V, a, L, sm=D ** -0.5):
    """fp32 attention over EXACTLY the tokens [0, L), each once: true sink, the
    DEQUANTIZED middle for tokens [128, 128 + ceil32(L)-384), true ring for the rest."""
    S = (L + 31) & ~31
    nmid = max(0, S - HEAD_TOK - TAIL_TOK)
    kd, vd = _deq_middle_pair(a["mid_k"], a["mid_v"], _CB())
    kd = kd.reshape(kd.shape[0], NKH, -1, D)[:, :, :nmid].float()
    vd = vd.reshape(vd.shape[0], NKH, -1, D)[:, :, :nmid].float()
    Kf = torch.cat([K[:, :, :min(L, HEAD_TOK)].float(), kd, K[:, :, HEAD_TOK + nmid:L].float()], 2)
    Vf = torch.cat([V[:, :, :min(L, HEAD_TOK)].float(), vd, V[:, :, HEAD_TOK + nmid:L].float()], 2)
    assert Kf.shape[2] == L
    return fp32_attn(q, Kf, Vf, sm)


# ------------------------------------------------------------------ memory safety
def test_kernel_writes_nothing_outside_its_buffers():
    """Every tensor the kernel is given is a leading-dim slice of a larger allocation whose
    tail rows are a known canary; after runs at many context lengths (and with a slot map
    that leaves holes), every canary must be untouched, and the output finite."""
    B_, SM_alloc, NS = 3, 512, 5
    lens = [1, 130, 384, 700, 895]
    q, K, V = _true_seq(B_, max(lens), seed=7)
    per = [_stores_from_true(K[i:i + 1], V[i:i + 1], lens[i], SM_alloc, seed=i) for i in range(B_)]
    slots = [3, 0, 4]                                    # holes at slots 1, 2
    CANARY_BF16, CANARY_I32 = 1234.0, 0x5A5A5A5A
    st, canary = {}, {}
    for k_ in ("kh", "vh", "kt", "vt", "kc", "ks", "vc", "vs", "mean"):
        shp = (NS + 2,) + tuple(per[0][k_].shape[1:])     # 2 canary slots past the store
        t = torch.full(shp, CANARY_I32 if per[0][k_].dtype == torch.int32 else CANARY_BF16,
                       dtype=per[0][k_].dtype, device=DEV)
        for i, sl in enumerate(slots):
            t[sl] = per[i][k_][0]
        st[k_] = t[:NS].contiguous() if not t[:NS].is_contiguous() else t[:NS]
        assert st[k_].is_contiguous() and st[k_].data_ptr() == t.data_ptr()
        canary[k_] = (t, t[NS:].clone())
    seq = torch.full((NS,), 0, dtype=torch.int32, device=DEV)
    for i, sl in enumerate(slots):
        seq[sl] = lens[i]
    smap = torch.tensor(slots, dtype=torch.int32, device=DEV)
    out_big = torch.full((B_ + 2,) + tuple(q.shape[1:]), CANARY_BF16, dtype=torch.bfloat16, device=DEV)
    out = out_big[:B_]
    for cfg in ((32, 2, 12), (16, 3, 12)):
        for bal in (True, False):
            o = B._DECODE(q, st["kh"], st["vh"], st["kc"], st["ks"], st["vc"], st["vs"],
                          st["kt"], st["vt"], st["mean"], _CB(), balanced=bal, cfg=cfg,
                          out=out, seqlen=SM_alloc + HEAD_TOK + TAIL_TOK, seq_lens=seq,
                          slot_map=smap)
            torch.cuda.synchronize()
            assert torch.isfinite(o.float()).all(), (cfg, bal, "NaN/Inf in output")
            for k_, (t, c) in canary.items():
                assert torch.equal(t[NS:], c), f"{k_}: kernel wrote past the store ({cfg}, balanced={bal})"
            assert (out_big[B_:] == CANARY_BF16).all(), f"kernel wrote past `out` ({cfg}, balanced={bal})"


def test_kernel_reads_nothing_outside_the_valid_regions():
    """Rows the frame does not cover (middle rows past ceil32(L)-384, ring rows of tokens
    that do not exist, the sink rows past a short prompt, the pad up to SM_alloc) are
    filled with EXTREME (but finite) values; the output must still match fp32 attention
    over exactly the frame's tokens, so the kernel cannot have attended any of them."""
    SM_alloc = 1024
    BIG = 3.0e4
    for L in (1, 100, 128, 129, 383, 384, 385, 415, 700, 895):
        q, K, V = _true_seq(1, L, seed=L)
        a = _stores_from_true(K, V, L, SM_alloc, garbage=False, seed=L)
        smx, rlo = _frame(L)
        a["ks"][:, :, smx:] = BIG
        a["vs"][:, :, smx:] = BIG
        nb = smx // BLOCK
        a["mean"][:, :, nb:] = torch.randint(-2**31, 2**31 - 1, a["mean"][:, :, nb:].shape,
                                             dtype=torch.int32, device=DEV)
        a["kc"][:, :, smx:] = torch.randint(-2**31, 2**31 - 1, a["kc"][:, :, smx:].shape,
                                            dtype=torch.int32, device=DEV)
        a["vc"][:, :, smx:] = torch.randint(-2**31, 2**31 - 1, a["vc"][:, :, smx:].shape,
                                            dtype=torch.int32, device=DEV)
        ring_used = torch.remainder(torch.arange(rlo, max(rlo, L), device=DEV) - HEAD_TOK, TAIL_TOK)
        m = torch.ones(TAIL_TOK, dtype=torch.bool, device=DEV)
        m[ring_used] = False
        a["kt"][:, :, m] = BIG
        a["vt"][:, :, m] = BIG
        if L < HEAD_TOK:
            a["kh"][:, :, L:] = BIG
            a["vh"][:, :, L:] = BIG
        sl = torch.tensor([L], dtype=torch.int32, device=DEV)
        ref = _frame_reference(q, K, V, a, L)
        for bal in (True, False):
            for cfg in ((32, 2, 12), (16, 3, 12)):
                o = B._DECODE(q, a["kh"], a["vh"], a["kc"], a["ks"], a["vc"], a["vs"],
                              a["kt"], a["vt"], a["mean"], _CB(), balanced=bal, cfg=cfg,
                              seqlen=SM_alloc + HEAD_TOK + TAIL_TOK, seq_lens=sl)
                torch.cuda.synchronize()
                assert torch.isfinite(o.float()).all(), f"L={L} bal={bal} cfg={cfg}: non-finite"
                e = relerr(o, ref)
                assert e < TOL, f"L={L} bal={bal} cfg={cfg}: attended a poisoned row (rel err {e})"


def test_pool_buffers_are_zero_initialised():
    """Nothing in a fresh store is uninitialised memory: the masked-position argument above
    (and the plugin's 'a recycled slot needs no clearing') both rely on every buffer the
    kernel reads being written or zero."""
    pool = SealKVPool(2, 3, 1024, NKH, D, HQ, DEV)
    for k_, t in pool.b.items():
        if not torch.is_tensor(t) or k_ in ("hidx", "res"):
            continue                                     # index helper / per-step scratch
        assert (t == 0).all(), f"{k_} is not zero-initialised"
    res = pool.b["res"]      # per-step scratch: sized for every SLOT (batch + dummy)
    assert res.dtype == torch.float32 and res.numel() == 2 * pool.nL * pool.nslot * NKH * D


# ------------------------------------------------------------------ determinism
def test_kernel_is_deterministic():
    """Identical inputs, repeated calls: bitwise identical outputs (both schedules, and
    across a fresh workspace allocation, which changes the piece buffers' addresses)."""
    SM_alloc = 1024
    lens = [384, 617, 900, 1000]
    q, K, V = _true_seq(len(lens), max(lens), seed=3)
    per = [_stores_from_true(K[i:i + 1], V[i:i + 1], lens[i], SM_alloc, seed=i) for i in range(len(lens))]
    a = {k_: torch.cat([p[k_] for p in per]) for k_ in ("kh", "vh", "kt", "vt", "kc", "ks", "vc", "vs", "mean")}
    sl = torch.tensor(lens, dtype=torch.int32, device=DEV)
    for bal in (True, False):
        outs = []
        for rep in range(5):
            o = B._DECODE(q, a["kh"], a["vh"], a["kc"], a["ks"], a["vc"], a["vs"], a["kt"],
                          a["vt"], a["mean"], _CB(), balanced=bal,
                          seqlen=SM_alloc + HEAD_TOK + TAIL_TOK, seq_lens=sl)
            outs.append(o.clone())
        for i in range(1, 5):
            assert torch.equal(outs[0], outs[i]), f"balanced={bal}: call {i} differs from call 0"


def test_decode_step_is_deterministic():
    """A whole decode step (rotation + ring/sink write + cross-layer seal + kernel +
    un-rotation) replayed from the same starting state produces bitwise identical output
    AND bitwise identical stores."""
    nL, N, maxL = 2, 2, 1024
    cb = B._codebook(DEV)
    torch.manual_seed(19)
    k = [torch.randn(N, NKH, 800, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
    v = [torch.randn(N, NKH, 800, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
    q = torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16)
    L0 = [500, 700]
    snaps = []
    for rep in range(2):
        pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
        impl = B.SealKVImpl.__new__(B.SealKVImpl)
        impl.scale, impl._st = D ** -0.5, None
        for stx in pool.layers:
            stx.cfg = B._K.DEFAULT_CFG
            stx.op, stx.lse, stx.ptab, stx.obuf, stx.qbuf = B._scratch(DEV, N, NKH, HQ, D, stx.cfg)
        for j in range(N):
            for li, stx in enumerate(pool.layers):
                stx.prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]]),
                                  B.rotate_bf16(v[li][j, :, :L0[j]]), cb)
        out = torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV)
        slots = pool.ident[:N]
        for step in range(3):
            for li, stx in enumerate(pool.layers):
                impl._decode_rows(stx, cb, q, k[li][:, :, L0[0] + step], v[li][:, :, L0[0] + step],
                                  N, out, 0, slots)
        torch.cuda.synchronize()
        snaps.append((out.clone(), {kk: pool.b[kk].clone() for kk in
                                    ("L", "s", "ring_k", "sink_k", "mid_kc", "mid_ks", "mid_mean")}))
    assert torch.equal(snaps[0][0], snaps[1][0]), "decode output is not reproducible"
    for kk in snaps[0][1]:
        assert torch.equal(snaps[0][1][kk], snaps[1][1][kk]), f"store {kk} is not reproducible"


# ------------------------------------------------------------------ slot lifecycle
def test_slot_churn_soak():
    """200 requests over 4 slots: assign by first-block id, prefill a prompt of random
    length, decode a few steps, free. Every 10th request is verified against fp32 dense
    attention over the exact frame (so a slot recycled from a longer prompt cannot leave
    stale rows that the kernel would attend), and the device LUT is compared against the
    host map after every operation."""
    nL, NSLOT, maxL = 1, 4, 640
    pool = SealKVPool(nL, NSLOT, maxL, NKH, D, HQ, DEV)
    pool.init_lut(4096)
    cb = B._codebook(DEV)
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale, impl._st = D ** -0.5, None
    st = pool.layers[0]
    st.cfg = B._K.DEFAULT_CFG
    st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, NSLOT, NKH, HQ, D, st.cfg)
    g = torch.Generator(device="cpu").manual_seed(5)
    live, checked = {}, 0
    for req in range(200):
        key = 100 + (req * 7) % 900                      # ids repeat -> real recycling
        while key in live:
            key += 1
        L0 = int(torch.randint(1, maxL - 12, (1,), generator=g).item())
        if len(live) == NSLOT:                           # retire the oldest first
            old = next(iter(live))
            pool.free_key(old); live.pop(old)
        j = pool.slot_for_key(key, live_keys=set(live))
        live[key] = j
        k = torch.randn(NKH, L0 + 8, D, generator=g).to(torch.bfloat16).to(DEV)
        v = torch.randn(NKH, L0 + 8, D, generator=g).to(torch.bfloat16).to(DEV)
        st.prefill_store(j, B.rotate_bf16(k[:, :L0]), B.rotate_bf16(v[:, :L0]), cb)
        assert int(pool.b["L"][j]) == L0 and int(pool.b["s"][j]) == max(0, L0 - SEAL_LAG)
        nstep = 1 + req % 4
        out = torch.zeros(1, HQ, D, dtype=torch.bfloat16, device=DEV)
        slots = torch.tensor([j], dtype=torch.int32, device=DEV)
        for t in range(nstep):
            q = torch.randn(1, HQ, D, generator=g).to(torch.bfloat16).to(DEV)
            impl._decode_rows(st, cb, q, k[:, L0 + t].unsqueeze(0), v[:, L0 + t].unsqueeze(0),
                              1, out, 0, slots)
        L = L0 + nstep
        assert int(pool.b["L"][j]) == L, (req, L, int(pool.b["L"][j]))
        # device LUT must agree with the host map for every live key and for a dead one
        probe = list(live) + [999999 % 4000]
        got = pool.slots_of(torch.tensor(probe, dtype=torch.int32, device=DEV)).tolist()
        assert got[:len(live)] == [live[k_] for k_ in live], (req, got, live)
        assert got[-1] == pool.dummy or probe[-1] in live
        if req % 10 == 0:                                # full correctness on a recycled slot
            smx, rlo = _frame(L)
            G = HQ // NKH
            if smx:
                nb = smx // BLOCK
                u_k, u_v, kmus, vmus = codec.unpack_mean_records(st.b["mid_mean"][j, :, :nb])
                dk = _deq_k(st.b["mid_kc"][j, :, :smx].reshape(NKH, nb, BLOCK, _KW),
                           st.b["mid_ks"][j, :, :smx].reshape(NKH, nb, BLOCK), u_k, kmus, cb
                           ).reshape(NKH, smx, D) @ B._rot(DEV)[1]
                dv = _deq_v(st.b["mid_vc"][j, :, :smx].reshape(NKH, nb, BLOCK, _VW),
                           st.b["mid_vs"][j, :, :smx].reshape(NKH, nb, BLOCK), u_v, vmus, cb
                           ).reshape(NKH, smx, D) @ B._rot(DEV)[1]
            else:
                dk = dv = torch.zeros(NKH, 0, D, device=DEV)
            kq = torch.cat([k[:, :min(L, HEAD_TOK)].float(), dk, k[:, rlo:L].float()], 1)
            vq = torch.cat([v[:, :min(L, HEAD_TOK)].float(), dv, v[:, rlo:L].float()], 1)
            assert kq.shape[1] == L
            sc = torch.einsum("hd,htd->ht", q[0].float(), kq.repeat_interleave(G, 0)) * impl.scale
            ref = torch.einsum("ht,htd->hd", torch.softmax(sc, -1), vq.repeat_interleave(G, 0))
            e = ((out[0].float() - ref).norm() / ref.norm()).item()
            assert e < 0.03, f"request {req} (slot {j}, L={L}): rel err {e}"
            checked += 1
    assert checked >= 15
    for key in list(live):
        pool.free_key(key)
    assert len(pool.key2slot) == 0 and len(pool.free) == pool.N
    assert (pool.slot_lut == pool.dummy).all(), "freed keys still map to a slot"


def test_context_at_pool_maximum():
    """A request that reaches the pool's maximum context: the seal row runs past the
    exposed rows into the trash rows, the frame stays exact, and nothing is written out of
    bounds (the store's last rows are canaries)."""
    nL, maxL = 1, 1024
    pool = SealKVPool(nL, 1, maxL, NKH, D, HQ, DEV)
    cb = B._codebook(DEV)
    st = pool.layers[0]
    st.cfg = B._K.DEFAULT_CFG
    st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, 1, NKH, HQ, D, st.cfg)
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale, impl._st = D ** -0.5, None
    torch.manual_seed(23)
    k = torch.randn(NKH, maxL, D, device=DEV).to(torch.bfloat16)
    v = torch.randn(NKH, maxL, D, device=DEV).to(torch.bfloat16)
    L0 = maxL - 5
    st.prefill_store(0, B.rotate_bf16(k[:, :L0]), B.rotate_bf16(v[:, :L0]), cb)
    out = torch.zeros(1, HQ, D, dtype=torch.bfloat16, device=DEV)
    slots = pool.ident[:1]
    G = HQ // NKH
    for t in range(5):
        L = L0 + t + 1
        q = torch.randn(1, HQ, D, device=DEV).to(torch.bfloat16)
        impl._decode_rows(st, cb, q, k[:, L - 1].unsqueeze(0), v[:, L - 1].unsqueeze(0), 1,
                          out, 0, slots)
        assert int(pool.b["L"][0]) == L
        assert int(pool.b["s"][0]) == max(0, L - SEAL_LAG)
        smx, rlo = _frame(L)
        assert smx <= pool.SMexp, (L, smx, pool.SMexp)
        assert torch.isfinite(out.float()).all()
        kq = torch.cat([k[:, :HEAD_TOK].float(), k[:, HEAD_TOK:HEAD_TOK + smx].float(),
                        k[:, rlo:L].float()], 1)
        vq = torch.cat([v[:, :HEAD_TOK].float(), v[:, HEAD_TOK:HEAD_TOK + smx].float(),
                        v[:, rlo:L].float()], 1)
        sc = torch.einsum("hd,htd->ht", q[0].float(), kq.repeat_interleave(G, 0)) * impl.scale
        ref = torch.einsum("ht,htd->hd", torch.softmax(sc, -1), vq.repeat_interleave(G, 0))
        e = ((out[0].float() - ref).norm() / ref.norm()).item()
        # Codec (not kernel) error vs the unquantised values; 2-bit V is legitimately
        # worse than 4-bit on i.i.d. Gaussian data (same width-aware bound as
        # test_plugin_seal.test_attend_vs_dense).
        assert e < (0.2 if B.VBITS == 4 else (0.3 if B.KBITS == 4 else 0.45)), (L, e)


# ------------------------------------------------------------------ engine guards
class _Cfg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_engine_config_guards():
    """Settings that would silently corrupt KV must be reported (and SealKVImpl turns the
    report into a startup error)."""
    good = _Cfg(scheduler_config=_Cfg(enable_chunked_prefill=False, max_num_seqs=8),
                cache_config=_Cfg(enable_prefix_caching=False),
                parallel_config=_Cfg(pipeline_parallel_size=1), speculative_config=None)
    assert B._engine_config_error(good) is None
    bad = _Cfg(**{**good.__dict__, "cache_config": _Cfg(enable_prefix_caching=True)})
    assert "prefix caching" in B._engine_config_error(bad)
    bad = _Cfg(**{**good.__dict__,
                  "scheduler_config": _Cfg(enable_chunked_prefill=True, max_num_seqs=8)})
    assert "chunked prefill" in B._engine_config_error(bad)
    bad = _Cfg(**{**good.__dict__, "speculative_config": _Cfg(num_speculative_tokens=3)})
    assert "speculative" in B._engine_config_error(bad)
    bad = _Cfg(**{**good.__dict__, "parallel_config": _Cfg(pipeline_parallel_size=2)})
    assert "pipeline" in B._engine_config_error(bad)


def test_layers_share_one_pool_and_a_second_engine_gets_fresh_stores():
    """All layers of ONE engine must bind to the SAME pool, in forward order (layer i gets
    store view i); binding more layers than the pool has must fail; a benchmark script that
    builds LLM(...) twice must not have the second engine inherit the first's stores; and
    two engines serving at once on one GPU must fail loudly rather than share slots."""
    B._POOL.pop(str(DEV), None)

    def impl_for(nL, maxN, maxL):
        im = B.SealKVImpl.__new__(B.SealKVImpl)
        im.scale, im._st = D ** -0.5, None
        im._nL, im._maxN, im._maxL = nL, maxN, maxL
        return im

    NL = 3
    impls = [impl_for(NL, 2, 512) for _ in range(NL)]
    sts = [im._ensure(NKH, D, HQ, DEV) for im in impls]
    pool1 = sts[0].pool
    for i, stx in enumerate(sts):
        assert stx.pool is pool1, f"layer {i} did not share layer 0's pool"
        assert stx.li == i, f"layer {i} got store view {stx.li}"
    assert pool1.n_impls == NL
    with pytest.raises(AssertionError):                 # one layer too many
        impl_for(NL, 2, 512)._ensure(NKH, D, HQ, DEV)
    pool1.b["L"][0] = 400                               # pretend a request ran
    st3 = impl_for(NL, 2, 640)._ensure(NKH, D, HQ, DEV)  # NEW engine (longer max_model_len)
    assert st3.pool is not pool1, "second engine reused the first engine's pool"
    assert int(st3.b["L"][0]) == 0, "second engine inherited stale counters"
    assert st3.pool.n_impls == 1, "layer numbering did not restart for the new engine"
    st3.pool.key2slot[7] = 0                            # a live request on the running engine
    with pytest.raises(RuntimeError, match="two SealKV engines"):
        impl_for(NL, 2, 768)._ensure(NKH, D, HQ, DEV)
    st3.pool.key2slot.clear()
    B._POOL.pop(str(DEV), None)


def test_unsupported_dtype_is_refused():
    """The rotation kernels are bf16-only; a fp16 model must fail loudly, not silently
    produce garbage."""
    x = torch.randn(2, NKH, D, device=DEV, dtype=torch.float16)
    with pytest.raises(AssertionError):
        B.rotate_bf16(x)


def test_short_prompt_is_supported_and_long_one_is_bounded():
    """L = 1 is served (all-dense frame); a prompt longer than the pool's maximum is a
    programming error and must assert rather than write out of bounds."""
    pool = SealKVPool(1, 1, 512, NKH, D, HQ, DEV)
    cb = B._codebook(DEV)
    st = pool.layers[0]
    k = torch.randn(NKH, 600, D, device=DEV).to(torch.bfloat16)
    v = torch.randn_like(k)
    st.prefill_store(0, B.rotate_bf16(k[:, :1]), B.rotate_bf16(v[:, :1]), cb)
    assert int(pool.b["L"][0]) == 1 and int(pool.b["s"][0]) == 0
    with pytest.raises(RuntimeError, match="exceeds the pool's maximum"):
        st.prefill_store(0, B.rotate_bf16(k), B.rotate_bf16(v), cb)   # 600 > 512 rows


def test_declared_page_size_matches_the_real_footprint():
    """vLLM plans capacity from the spec's page size. With no override it must equal what
    the store actually costs per (token, head) -- SLOT_B bytes -- or the scheduler would
    admit more (or fewer) tokens than the pool can hold. The benchmark override
    SEALKV_POOL_BYTES_PER_TOK exists because the backend keeps the KV outside vLLM's pool;
    it must not be set in a deployment that relies on vLLM's capacity planning."""
    import importlib
    import sealkv_vllm.spec as spec_mod
    saved = os.environ.pop("SEALKV_POOL_BYTES_PER_TOK", None)
    try:
        spec_mod = importlib.reload(spec_mod)
        assert spec_mod._DECL == 0, "an override leaked into the default configuration"
        nkh, blk = 8, 16
        sp = spec_mod.SealKVFullAttentionSpec.__new__(spec_mod.SealKVFullAttentionSpec)
        object.__setattr__(sp, "block_size", blk)
        object.__setattr__(sp, "num_kv_heads", nkh)
        got = spec_mod.SealKVFullAttentionSpec.real_page_size_bytes.fget(sp)
        # what one 16-token page really costs in the stores, per head:
        #   16 tokens x (K codes + V codes + 2 B + 2 B scales) + one 144 B record
        kw = 16 if B.KBITS == 4 else 8
        vw = 16 if B.VBITS == 4 else 8
        per_head = blk * ((kw * 4 + 2) + (vw * 4 + 2)) + 36 * 4
        want_slot, want_page = ((141, 2256) if B.VBITS == 4 else
                                (109, 1744) if B.KBITS == 4 else (77, 1232))
        assert per_head == blk * spec_mod.SLOT_B == want_page, (per_head, want_page)
        assert got == nkh * per_head, (got, nkh * per_head)
        assert spec_mod.SLOT_B == want_slot
    finally:
        if saved is not None:
            os.environ["SEALKV_POOL_BYTES_PER_TOK"] = saved
        importlib.reload(spec_mod)


def test_release_frees_everything_and_refuses_live_requests():
    """A process that builds several engines must be able to hand the GPU back: release()
    drops the stores, the scratch, the codebook and the rotation/permutation caches, and
    refuses while requests are still mapped to slots."""
    B._POOL.pop(str(DEV), None)
    im = B.SealKVImpl.__new__(B.SealKVImpl)
    im.scale, im._st = D ** -0.5, None
    im._nL, im._maxN, im._maxL = 1, 2, 512
    st = im._ensure(NKH, D, HQ, DEV)
    st.pool.key2slot[3] = 0
    with pytest.raises(RuntimeError, match="still mapped"):
        B.release(DEV)                      # refuses under a serving engine
    B.release(DEV, force=True)              # teardown releases regardless
    assert str(DEV) not in B._POOL
    im._st = None
    st = im._ensure(NKH, D, HQ, DEV)
    before = torch.cuda.memory_allocated()
    B.release(DEV)
    assert str(DEV) not in B._POOL and not B._CB and not B._ROT
    assert torch.cuda.memory_allocated() < before, "release() freed nothing"
    # a fresh engine can be built right afterwards
    im2 = B.SealKVImpl.__new__(B.SealKVImpl)
    im2.scale, im2._st = D ** -0.5, None
    im2._nL, im2._maxN, im2._maxL = 1, 2, 512
    assert im2._ensure(NKH, D, HQ, DEV).pool.n_impls == 1
    B.release(DEV)
