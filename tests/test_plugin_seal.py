"""SealKV vLLM plugin bookkeeping, driven WITHOUT vLLM's scheduler: prefill + many
decode steps through SealKVPool (what the backend's forward drives), then every
store (sink, ring, residual codes, scales, block-mean records, counters) is compared
BITWISE against the offline codec applied to the whole rotated K/V, and the fused
kernel's un-rotated output against fp32 attention in the model's basis.

Contract under test: batch rows reach their store SLOT through a slot tensor
(decode: gathered from vLLM's block_table[:,0] via the pool LUT), the kernel frame is
EXACT (sink u sealed middle [128, ceil32(L)-256) u ring [ceil32(L)-256, L), every token
once, any L >= 1), the ring is circular (token pos at row (pos-128) % 256), the seal row
is derived from L (rows [0, L-353) sealed), padding rows go to a dummy slot, and one
decode step is CUDA-graph capturable.

Runs against whichever width the process was started with (SEALKV_KBITS/SEALKV_VBITS;
``scripts/run_tests.sh plugin`` runs this file once per width in its own process).
"""
from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.vllm, pytest.mark.radeon]

from sealkv_vllm import backend as B                      # noqa: E402
from sealkv_vllm.backend import SealKVPool, HEAD_TOK, TAIL_TOK, BLOCK, AHEAD  # noqa: E402
from sealkv import codec, codec2                           # noqa: E402

# K side: 4 bits (codec, 16 words/token) or 2 bits (codec3, 8 words/token).
if B.KBITS == 4:
    _deq_k, _deq_k0, KWORD = codec.dequant_blocks, codec.dequant_tokens, 16
else:
    from sealkv import codec3
    _deq_k, _deq_k0, KWORD = codec3.dequant_blocks_k2, codec3.dequant_tokens_k2, 8
if B.VBITS == 4:
    from sealkv.kernels.k4v4 import pack_sealkv_middle
    _deq_v, VWORD = codec.dequant_blocks, 16
elif B.KBITS == 4:
    from sealkv.kernels.k4v2 import pack_sealkv_middle_v2 as pack_sealkv_middle
    _deq_v, VWORD = codec2.dequant_blocks_v2, 8
else:
    from sealkv.kernels.k2v2 import pack_sealkv_middle_k2v2 as pack_sealkv_middle
    _deq_v, VWORD = codec2.dequant_blocks_v2, 8

DEV = torch.device("cuda")
NKH, D, HQ = 2, 128, 8          # small GQA-4 shapes; the codec is per (block, head)
SEAL_LAG = HEAD_TOK + TAIL_TOK - AHEAD     # 353: rows [0, L-353) are sealed


def _cb():
    return B._codebook(DEV)


def _sealed_state(L):
    """Sealed rows after the recipe has seen L tokens (prefill at L0 then L-L0 decode
    steps, or a prefill at L: identical by design)."""
    return max(0, L - SEAL_LAG)


def _frame(L):
    """Exact frame: (smx, ring_lo): middle rows [0, smx) = tokens [128, 128+smx), ring
    tokens [ring_lo, L); sink tokens [0, min(L,128))."""
    S = (L + 31) & ~31
    smx = max(0, S - HEAD_TOK - TAIL_TOK)
    return smx, max(HEAD_TOK + smx, min(L, HEAD_TOK))


def _ring_rows(pos):
    return torch.remainder(pos - HEAD_TOK, TAIL_TOK)


def _impl(pool, N):
    """A SealKVImpl without vLLM, with the per-layer scratch the forward would set up."""
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale = D ** -0.5
    impl._st = None
    for st in pool.layers:
        st.cfg = B._K.DEFAULT_CFG
        st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
    return impl


def _dense_ref(q, k, v, tok, scale=D ** -0.5):
    """fp32 attention of q [Hq, D] over tokens `tok` of k/v [nkh, L, D] (model basis)."""
    G = HQ // NKH
    kk = k[:, tok].float().repeat_interleave(G, 0)
    vv = v[:, tok].float().repeat_interleave(G, 0)
    sc = torch.einsum("hd,htd->ht", q.float(), kk) * scale
    return torch.einsum("ht,htd->hd", torch.softmax(sc, -1), vv)


def _deq_middle(st, j, smx, cb):
    """Dequantised, un-rotated middle rows [0, smx) of slot j (model basis, fp32)."""
    nb = smx // BLOCK
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(st.b["mid_mean"][j, :, :nb])
    dk = _deq_k(st.b["mid_kc"][j, :, :smx].reshape(NKH, nb, BLOCK, KWORD),
                st.b["mid_ks"][j, :, :smx].reshape(NKH, nb, BLOCK), u_k, kmus, cb)
    dv = _deq_v(st.b["mid_vc"][j, :, :smx].reshape(NKH, nb, BLOCK, VWORD),
                st.b["mid_vs"][j, :, :smx].reshape(NKH, nb, BLOCK), u_v, vmus, cb)
    Hi = B._rot(DEV)[1]
    return dk.reshape(NKH, smx, D) @ Hi, dv.reshape(NKH, smx, D) @ Hi


def _make_run(generator_device):
    # A single corpus gives the codec quality bound the same meaning on both GPUs.
    gen = torch.Generator(device=generator_device).manual_seed(0)
    N, maxL = 3, 1400
    L0 = [700, 1000, 384]
    T = 200                        # decode steps for all rows
    Textra = 37                    # extra steps for row 1 alone (mixed-batch path)
    nL = 2
    Ltot = max(L0) + T + Textra
    cb = _cb()
    k = [torch.randn(N, NKH, Ltot, D, generator=gen, device=generator_device).to(DEV).to(torch.bfloat16) * (1 + li)
         for li in range(nL)]
    v = [torch.randn(N, NKH, Ltot, D, generator=gen, device=generator_device).to(DEV).to(torch.bfloat16) for li in range(nL)]
    for li in range(nL):           # per-channel offset so the block means matter
        k[li] += (torch.randn(1, NKH, 1, D, generator=gen, device=generator_device).to(DEV) * 3).to(torch.bfloat16)
    kr = [B.rotate_bf16(x) for x in k]
    vr = [B.rotate_bf16(x) for x in v]
    pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV, shadow=False)
    stores = pool.layers
    for st in stores:
        st.cfg = (32, 2, 12)
    slots = pool.ident[:N]                 # rows -> slots 0..N-1 (identity)
    for j in range(N):
        for li in range(nL):
            stores[li].prefill_store(j, kr[li][j, :, :L0[j]].contiguous(),
                                     vr[li][j, :, :L0[j]].contiguous(), cb)
    L = list(L0)
    for t in range(T):
        for li in range(nL):
            kn = torch.stack([k[li][j, :, L[j]] for j in range(N)])    # [N, nkh, D]
            vn = torch.stack([v[li][j, :, L[j]] for j in range(N)])
            stores[li].ring_write(slots, N, kn, vn)
            if li == 0:
                stores[0].seal_all(slots, N, cb)
        for j in range(N):
            L[j] += 1
    slot1 = pool.ident[1:2]                # row 1 alone (decode row inside a mixed batch)
    for t in range(Textra):
        for li in range(nL):
            stores[li].ring_write(slot1, 1, k[li][1:2, :, L[1]], v[li][1:2, :, L[1]])
            if li == 0:
                stores[0].seal_all(slot1, 1, cb)
        L[1] += 1
    torch.cuda.synchronize()
    return dict(stores=stores, pool=pool, k=k, v=v, kr=kr, vr=vr, L=L, N=N, cb=cb, nL=nL)


@pytest.fixture(scope="module")
def run():
    return _make_run("cpu")


def test_counters(run):
    pool = run["pool"]
    assert int(pool.b["L"][pool.dummy]) == 0
    for st in run["stores"]:
        for j in range(run["N"]):
            L = run["L"][j]
            s = _sealed_state(L)
            assert int(st.b["L"][j]) == L
            assert int(st.b["s"][j]) == s, (j, int(st.b["s"][j]), s)
            smx, _ = _frame(L)
            assert smx <= s, (L, smx, s)          # every exposed middle row is sealed


def test_sink_and_ring_bitwise(run):
    for li, st in enumerate(run["stores"]):
        kr, vr = run["kr"][li], run["vr"][li]
        for j in range(run["N"]):
            L = run["L"][j]
            assert torch.equal(st.b["sink_k"][j], kr[j, :, :HEAD_TOK])
            assert torch.equal(st.b["sink_v"][j], vr[j, :, :HEAD_TOK])
            pos = torch.arange(L - TAIL_TOK, L, device=DEV)
            assert torch.equal(st.b["ring_k"][j][:, _ring_rows(pos)], kr[j, :, pos])
            assert torch.equal(st.b["ring_v"][j][:, _ring_rows(pos)], vr[j, :, pos])


def test_middle_bitwise_vs_offline_codec(run):
    """Rows [0, s) of codes/scales and blocks [0, ceil(s/16)) of mean records must equal
    the offline whole-block seal of the same rotated tokens, regardless of whether the
    row was sealed by the prefill (whole blocks) or by the per-step ring-gather path."""
    cb = run["cb"]
    for li, st in enumerate(run["stores"]):
        kr, vr = run["kr"][li], run["vr"][li]
        for j in range(run["N"]):
            L = run["L"][j]
            s = _sealed_state(L)
            nb = (s + BLOCK - 1) // BLOCK
            sf = nb * BLOCK
            ref = pack_sealkv_middle(kr[j:j+1, :, HEAD_TOK:HEAD_TOK + sf].contiguous(),
                                     vr[j:j+1, :, HEAD_TOK:HEAD_TOK + sf].contiguous(), cb)
            for key in ("kc", "vc", "ks", "vs"):
                got = st.b["mid_" + key][j, :, :s]
                exp = ref[key][0, :, :s]
                bad = (got != exp).reshape(got.shape[0], got.shape[1], -1).any(-1)
                assert not bad.any(), (li, j, key, bad.nonzero()[:5].tolist(), s)
            got = st.b["mid_mean"][j, :, :nb]
            assert torch.equal(got, ref["mean"][0, :, :nb]), (li, j, "mean", s)


def test_prefill_equals_decode_path(run):
    """The same context reached by prefill alone must produce the same stores as
    prefill + decode (rows below s; means for all touched blocks; sink; ring)."""
    cb = run["cb"]
    st_ref = SealKVPool(1, 1, 1400, NKH, D, HQ, DEV).layers[0]
    for li in range(run["nL"]):
        st = run["stores"][li]
        for j in range(run["N"]):
            L = run["L"][j]
            s = _sealed_state(L)
            nb = (s + BLOCK - 1) // BLOCK
            st_ref.prefill_store(0, run["kr"][li][j, :, :L].contiguous(),
                                 run["vr"][li][j, :, :L].contiguous(), cb)
            for key in ("mid_kc", "mid_vc", "mid_ks", "mid_vs"):
                assert torch.equal(st.b[key][j, :, :s], st_ref.b[key][0, :, :s]), (li, j, key)
            assert torch.equal(st.b["mid_mean"][j, :, :nb], st_ref.b["mid_mean"][0, :, :nb])
            for key in ("L", "s"):
                assert int(st.b[key][j]) == int(st_ref.b[key][0])
            assert torch.equal(st.b["sink_k"][j], st_ref.b["sink_k"][0])
            assert torch.equal(st.b["ring_v"][j], st_ref.b["ring_v"][0])


def _attention_errors(run, seed, generator_device="cpu"):
    """Fused kernel on the stores (rotated) vs fp32 attention in the model's basis over
    the EXACT token set [0, L) with (a) true values and (b) the dequantised middle."""
    cb = run["cb"]
    N = run["N"]
    pool = run["pool"]
    gen = torch.Generator(device=generator_device).manual_seed(seed)
    q = torch.randn(N, HQ, D, generator=gen, device=generator_device).to(DEV, torch.bfloat16)
    qr = B.rotate_bf16(q)
    errors = []
    for li, st in enumerate(run["stores"]):
        op, lse, ptab, obuf, _ = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
        o_r = st.attend(qr, pool.ident[:N], N, cb, D ** -0.5, st.cfg, op, lse, ptab, obuf[:N])
        o = B.unrotate_bf16(o_r).float()
        k, v = run["k"][li], run["v"][li]
        for j in range(N):
            L = run["L"][j]
            smx, rlo = _frame(L)
            ref = _dense_ref(q[j], k[j], v[j], torch.arange(L, device=DEV))
            e_true = ((o[j] - ref).norm() / ref.norm()).item()
            dk, dv = _deq_middle(st, j, smx, cb)
            kq = torch.cat([k[j][:, :HEAD_TOK].float(), dk, k[j][:, rlo:L].float()], 1)
            vq = torch.cat([v[j][:, :HEAD_TOK].float(), dv, v[j][:, rlo:L].float()], 1)
            assert kq.shape[1] == L                     # exact frame: every token once
            G = HQ // NKH
            sc = torch.einsum("hd,htd->ht", q[j].float(), kq.repeat_interleave(G, 0)) * D ** -0.5
            ref_q = torch.einsum("ht,htd->hd", torch.softmax(sc, -1), vq.repeat_interleave(G, 0))
            e_deq = ((o[j] - ref_q).norm() / ref_q.norm()).item()
            assert e_deq < 0.02, (li, j, e_deq)
            errors.append(e_true)
    return errors


def test_attend_vs_dense(run):
    # The dequantized attention comparison above is a per-query correctness
    # bound. Relative error against unquantized attention also includes the
    # intrinsic codec distortion, which varies with query and softmax weights.
    # Check the mean across 16 fixed queries separately for every layer/slot.
    samples = torch.tensor([_attention_errors(run, seed) for seed in range(16)])
    bound = 0.20 if B.VBITS == 4 else (0.30 if B.KBITS == 4 else 0.45)
    print("codec relative error per layer/slot: mean", samples.mean(0).tolist(),
          "max", samples.max(0).values.tolist())
    assert torch.all(samples.mean(0) < bound), samples.mean(0)


@pytest.mark.hopper
def test_original_cuda_single_query_bound():
    # Preserve the original seeded CUDA corpus and its individual-query gate.
    errors = _attention_errors(_make_run(DEV), 1, DEV)
    bound = 0.20 if B.VBITS == 4 else (0.30 if B.KBITS == 4 else 0.45)
    assert max(errors) < bound, errors


def test_rotation_matches_reference_module():
    """The plugin's tensor-core rotation (bf16 sign(H) mma, fp32 accumulate, scale) matches
    ``sealkv.rotation`` up to fp32 summation order: the bf16 outputs
    differ from the fp32 cuBLAS reference in <1e-3 of the elements, by one bf16 ulp,
    and in fp32 the kernel is at least as close to the exact (fp64) rotation."""
    from sealkv import rotation
    torch.manual_seed(3)
    x = (torch.randn(64, NKH, 40, D, device=DEV) * 3).to(torch.bfloat16)
    H, Hi = rotation.matrices(DEV)
    ref = rotation.rotate(x).to(torch.bfloat16)
    y = B.rotate_bf16(x)
    diff = (y != ref)
    assert diff.float().mean().item() < 1e-3, diff.float().mean().item()
    assert ((y.float() - ref.float()).abs() <= ref.float().abs() * 2 ** -7 + 1e-6)[diff].all()
    exact = x.double() @ H.double()
    e_ker = ((y.double() - exact).norm() / exact.norm()).item()
    e_ref = ((ref.double() - exact).norm() / exact.norm()).item()
    assert e_ker <= e_ref * 1.01, (e_ker, e_ref)
    z = B.unrotate_bf16(y).float()
    assert ((z - x.float()).norm() / x.float().norm()).item() < 5e-3
    xp = x[0].permute(1, 0, 2)
    assert torch.equal(B.rotate_bf16(xp), B.rotate_bf16(xp.contiguous()))


def test_rot_write_matches_rotate(run):
    """rot_qkv (fused q/k/v rotation + ring scatter) gives the same bits as rotate_bf16,
    lands in ring row (L-1-128) % 256 of the row's SLOT (a permuted slot order here) and
    touches nothing else (L >= 384: no sink write)."""
    pool = run["pool"]
    N = run["N"]
    torch.manual_seed(4)
    q = torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16)
    k = torch.randn(N, NKH, D, device=DEV).to(torch.bfloat16)
    v = torch.randn(N, NKH, D, device=DEV).to(torch.bfloat16)
    L0 = pool.b["L"].clone()
    rk_orig, rv_orig = pool.b["ring_k"].clone(), pool.b["ring_v"].clone()
    sk_orig = pool.b["sink_k"].clone()
    rk0, rv0 = rk_orig.clone(), rv_orig.clone()
    slots = torch.tensor([2, 0, 1], dtype=torch.int32, device=DEV)
    qr = torch.empty_like(q)
    pool.rot_write(0, slots, N, q, k, v, qr)              # layer 0: L += 1 then write
    exp_L = L0.clone(); exp_L[[2, 0, 1]] += 1
    assert torch.equal(pool.b["L"], exp_L)
    assert torch.equal(qr, B.rotate_bf16(q))
    kr, vr = B.rotate_bf16(k), B.rotate_bf16(v)
    for n in range(N):
        j = int(slots[n])
        row = (int(pool.b["L"][j]) - 1 - HEAD_TOK) % TAIL_TOK
        assert torch.equal(pool.b["ring_k"][0, j, :, row], kr[n])
        assert torch.equal(pool.b["ring_v"][0, j, :, row], vr[n])
        rk0[0, j, :, row] = kr[n]; rv0[0, j, :, row] = vr[n]
    assert torch.equal(pool.b["ring_k"], rk0) and torch.equal(pool.b["ring_v"], rv0), \
        "rot_write touched rows other than the target slots"
    assert torch.equal(pool.b["sink_k"], sk_orig)
    pool.b["L"].copy_(L0)
    pool.b["ring_k"].copy_(rk_orig); pool.b["ring_v"].copy_(rv_orig)


def test_attend_exact_frame_small_L():
    """L = 384 (no middle at all) and L = 390 (32 sealed rows exposed, ragged ring):
    the kernel attends tokens [0, L) exactly once."""
    cb = _cb()
    torch.manual_seed(5)
    pool = SealKVPool(1, 2, 1400, NKH, D, HQ, DEV)
    st = pool.layers[0]
    Ls = [384, 390]
    k = torch.randn(2, NKH, 390, D, device=DEV).to(torch.bfloat16)
    v = torch.randn(2, NKH, 390, D, device=DEV).to(torch.bfloat16)
    for j in range(2):
        st.prefill_store(j, B.rotate_bf16(k[j, :, :Ls[j]]), B.rotate_bf16(v[j, :, :Ls[j]]), cb)
    assert pool.b["L"].tolist()[:2] == Ls and pool.b["s"].tolist()[:2] == [31, 37]
    q = torch.randn(2, HQ, D, device=DEV).to(torch.bfloat16)
    cfg = (32, 2, 12)
    op, lse, ptab, obuf, _ = B._scratch(DEV, 2, NKH, HQ, D, cfg)
    o = B.unrotate_bf16(st.attend(B.rotate_bf16(q), pool.ident[:2], 2, cb, D ** -0.5, cfg,
                                  op, lse, ptab, obuf[:2])).float()
    for j in range(2):
        L = Ls[j]
        smx, rlo = _frame(L)
        if smx == 0:                       # pure dense frame: bf16 rounding only
            ref = _dense_ref(q[j], k[j], v[j], torch.arange(L, device=DEV))
            e = ((o[j] - ref).norm() / ref.norm()).item()
            assert e < 1e-2, (j, e)
        else:                              # 32 dequantised rows + ragged ring [160, 390)
            dk, dv = _deq_middle(st, j, smx, cb)
            kq = torch.cat([k[j][:, :HEAD_TOK].float(), dk, k[j][:, rlo:L].float()], 1)
            vq = torch.cat([v[j][:, :HEAD_TOK].float(), dv, v[j][:, rlo:L].float()], 1)
            assert kq.shape[1] == L
            G = HQ // NKH
            sc = torch.einsum("hd,htd->ht", q[j].float(), kq.repeat_interleave(G, 0)) * D ** -0.5
            ref = torch.einsum("ht,htd->hd", torch.softmax(sc, -1), vq.repeat_interleave(G, 0))
            e = ((o[j] - ref).norm() / ref.norm()).item()
            assert e < 0.02, (j, e)


def test_rot_qkv_edge_cases():
    """L == 0 (position -1) must land in ring row 127 with no out-of-bounds write and no
    sink write; an unaligned slots slice must not JIT a second kernel variant."""
    from sealkv_vllm import rot_kernels as R
    N, nkh = 8, NKH
    torch.manual_seed(5)
    q = torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16)
    k = torch.randn(N, nkh, D, device=DEV).to(torch.bfloat16)
    v = torch.randn_like(k)
    qr = torch.empty_like(q)
    ring_k = torch.zeros(N + 1, nkh, TAIL_TOK, D, device=DEV, dtype=torch.bfloat16)
    ring_v = torch.zeros_like(ring_k)
    sink_k = torch.zeros(N + 1, nkh, HEAD_TOK, D, device=DEV, dtype=torch.bfloat16)
    sink_v = torch.zeros_like(sink_k)
    L = torch.zeros(N + 1, dtype=torch.int32, device=DEV)
    slots = torch.arange(N + 1, dtype=torch.int32, device=DEV)
    R.rot_qkv(q, k, v, qr, ring_k, ring_v, sink_k, sink_v, L, slots[:N])
    torch.cuda.synchronize()
    row = (-1 - HEAD_TOK) % TAIL_TOK
    assert torch.equal(ring_k[:N, :, row], B.rotate_bf16(k))
    m = torch.ones(TAIL_TOK, dtype=torch.bool, device=DEV); m[row] = False
    assert (ring_k[:N][:, :, m] == 0).all() and (ring_k[N] == 0).all(), "OOB write"
    assert (sink_k == 0).all(), "sink written for position -1"

    def nvariants():
        c = getattr(R._rot_qkv, "device_caches", None)
        return len(c[0][0]) if c is not None else len(R._rot_qkv.cache[0])
    n0 = nvariants()
    L.fill_(384)
    R.rot_qkv(q[:N - 1], k[:N - 1], v[:N - 1], qr[:N - 1], ring_k, ring_v, sink_k, sink_v, L,
              slots[1:N])
    torch.cuda.synchronize()
    assert nvariants() == n0, "unaligned slots slice triggered a Triton recompile"


def test_seal_mean_kernel_bitwise_vs_codec():
    """seal_kernels.seal_mean (one Triton launch: 16-row ring gather, INT4 block mean,
    packed 36-word record, token residual) must be BITWISE the torch codec path for the
    row r = L-354 of every slot, including zero / constant / one-channel-dominated blocks,
    ties, contexts < 354 (trash row) and slots in permuted order; other records untouched."""
    from sealkv_vllm import seal_kernels as SK
    nL, N = 4, 6
    pool = SealKVPool(nL, 9, 2048, NKH, D, HQ, DEV)
    b = pool.b
    torch.manual_seed(0)
    res = torch.empty(2, nL, N, NKH, D, device=DEV, dtype=torch.float32)
    slots = torch.tensor([2, 7, 3, 5, 4, 6], dtype=torch.int32, device=DEV)
    for trial in range(4):
        if trial == 0:
            rk = (torch.randn(nL, pool.nslot, NKH, TAIL_TOK, D, device=DEV)
                  * torch.rand(nL, pool.nslot, NKH, 1, D, device=DEV) * 30
                  + torch.randn(nL, pool.nslot, NKH, 1, D, device=DEV) * 20).to(torch.bfloat16)
            rv = (torch.randn(nL, pool.nslot, NKH, TAIL_TOK, D, device=DEV) * 0.05 + 3.0).to(torch.bfloat16)
            rk[0, 2, 0, :64] = 0                       # zero block -> mus = 0, u = 8
            rv[1, 7, 1, :64] = 2.5                     # constant block
            rk[2, 3, 0, :64, 7] = 1000.0               # one dominant channel
            rv[3, 5, 1, 16:32] = 0.5                   # exact-tie candidates
            rows = [0, 15, 16, 17, -1, pool.SM + 100]  # -1 / past SM: trash
        else:
            rk = (torch.randn(nL, pool.nslot, NKH, TAIL_TOK, D, device=DEV)
                  * (10 ** (torch.rand(nL, pool.nslot, NKH, 1, D, device=DEV) * 4 - 2))).to(torch.bfloat16)
            rv = (torch.randn(nL, pool.nslot, NKH, TAIL_TOK, D, device=DEV) * 0.3
                  + torch.randn(nL, pool.nslot, NKH, 1, D, device=DEV)).to(torch.bfloat16)
            rows = torch.randint(0, 1500, (N,)).tolist()
        b["ring_k"].copy_(rk); b["ring_v"].copy_(rv)
        b["L"].zero_()
        b["L"][slots.long()] = torch.tensor([r + SEAL_LAG + 1 for r in rows], dtype=torch.int32, device=DEV)
        b["mid_mean"].fill_(-7)
        SK.seal_mean(b["ring_k"], b["ring_v"], b["L"], b["mid_mean"], res, slots, N)
        got_rows = SK.seal_rows(b["L"], slots, N, pool.SM).tolist()
        recs = b["mid_mean"].view(nL, -1, 36)
        touched = []
        for n in range(N):
            r, j = rows[n], int(slots[n])
            trash = r < 0 or r >= pool.SM
            assert got_rows[n] == (pool.SM - 1 if trash else r)
            rb = pool.NBLK - 1 if trash else r // BLOCK
            touched.append((j * NKH + torch.arange(NKH)) * pool.NBLK + rb)
            if trash:
                continue
            blk0 = r - (r & 15); tok = r & 15
            rr = torch.arange(blk0, blk0 + 16, device=DEV) % TAIL_TOK
            for li in range(nL):
                kb = b["ring_k"][li, j][:, rr]; vb = b["ring_v"][li, j][:, rr]     # [nkh, 16, D]
                u_k, mus_k, muh_k = codec.int4_block_mean(kb)
                u_v, mus_v, muh_v = codec.int4_block_mean(vb)
                assert torch.equal(b["mid_mean"][li, j, :, rb], codec.pack_mean_records(u_k, u_v, mus_k, mus_v)), (trial, n, li)
                assert torch.equal(res[0, li, n], kb[:, tok].float() - muh_k), (trial, n, li)
                assert torch.equal(res[1, li, n], vb[:, tok].float() - muh_v), (trial, n, li)
        keep = torch.ones(recs.shape[1], dtype=torch.bool, device=DEV)
        keep[torch.cat(touched).to(DEV)] = False
        assert (recs[:, keep] == -7).all(), "seal_mean wrote outside its records"


def test_short_context_decode_matches_dense():
    """Prompts shorter than 384 tokens through the decode path (no host
    branch): the kernel's frame is all-dense until L >= 384 (sink fills during decode for
    p < 128), then sealed middle + circular ring; every step is checked against fp32
    attention over ALL tokens exactly once (dequantised middle once one is exposed), and
    the counters land exactly on the steady state (s = L - 353)."""
    torch.manual_seed(11)
    nL, N, maxL = 2, 1, 1024
    pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
    cb = B._codebook(DEV)
    impl = _impl(pool, N)
    slots = pool.ident[:1]
    for L0 in (1, 100, 200, 360):
        Lmax = 460
        k_all = torch.randn(nL, NKH, Lmax, D, device=DEV).to(torch.bfloat16)
        v_all = torch.randn(nL, NKH, Lmax, D, device=DEV).to(torch.bfloat16)
        for li, st in enumerate(pool.layers):
            st.prefill_store(0, B.rotate_bf16(k_all[li, :, :L0]), B.rotate_bf16(v_all[li, :, :L0]), cb)
        assert int(pool.b["L"][0]) == L0 and int(pool.b["s"][0]) == max(0, L0 - SEAL_LAG)
        worst = 0.0
        for L in range(L0 + 1, Lmax + 1):
            p = L - 1
            q = torch.randn(1, HQ, D, device=DEV).to(torch.bfloat16)
            out = torch.empty(1, HQ, D, dtype=torch.bfloat16, device=DEV)
            for li, st in enumerate(pool.layers):
                impl._decode_rows(st, cb, q, k_all[li, :, p].unsqueeze(0), v_all[li, :, p].unsqueeze(0),
                                  1, out, 0, slots)
                if li == nL - 1:
                    smx, rlo = _frame(L)
                    if smx == 0:
                        ref = _dense_ref(q[0], k_all[li], v_all[li], torch.arange(L, device=DEV))
                        tol = 0.02
                    else:
                        dk, dv = _deq_middle(st, 0, smx, cb)
                        kq = torch.cat([k_all[li][:, :HEAD_TOK].float(), dk, k_all[li][:, rlo:L].float()], 1)
                        vq = torch.cat([v_all[li][:, :HEAD_TOK].float(), dv, v_all[li][:, rlo:L].float()], 1)
                        assert kq.shape[1] == L
                        G = HQ // NKH
                        sc = torch.einsum("hd,htd->ht", q[0].float(), kq.repeat_interleave(G, 0)) * impl.scale
                        ref = torch.einsum("ht,htd->hd", torch.softmax(sc, -1), vq.repeat_interleave(G, 0))
                        tol = 0.02
                    e = ((out[0].float() - ref).norm() / ref.norm()).item()
                    worst = max(worst, e)
                    assert e < tol, f"L0={L0} L={L}: rel err {e}"
            assert int(pool.b["L"][0]) == L
            assert int(pool.b["s"][0]) == max(0, L - SEAL_LAG), (L, int(pool.b["s"][0]))
        print(f"L0={L0}: worst rel err {worst:.4f}")


def test_slot_lifecycle():
    """Slot assignment keyed by first block id, reuse of a live key, free on finish, LUT
    gather incl. the padding id -1 -> dummy, reclaim of absent keys, exhaustion error."""
    pool = SealKVPool(1, 3, 1024, NKH, D, HQ, DEV)
    pool.init_lut(64)
    assert pool.slot_for_key(5) == 0 and pool.slot_for_key(9) == 1 and pool.slot_for_key(12) == 2
    assert pool.slot_for_key(5) == 0                        # live key -> same slot
    assert pool.free_key(9) == 1 and pool.free_key(9) is None
    assert pool.slot_for_key(20) == 1                       # freed slot recycled
    got = pool.slots_of(torch.tensor([5, 20, 12, -1, 33], dtype=torch.int32, device=DEV)).tolist()
    assert got == [0, 1, 2, pool.dummy, pool.dummy], got
    # no free slot: a key absent from the live set is reclaimed
    assert pool.slot_for_key(30, live_keys={5, 20}) == 2
    assert pool.slots_of(torch.tensor([12], dtype=torch.int32, device=DEV)).tolist() == [pool.dummy]
    with pytest.raises(RuntimeError):
        pool.slot_for_key(31, live_keys={5, 20, 30})


def test_graph_replay_matches_eager():
    """One decode step (rotation + slot writes + cross-layer seal + kernel) captured in a
    CUDA graph replays bitwise like eager execution, also after the slot tensor, the
    lengths and the inputs change between replays, and with a padding row on the dummy
    slot (whose L stays 0 and whose stores nothing live reads)."""
    torch.manual_seed(21)
    nL, N, maxL = 2, 4, 1400
    cb = _cb()

    def fresh_pool():
        pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
        for st in pool.layers:
            st.cfg = (32, 2, 12)
        return pool
    L0 = [600, 900, 400, 500]
    k = [torch.randn(N, NKH, 1000, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
    v = [torch.randn(N, NKH, 1000, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
    pool_g, pool_e = fresh_pool(), fresh_pool()
    for pool in (pool_g, pool_e):
        for j in range(N):
            for li in range(nL):
                pool.layers[li].prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]]),
                                              B.rotate_bf16(v[li][j, :, :L0[j]]), cb)
    imp_g, imp_e = _impl(pool_g, N), _impl(pool_e, N)
    # static buffers for the graph
    slots_s = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEV)
    q_s = [torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]
    k_s = [torch.zeros(N, NKH, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]
    v_s = [torch.zeros(N, NKH, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]
    out_g = [torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]

    def step(imp, pool, outs, slots, qs, ks, vs):
        for li, st in enumerate(pool.layers):
            imp._decode_rows(st, cb, qs[li], ks[li], vs[li], N, outs[li], 0, slots)

    # warm up (Triton compiles) then capture on a side stream
    step(imp_g, pool_g, out_g, slots_s, q_s, k_s, v_s)
    # undo the warm-up's state change by rebuilding pool_g identically
    pool_g = fresh_pool()
    for j in range(N):
        for li in range(nL):
            pool_g.layers[li].prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]]),
                                            B.rotate_bf16(v[li][j, :, :L0[j]]), cb)
    imp_g = _impl(pool_g, N)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step(imp_g, pool_g, out_g, slots_s, q_s, k_s, v_s)
    torch.cuda.synchronize()
    # the capture itself must not have run anything: state equals the eager pool's
    for key in ("L", "s", "ring_k", "mid_kc", "mid_mean"):
        assert torch.equal(pool_g.b[key], pool_e.b[key]), key
    L = list(L0)
    orders = [[0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]
    for rep, order in enumerate(orders):
        rows = order                                   # batch row n holds slot order[n]
        for li in range(nL):
            q_s[li].copy_(torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16))
            k_s[li].copy_(torch.stack([k[li][j, :, L[j]] for j in rows]))
            v_s[li].copy_(torch.stack([v[li][j, :, L[j]] for j in rows]))
        slots_s.copy_(torch.tensor(rows, dtype=torch.int32, device=DEV))
        g.replay()
        out_e = [torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]
        step(imp_e, pool_e, out_e, slots_s.clone(), q_s, k_s, v_s)
        torch.cuda.synchronize()
        for li in range(nL):
            assert torch.equal(out_g[li], out_e[li]), (rep, li)
        for key in ("L", "s", "ring_k", "ring_v", "sink_k", "mid_kc", "mid_vc", "mid_ks", "mid_vs", "mid_mean"):
            assert torch.equal(pool_g.b[key], pool_e.b[key]), (rep, key)
        for j in rows:
            L[j] += 1
    # padding row: dummy slot in the batch, other rows unaffected, dummy L stays 0
    rows = [1, pool_g.dummy, 3, pool_g.dummy]
    snap = {key: pool_e.b[key].clone() for key in ("ring_k", "mid_kc", "mid_mean")}
    for li in range(nL):
        k_s[li].copy_(torch.stack([k[li][j if j != pool_g.dummy else 0, :, L[j] if j != pool_g.dummy else 0] for j in rows]))
        v_s[li].copy_(torch.stack([v[li][j if j != pool_g.dummy else 0, :, L[j] if j != pool_g.dummy else 0] for j in rows]))
    slots_s.copy_(torch.tensor(rows, dtype=torch.int32, device=DEV))
    g.replay()
    out_e = [torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]
    step(imp_e, pool_e, out_e, slots_s.clone(), q_s, k_s, v_s)
    torch.cuda.synchronize()
    for li in range(nL):
        assert torch.equal(out_g[li][[0, 2]], out_e[li][[0, 2]])
    assert int(pool_g.b["L"][pool_g.dummy]) == 0 and int(pool_e.b["L"][pool_e.dummy]) == 0
    for key in ("ring_k", "mid_kc", "mid_mean"):
        # slots 0 and 2 (not in this batch) are untouched by the padded step
        assert torch.equal(pool_e.b[key][:, [0, 2]], snap[key][:, [0, 2]]), key
