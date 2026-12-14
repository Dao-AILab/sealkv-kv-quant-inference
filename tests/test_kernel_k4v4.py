"""Correctness gate for the K4V4 fused decode kernel (``sealkv/csrc/k4v4_decode.cu``).

Reference = fp32 softmax attention (``tests.reference.dense_attention.fp32_attn``) over
``[dense head | dequantized middle | dense tail]``. The middle is dequantized by
``sealkv.codec.dequant_blocks`` (residual trellis codes times scale, plus the INT4 block mean).
The codec is checked in ``test_codec_k4.py``, so a mismatch here is a kernel bug.

Also covers mean-only probes (residual scale 0, so only the mean term remains), extreme INT4
means, split parity between the balanced (piece plus merge) and direct schedules, every launcher
config, a padded allocation buffer with an explicit ``seqlen``, per-row device ``seq_lens``,
the rotation round trip, and the exact frame for ragged true lengths (including a ``slot_map``
permutation and a zero-length padded row).
"""
from __future__ import annotations

import json
import os

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv import codec, rotation
from sealkv.kernels.k4v4 import alloc_workspace, num_warps, pack_sealkv_middle, sealkv_decode
from tests import _builders as tb
from tests.reference.dense_attention import fp32_attn, relerr

pytestmark = [pytest.mark.gpu, pytest.mark.radeon]

DEV = "cuda"
TOL = tb.TOL
CFGS = tb.CFGS


@pytest.fixture
def CB():
    # Loaded lazily (inside a test, not at module import time) so this file can be COLLECTED
    # on a machine without a GPU; the "gpu" mark is what actually skips it there.
    return cb_mod.load_codebook().to(DEV).contiguous()


@pytest.fixture(autouse=True)
def _cuda_empty_cache_between_tests():
    """Frees PyTorch's CUDA caching-allocator pool after every test in this file: many
    parametrized cases here allocate several-GB tensors, and letting freed blocks pile up
    across dozens of cases in one process can raise a spurious torch.OutOfMemoryError well
    before any single case's own live tensors would exceed the GPU's memory."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.parametrize("SM,B,Hq", [(32, 2, 8), (32, 2, 16), (32, 4, 32), (64, 2, 32), (128, 3, 32), (640, 2, 32),
                                     (2048, 2, 32), (2048, 1, 64), (32384, 1, 32)])
def test_matches_fp32_dequant(CB, SM, B, Hq):
    a = tb.build(CB, B, SM, Hq=Hq, seed=SM * 7 + B)
    ref = tb.reference(a, CB)
    for bal in (False, True):
        e = relerr(tb.run(a, CB, balanced=bal), ref)
        assert e < TOL, f"SM={SM} B={B} Hq={Hq} balanced={bal}: rel-err {e:.3e}"


def test_large_means_dominate(CB):
    """Means 10x the residual: the mean terms carry nearly all of the signal."""
    a = tb.build(CB, 2, 1024, seed=11, bias=6.0, kscale=0.3)
    ref = tb.reference(a, CB)
    e = relerr(tb.run(a, CB, balanced=False), ref)
    # Sanity that the means matter: reference with means zeroed must be far off.
    a0 = dict(a)
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(a["mean"])
    a0["mean"] = codec.pack_mean_records(u_k, u_v, torch.zeros_like(kmus), torch.zeros_like(vmus))
    e0 = relerr(tb.run(a0, CB, balanced=False), ref)
    assert e < TOL and e0 > 0.1, f"with means {e:.3e}, means zeroed {e0:.3e}"


def _mean_only(a, which):
    """Kills the residual (scale 0) so only the block means remain; optionally zeros the K or
    V mean scale to isolate one path."""
    a = dict(a)
    a["ks"] = torch.zeros_like(a["ks"])
    a["vs"] = torch.zeros_like(a["vs"])
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(a["mean"])
    if which == "k":
        vmus = torch.zeros_like(vmus)
    if which == "v":
        kmus = torch.zeros_like(kmus)
    a["mean"] = codec.pack_mean_records(u_k, u_v, kmus, vmus)
    return a


@pytest.mark.parametrize("which", ["k", "v", "kv"])
def test_mean_only_paths(CB, which):
    for SM, B in [(256, 2), (1056, 3)]:
        a = _mean_only(tb.build(CB, B, SM, seed=7 + SM, bias=3.0), which)
        ref = tb.reference(a, CB)
        e = relerr(tb.run(a, CB, balanced=False), ref)
        assert e < TOL, f"{which}-mean only SM={SM} B={B}: rel-err {e:.3e}"


def test_extreme_int4_means(CB):
    """Every nibble at 15 or 1 (u-8 = +-7) with big scales: exercises the 128+u / -136
    cancellation at its largest magnitudes."""
    B, SM = 2, 512
    a = tb.build(CB, B, SM, seed=5)
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(a["mean"])
    g = torch.Generator("cpu").manual_seed(1)
    sign = torch.randint(0, 2, u_k.shape, generator=g).to(DEV)
    u_k = torch.where(sign.bool(), torch.full_like(u_k, 15), torch.full_like(u_k, 1))
    sign = torch.randint(0, 2, u_v.shape, generator=g).to(DEV)
    u_v = torch.where(sign.bool(), torch.full_like(u_v, 15), torch.full_like(u_v, 1))
    kmus = torch.full_like(kmus, 0.5)
    vmus = torch.full_like(vmus, 0.75)
    a["mean"] = codec.pack_mean_records(u_k, u_v, kmus, vmus)
    ref = tb.reference(a, CB)
    e = relerr(tb.run(a, CB, balanced=False), ref)
    assert e < TOL, f"extreme means: rel-err {e:.3e}"


@pytest.mark.hopper
def test_all_cfgs(CB):
    a = tb.build(CB, 2, 1056, seed=3)
    ref = tb.reference(a, CB)
    bad = []
    for cfg in CFGS:
        for bal in (False, True):
            e = relerr(tb.run(a, CB, balanced=bal, cfg=cfg), ref)
            if e >= TOL:
                bad.append((cfg, bal, e))
    assert not bad, bad


def test_split_parity(CB):
    """Balanced (pieces + merge) vs direct: the merge re-associates the softmax sum, so parity
    is fp32-rounding-level, far below TOL. The warp count sets where the (b, h) lines are cut,
    so several configs are tried."""
    a = tb.build(CB, 2, 4096, seed=42)
    o1 = tb.run(a, CB, balanced=False)
    for cfg in [(32, 2, 12), (32, 3, 8), (16, 2, 12), (32, 2, 4)]:
        e = relerr(tb.run(a, CB, balanced=True, cfg=cfg), o1)
        assert e < 2e-3, f"cfg={cfg} parity {e:.3e}"


@pytest.mark.hopper
def test_balanced_geometry(CB):
    """Every warp of the balanced grid must own a contiguous run of at most ``ceil(T/W)``
    stages and every ``(b, h)`` must be reduced exactly once: exercised by shapes whose stage
    totals are not multiples of the warp count, batches smaller than the grid, a ``(b, h)``
    shorter than a run, and a run spanning several ``(b, h)``."""
    cases = [(1, 32, 8, 32), (3, 1056, 8, 32), (5, 992, 4, 8), (64, 32, 8, 32), (2, 8192, 1, 8)]
    for B, SM, Hkv, Hq in cases:
        a = tb.build(CB, B, SM, Hkv=Hkv, Hq=Hq, seed=B * 1000 + SM)
        ref = tb.reference(a, CB)
        for cfg in [(32, 2, 12), (32, 2, 4)]:
            op, lse, ptab = alloc_workspace(B, Hkv, Hq // Hkv, cfg)
            ptab.fill_(-1)
            o = tb.run(a, CB, balanced=True, cfg=cfg, op=op, lse=lse, ptab=ptab)
            e = relerr(o, ref)
            assert e < TOL, f"B={B} SM={SM} Hkv={Hkv} cfg={cfg}: rel-err {e:.3e}"
            pt = ptab.view(B * Hkv, 4).cpu()
            assert (pt[:, 0] >= 0).all() and (pt[:, 1] >= 1).all(), "ptab row never written"
            W = num_warps(cfg)
            assert (pt[:, 0] + pt[:, 1] <= W).all()


def test_padded_buffer_seqlen(CB):
    """``SM_alloc`` > valid ``SM`` (fixed-max buffer): identical to the unpadded run."""
    for SM, PAD, B in [(512, 96, 2), (256, 32, 3), (2016, 64, 2)]:
        a = tb.build(CB, B, SM + PAD, seed=SM + PAD)
        ref_a = dict(a)
        ref_a["kc"] = a["kc"][:, :, :SM].contiguous()
        ref_a["vc"] = a["vc"][:, :, :SM].contiguous()
        ref_a["ks"] = a["ks"][:, :, :SM].contiguous()
        ref_a["vs"] = a["vs"][:, :, :SM].contiguous()
        ref_a["mean"] = a["mean"][:, :, :SM // 16].contiguous()
        o_ref = tb.run(ref_a, CB, balanced=False)
        o_pad = tb.run(a, CB, balanced=False, seqlen=SM + tb.HEAD + tb.TAIL)
        assert torch.equal(o_ref, o_pad), f"padded SM_alloc={SM + PAD} valid={SM} not bit-exact"
        e = relerr(o_pad, tb.reference(ref_a, CB))
        assert e < TOL, e
        ob = tb.run(a, CB, balanced=True, seqlen=SM + tb.HEAD + tb.TAIL)
        assert relerr(ob, o_ref) < 2e-3


def test_device_seq_lens(CB):
    for lens in ([416, 512, 928, 640], [1024, 448], [512, 512, 512]):
        B = len(lens)
        SMmax = max(lens) - tb.HEAD - tb.TAIL
        a = tb.build(CB, B, SMmax, seed=sum(lens))
        sl = torch.tensor(lens, dtype=torch.int32, device=DEV)
        ob = tb.run(a, CB, balanced=False, seqlen=max(lens), seq_lens=sl)
        # Balanced mode spreads the unequal lines across the grid; the fused kernel reads the
        # same per-sequence lengths from the device either way.
        obal = tb.run(a, CB, balanced=True, seqlen=max(lens), seq_lens=sl)
        assert relerr(obal, ob) < 2e-3, f"seq_lens {lens}: balanced vs direct"
        for i, L in enumerate(lens):
            SMi = L - tb.HEAD - tb.TAIL
            ai = {k: v[i:i + 1] for k, v in a.items()}
            for k in ("kc", "vc", "ks", "vs"):
                ai[k] = ai[k][:, :, :SMi].contiguous()
            ai["mean"] = ai["mean"][:, :, :SMi // 16].contiguous()
            oi = tb.run(ai, CB, balanced=False)
            assert torch.equal(ob[i:i + 1], oi), f"seq_lens {lens} row {i} not bit-exact"
            assert relerr(oi, tb.reference(ai, CB)) < TOL


def test_rotation_end_to_end(CB):
    """Rotate q/k/v, seal, decode, un-rotate: equals fp32 attention on the unrotated
    dequantized cache. This uses the real trellis encoder, so the shape is kept small."""
    B, Hkv, Hq, SM = 2, 8, 32, 64
    g = torch.Generator("cpu").manual_seed(77)
    D = tb.D
    S = SM + tb.HEAD + tb.TAIL
    q = (torch.randn(B, Hq, D, generator=g) * 0.3).to(DEV)
    k = (torch.randn(B, Hkv, S, D, generator=g) * 0.4 + torch.randn(B, Hkv, 1, D, generator=g) * 2).to(DEV)
    v = (torch.randn(B, Hkv, S, D, generator=g) * 0.4 + torch.randn(B, Hkv, 1, D, generator=g) * 2).to(DEV)
    qr = rotation.rotate(q.to(torch.bfloat16))
    kr = rotation.rotate(k.to(torch.bfloat16))
    vr = rotation.rotate(v.to(torch.bfloat16))
    a = pack_sealkv_middle(kr[:, :, tb.HEAD:tb.HEAD + SM].contiguous(),
                           vr[:, :, tb.HEAD:tb.HEAD + SM].contiguous(), CB)
    a.update(q=qr, kh=kr[:, :, :tb.HEAD].contiguous(), vh=vr[:, :, :tb.HEAD].contiguous(),
             kt=kr[:, :, tb.HEAD + SM:].contiguous(), vt=vr[:, :, tb.HEAD + SM:].contiguous())
    o = rotation.unrotate(tb.run(a, CB, balanced=True))
    # Unrotated reference: un-rotate the dequantized rotated cache (exact up to bf16).
    kmid, vmid = tb.deq_middle(a, CB)
    Kr = torch.cat([a["kh"].float(), kmid, a["kt"].float()], 2)
    Vr = torch.cat([a["vh"].float(), vmid, a["vt"].float()], 2)
    H, Hinv = rotation.matrices(DEV)
    ref = fp32_attn(q.to(torch.bfloat16), Kr @ Hinv, Vr @ Hinv, D ** -0.5)
    e = relerr(o, ref)
    assert e < TOL, f"rotation e2e rel-err {e:.3e}"


@pytest.mark.parametrize("L", [1, 17, 52, 127, 128, 129, 200, 353, 383, 384, 385, 415, 416, 417, 449, 640, 1000, 1023])
def test_exact_frame_ragged(CB, L):
    """True length ``L`` (any value): the kernel attends sink u sealed middle u circular ring
    = tokens ``[0, L)`` exactly once (no double attention, no garbage row), for ``L < 128``,
    ``L < 384`` (all dense) and ragged ``L >= 384``, in direct and balanced modes and for a
    ``BLOCK_N = 16`` config."""
    B, SM_alloc = 2, 1024
    q, K, V = tb.true_seq(B, L, seed=L)
    a = tb.stores_from_true(K, V, L, SM_alloc, CB, garbage=True, seed=L + 7)
    a["q"] = q
    ref = tb.frame_reference(q, K, V, a, L)
    sl = torch.full((B,), L, dtype=torch.int32, device=DEV)
    for cfg in ((32, 2, 12), (16, 3, 12)):
        for bal in (False, True):
            o = sealkv_decode(q, a["kh"], a["vh"], a["kc"], a["ks"], a["vc"], a["vs"], a["kt"],
                              a["vt"], a["mean"], CB, balanced=bal, cfg=cfg,
                              seqlen=SM_alloc + tb.HEAD + tb.TAIL, seq_lens=sl)
            e = relerr(o, ref)
            assert e < TOL, f"L={L} cfg={cfg} balanced={bal}: rel err {e}"


def test_exact_frame_mixed_batch_and_slot_map(CB):
    """Rows of very different true lengths in one batch (including a zero-length padded row),
    stores addressed through a ``slot_map`` that permutes and skips slots: the output equals
    the identity-mapped run's row (bitwise) and the exact-frame reference; the padded row
    touches nothing."""
    lens = [385, 52, 1000, 0, 129, 640]
    B, SM_alloc = len(lens), 1024
    Lmax = max(lens)
    q, K, V = tb.true_seq(B, Lmax, seed=99)
    per = [tb.stores_from_true(K[i:i + 1], V[i:i + 1], L if L > 0 else 1, SM_alloc, CB, seed=i)
          for i, L in enumerate(lens)]
    ident = {k_: torch.cat([p[k_] for p in per]) for k_ in
             ("kh", "vh", "kt", "vt", "kc", "ks", "vc", "vs", "mean")}
    sl = torch.tensor(lens, dtype=torch.int32, device=DEV)
    refs = []
    for i, L in enumerate(lens):
        if L == 0:
            refs.append(None)
            continue
        pi = dict(per[i])
        refs.append(tb.frame_reference(q[i:i + 1], K[i:i + 1], V[i:i + 1], pi, L))
    # Slot layout: 9 slots, rows -> slots [7, 2, 5, 0, 8, 3]; unused slots hold junk.
    slots = [7, 2, 5, 0, 8, 3]
    NS = 9
    g = torch.Generator("cpu").manual_seed(5)
    st = {}
    for k_ in ident:
        shp = (NS,) + tuple(ident[k_].shape[1:])
        if ident[k_].dtype == torch.int32:
            st[k_] = torch.randint(-2**31, 2**31 - 1, shp, dtype=torch.int32, device=DEV)
        else:
            st[k_] = (torch.randn(*shp, generator=g) * 50).to(torch.bfloat16).to(DEV)
        st[k_][slots] = ident[k_]
    seq_slots = torch.full((NS,), 777, dtype=torch.int32, device=DEV)  # junk lengths on unused slots
    seq_slots[slots] = sl
    smap = torch.tensor(slots, dtype=torch.int32, device=DEV)
    for bal in (False, True):
        o_id = sealkv_decode(q, ident["kh"], ident["vh"], ident["kc"], ident["ks"], ident["vc"],
                             ident["vs"], ident["kt"], ident["vt"], ident["mean"], CB,
                             balanced=bal, seqlen=SM_alloc + tb.HEAD + tb.TAIL, seq_lens=sl)
        o_sm = sealkv_decode(q, st["kh"], st["vh"], st["kc"], st["ks"], st["vc"], st["vs"],
                             st["kt"], st["vt"], st["mean"], CB, balanced=bal,
                             seqlen=SM_alloc + tb.HEAD + tb.TAIL, seq_lens=seq_slots, slot_map=smap)
        for i, L in enumerate(lens):
            if L == 0:
                continue
            assert torch.equal(o_id[i], o_sm[i]), f"row {i} (L={L}) slot_map != identity, balanced={bal}"
            e = relerr(o_id[i:i + 1], refs[i])
            assert e < TOL, f"row {i} L={L} balanced={bal}: rel err {e}"


def test_pack_sealkv_middle_uses_the_real_encoder(CB):
    """``pack_sealkv_middle`` calls the real trellis encoder through ``codec.seal_blocks``. It
    runs at one block and one KV head because the encoder is slow. Checks the output shapes and
    dtypes, and that dequantization roughly recovers the input."""
    g = torch.Generator("cpu").manual_seed(3)
    kmid = (torch.randn(1, 1, 16, tb.D, generator=g) * 0.4).to(torch.bfloat16).to("cuda")
    vmid = (torch.randn(1, 1, 16, tb.D, generator=g) * 0.4).to(torch.bfloat16).to("cuda")
    out = pack_sealkv_middle(kmid, vmid, CB)
    assert out["kc"].shape == (1, 1, 16, 16) and out["kc"].dtype == torch.int32
    assert out["vc"].shape == (1, 1, 16, 16) and out["vc"].dtype == torch.int32
    assert out["ks"].shape == (1, 1, 16) and out["ks"].dtype == torch.bfloat16
    assert out["mean"].shape == (1, 1, 1, 36) and out["mean"].dtype == torch.int32
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(out["mean"])
    km = codec.dequant_blocks(out["kc"].reshape(1, 1, 1, 16, 16), out["ks"].reshape(1, 1, 1, 16),
                              u_k, kmus, CB)
    vm = codec.dequant_blocks(out["vc"].reshape(1, 1, 1, 16, 16), out["vs"].reshape(1, 1, 1, 16),
                              u_v, vmus, CB)
    assert relerr(km.reshape(1, 1, 16, tb.D), kmid) < 0.5
    assert relerr(vm.reshape(1, 1, 16, tb.D), vmid) < 0.5


# --------------------------------------------------------------------- golden fixture
def _load_fixture():
    path = os.path.join(tb.FIXTURES_DIR, "decode_k4v4.json")
    if not os.path.exists(path):
        pytest.skip(f"{path} not found")
    with open(path) as f:
        return json.load(f)


@pytest.mark.parametrize("i", range(6))
@pytest.mark.hopper
def test_golden_fixture_matches_production_tree(monkeypatch, CB, i):
    """``SEALKV_REDUCE_WIDE=0`` forces the one-warp merge. Output must match the recorded
    reference digest bitwise."""
    d = _load_fixture()
    shape = d["shapes"][i]
    a = tb.build(CB, shape["B"], shape["SM"], seed=shape["seed"])
    # tb.run() itself rolls a["kt"]/a["vt"] from natural to ring order (from a["kc"]'s own
    # length, since no seqlen/seq_lens is passed here) -- do not roll them again first.
    monkeypatch.setenv("SEALKV_REDUCE_WIDE", "0")
    out = tb.run(a, CB, balanced=True)
    got = tb.sha256_of(out)
    assert got == shape["prod_sha256"], (
        f"shape {i} (B={shape['B']}, SM={shape['SM']}): release kernel with "
        f"SEALKV_REDUCE_WIDE=0 does not match the reference digest "
        f"(got diag {out.reshape(-1, out.shape[-1])[0, :8].float().tolist()}, "
        f"fixture diag {shape['diag_prod']})"
    )


@pytest.mark.parametrize("i", range(6))
@pytest.mark.hopper
def test_golden_fixture_matches_fast_tree(CB, i):
    """Default settings (``SEALKV_REDUCE_WIDE`` unset) must match the recorded reference digest
    bitwise, so the wide-merge dispatch and arithmetic have not changed."""
    d = _load_fixture()
    shape = d["shapes"][i]
    a = tb.build(CB, shape["B"], shape["SM"], seed=shape["seed"])
    out = tb.run(a, CB, balanced=True)
    got = tb.sha256_of(out)
    assert got == shape["fast_sha256"], (
        f"shape {i} (B={shape['B']}, SM={shape['SM']}): release kernel at default settings "
        f"does not match the reference digest "
        f"(got diag {out.reshape(-1, out.shape[-1])[0, :8].float().tolist()}, "
        f"fixture diag {shape['diag_fast']})"
    )
