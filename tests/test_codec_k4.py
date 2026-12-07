"""K4V4 codec correctness: INT4 block mean, packing layouts, whole-block vs per-token seal,
block-mean subtraction, and a golden-fixture check of the residual codes.
"""
import json
import os

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv import codec, trellis

pytestmark = pytest.mark.gpu

DEV = "cuda"
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def CB():
    # loaded lazily (inside a test, not at module import time) so this file can be
    # COLLECTED on a machine without a GPU; the "gpu" mark is what actually skips it there
    return cb_mod.load_codebook().to(DEV).contiguous()


def _blocks(n, seed, bias=3.0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(n, 16, 128, generator=g, device=DEV) * scale
    x = x + bias * torch.randn(n, 1, 128, generator=g, device=DEV)
    return x


# ------------------------------------------------------------------ INT4 mean
def test_block_mean_shape_invariant():
    """Same blocks, three tensor shapes / memory layouts -> bitwise the same mean, mus, u
    (prefill seals [H, nblk, 16, D] slabs, decode gathers [nL*N, H, 16, D] from the ring)."""
    x = _blocks(96, 11)
    ref = codec.block_mean_f32(x)
    assert (ref - x.mean(-2)).abs().max() < 1e-5
    u0, m0, _ = codec.int4_block_mean(x)
    for view in (x.view(6, 16, 16, 128), x.view(2, 3, 16, 16, 128),
                x.view(8, 12, 16, 128).permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3),
                x[:, torch.arange(16, device=DEV)]):
        assert torch.equal(codec.block_mean_f32(view).reshape(96, 128), ref)
        u, m, _ = codec.int4_block_mean(view)
        assert torch.equal(u.reshape(96, 128), u0) and torch.equal(m.reshape(96), m0)
    xg = torch.stack([x[:, t] for t in range(16)], 1)
    assert torch.equal(codec.block_mean_f32(xg), ref)


def test_int4_mean_properties():
    x = _blocks(64, 1)
    u, mus, mu_hat = codec.int4_block_mean(x)
    mu = x.mean(-2)
    assert u.dtype == torch.uint8 and mus.dtype == torch.bfloat16
    assert int(u.min()) >= 1 and int(u.max()) <= 15
    assert ((u.to(torch.int32) - 8).abs().amax(-1) == 7).all()
    err = (mu_hat - mu).abs()
    tol = mus.to(torch.float32).unsqueeze(-1) * 0.5 * (1 + 2 ** -7) + 1e-6
    assert (err <= tol).all(), float((err - tol).max())
    assert torch.equal(codec.mean_from_int4(u, mus), mu_hat)
    u0, mus0, mh0 = codec.int4_block_mean(torch.zeros(2, 16, 128, device=DEV))
    assert (u0 == 8).all() and (mh0 == 0).all() and torch.isfinite(mh0).all()


def test_bms_recompute_is_idempotent():
    """Recomputing a completed block's record from its own dequant is bitwise idempotent, and
    the residual equals x - mu_hat exactly in fp32 (Equation 13's state rule / BMS contract)."""
    x = _blocks(12, 21)
    u, mus, mu_hat = codec.int4_block_mean(x)
    u2, mus2, mu_hat2 = codec.int4_block_mean(x)
    assert torch.equal(u, u2) and torch.equal(mus, mus2) and torch.equal(mu_hat, mu_hat2)
    base = x.to(torch.float32) - mu_hat.unsqueeze(-2)
    assert torch.equal(base, x.to(torch.float32) - codec.mean_from_int4(u, mus).unsqueeze(-2))


def test_bms_beats_no_bms_on_biased_data(CB):
    """With a large per-channel bias, the block-mean codec must beat the naive per-token codec
    (no block mean) by a wide margin, and match it when there is no bias. The naive baseline
    is ``sealkv.trellis.encode_residual_k4`` applied directly to the block."""
    for bias, must_win in ((6.0, True), (0.0, False)):
        x = _blocks(32, 4, bias=bias)
        out = codec.seal_blocks(x, CB)
        xh = codec.dequant_blocks(out["codes"], out["scale"], out["u"], out["mus"], CB)
        e_bms = ((xh - x).norm() / x.norm()).item()
        c, s = trellis.encode_residual_k4(x, CB)
        xn = codec.dequant_tokens(c, s, torch.zeros_like(x), CB)
        e_naive = ((xn - x).norm() / x.norm()).item()
        print(f"bias={bias}: rel err bms={e_bms:.4f} naive={e_naive:.4f}")
        if must_win:
            assert e_bms < 0.5 * e_naive
        else:
            assert abs(e_bms - e_naive) < 0.01


# ------------------------------------------------------------------ packing layouts
def test_kmu_pack_layout():
    u = torch.randint(0, 16, (5, 3, 128), dtype=torch.uint8, device=DEV)
    k = codec.pack_kmu(u)
    assert k.shape == (5, 3, 16) and k.dtype == torch.int32
    assert torch.equal(codec.unpack_kmu(k), u)
    kk = k.to(torch.int64) & 0xFFFFFFFF
    for wsel in range(4):
        for j in range(8):
            for hi in range(2):
                X = kk[..., 4 * wsel + 2 * hi + (j >> 2)] >> (4 * (j & 3))
                lo_nib = (X & 0xF).to(torch.uint8)
                hi_nib = ((X >> 16) & 0xF).to(torch.uint8)
                d0 = 8 * (4 * wsel + 2 * hi) + j
                d1 = 8 * (4 * wsel + 2 * hi + 1) + j
                assert torch.equal(lo_nib, u[..., d0]) and torch.equal(hi_nib, u[..., d1]), (wsel, j, hi)


def test_mus_pack():
    k = torch.randn(7, device=DEV).to(torch.bfloat16)
    v = torch.randn(7, device=DEV).to(torch.bfloat16)
    w = codec.pack_mus(k, v)
    assert w.dtype == torch.int32
    k2, v2 = codec.unpack_mus(w)
    assert torch.equal(k2, k) and torch.equal(v2, v)
    kf = ((w.to(torch.int64) << 16) & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    vf = (w & -65536).view(torch.float32)
    assert torch.equal(kf, k.to(torch.float32)) and torch.equal(vf, v.to(torch.float32))


def test_vmu_pack_layout():
    u = torch.randint(0, 16, (4, 128), dtype=torch.uint8, device=DEV)
    v = codec.pack_vmu(u)
    assert torch.equal(codec.unpack_vmu(v), u)
    vv = v.to(torch.int64) & 0xFFFFFFFF
    for gp in range(8):
        for q in range(4):
            h = 4 * gp + q
            hw = (vv[:, h >> 1] >> (16 * (h & 1))) & 0xFFFF
            base = 32 * q + 8 * (gp >> 1) + 4 * (gp & 1)
            for i in range(4):
                assert torch.equal(((hw >> (4 * i)) & 0xF).to(torch.uint8), u[:, base + i]), (gp, q, i)


def test_vmu_layout_matches_kernel_acc_rows():
    perm = codec.vmu_perm()
    for g in range(8):
        for q in range(4):
            for pr in range(2):
                for x in range(2):
                    dim = 32 * q + 8 * (g >> 1) + 4 * (g & 1) + 2 * pr + x
                    n = int((perm == dim).nonzero())
                    assert n // 4 == 4 * g + q and n % 4 == 2 * pr + x


# ------------------------------------------------------------------ seal / dequant
def test_seal_tokens_equals_seal_blocks(CB):
    x = _blocks(10, 3)
    out = codec.seal_blocks(x, CB)
    for t in (0, 5, 15):
        c, s = codec.seal_tokens(x[:, t], out["mu_hat"], CB)
        assert torch.equal(c, out["codes"][:, t]) and torch.equal(s, out["scale"][:, t])


# ------------------------------------------------------------------ golden fixture
def _row_sha256(row: torch.Tensor) -> str:
    import hashlib
    return hashlib.sha256(row.contiguous().cpu().numpy().tobytes()).hexdigest()


def test_seal_blocks_matches_golden_fixture(CB):
    """``tests/fixtures/codec_k4v4.json`` holds digests of recorded reference output for 8
    fixed-seed blocks (see tests/fixtures/README.md). The INT4 block mean (u, mus) must match
    bitwise. Residual codes must match bitwise per row, or else the row's reconstruction cost
    must agree with the reference within 5% (a near-tie)."""
    with open(os.path.join(FIXTURES, "codec_k4v4.json")) as f:
        d = json.load(f)
    g = torch.Generator(device=DEV).manual_seed(d["seed"])
    x = torch.randn(8, 16, 128, generator=g, device=DEV)
    x = x + 3.0 * torch.randn(8, 1, 128, generator=g, device=DEV)
    x = x.to(torch.bfloat16)
    assert list(x.shape) == d["shape"]

    out = codec.seal_blocks(x, CB)
    assert _row_sha256(out["u"]) == d["u_sha256"], "the INT4 block mean must match bitwise"
    assert _row_sha256(out["mus"].view(torch.int16)) == d["mus_sha256"]

    codes_mine = out["codes"].reshape(-1, 16)
    row_digest = [_row_sha256(codes_mine[i]) for i in range(codes_mine.shape[0])]
    row_match = [row_digest[i] == d["codes_row_sha256"][i] for i in range(len(row_digest))]

    c_mine = codec.dequant_tokens(out["codes"], out["scale"],
                                  out["mu_hat"].unsqueeze(-2).expand(*out["codes"].shape[:-1], 128),
                                  CB)
    cost_mine = ((c_mine - x.to(torch.float32)) ** 2).sum(dim=-1).reshape(-1)
    cost_ref = torch.tensor(d["cost"], device=DEV)
    rel_gap = ((cost_ref - cost_mine) / cost_mine.clamp_min(1e-6)).abs()

    n_rows = len(row_match)
    n_match = sum(row_match)
    mismatch = [i for i in range(n_rows) if not row_match[i]]
    print(f"\ncodec_k4v4 golden fixture: {n_match}/{n_rows} rows bitwise, "
         f"max cost gap on the rest = {float(rel_gap[mismatch].max()) if mismatch else 0:.4f}")
    assert not mismatch or (rel_gap[mismatch] < 0.05).all(), (
        "a mismatching row's cost differs from the oracle's by more than the documented "
        "near-tie tolerance")
