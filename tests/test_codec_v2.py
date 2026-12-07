"""Unit tests for the K4V2 (2-bit V) codec in sealkv/codec2.py: storage permutation round
trip, the trellis-state rule, and reconstruction quality against the 4-bit path."""
import hashlib
import json
import os

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv import codec, codec2

pytestmark = pytest.mark.gpu

DEV = "cuda"
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def CB():
    return cb_mod.load_codebook().to(DEV).contiguous()


def test_storage_perm_is_a_permutation():
    p = codec2.storage_byte_perm()
    assert p.sort().values.equal(torch.arange(32))
    for h in range(16):
        lo, hi = int(p[2 * h]), int(p[2 * h + 1])
        assert lo == (h & 7) + 16 * (h >> 3), (h, lo)
        assert hi == lo + 8, (h, lo, hi)


def test_pack_unpack_roundtrip():
    g = torch.Generator(device=DEV).manual_seed(0)
    sym = torch.randint(0, 4, (7, 128), device=DEV, dtype=torch.uint8, generator=g)
    w = codec2.pack_v2(sym)
    assert w.shape == (7, 8) and w.dtype == torch.int32
    assert torch.equal(codec2.unpack_v2(w), sym)


def test_state_is_the_contiguous_10_bit_window():
    """state[d] must equal bits [2d, 2d+10) of the token's 256-bit little-endian stream."""
    g = torch.Generator(device=DEV).manual_seed(1)
    sym = torch.randint(0, 4, (3, 128), device=DEV, dtype=torch.uint8, generator=g)
    st = codec2.state_from_symbols(sym)
    for r in range(3):
        bits = 0
        for d in range(128):
            bits |= int(sym[r, d]) << (2 * d)
        for d in range(128):
            want = 0
            for i in range(10):
                want |= ((bits >> ((2 * d + i) % 256)) & 1) << i
            assert int(st[r, d]) == want, (r, d, int(st[r, d]), want)


@pytest.mark.parametrize("nb", [1, 5])
def test_seal_dequant_reconstructs(nb, CB):
    """V at 2 bits must reconstruct the block far better than dropping the mean, and the
    INT4 block mean must be bit-identical to the K4 codec's."""
    g = torch.Generator(device=DEV).manual_seed(2)
    x = (torch.randn(2, 3, nb, 16, 128, device=DEV, generator=g) * 0.4
         + torch.randn(2, 3, nb, 1, 128, device=DEV, generator=g) * 2.0).to(torch.bfloat16)
    s2 = codec2.seal_blocks_v2(x, CB)
    s4 = codec.seal_blocks(x, CB)
    assert torch.equal(s2["u"], s4["u"]) and torch.equal(s2["mus"], s4["mus"])
    xh = codec2.dequant_blocks_v2(s2["codes"], s2["scale"], s2["u"], s2["mus"], CB)
    err = (xh - x.float()).norm() / x.float().norm()
    xh4 = codec.dequant_blocks(s4["codes"], s4["scale"], s4["u"], s4["mus"], CB)
    err4 = (xh4 - x.float()).norm() / x.float().norm()
    nomean = codec2.dequant_tokens_v2(s2["codes"], s2["scale"],
                                      torch.zeros(1, device=DEV), CB)
    errn = (nomean - x.float()).norm() / x.float().norm()
    print(f"\n nb={nb}: rel err V2 {err:.4f}  V4 {err4:.4f}  V2-without-mean {errn:.4f}")
    assert err < 0.35, err          # 2-bit trellis on the residual
    assert err4 < err               # 4 bits must beat 2 bits
    assert errn > 3 * err           # the block mean is load-bearing


def _row_sha256(row: torch.Tensor) -> str:
    return hashlib.sha256(row.contiguous().cpu().numpy().tobytes()).hexdigest()


def test_seal_blocks_v2_matches_golden_fixture(CB):
    """``tests/fixtures/codec_k4v2.json`` (see tests/fixtures/README.md): the V role's residual
    codes must match the recorded reference bitwise per row, or within a 5% cost tolerance on
    near-ties, for the same 8 fixed-seed blocks used by the K4V4 golden test."""
    with open(os.path.join(FIXTURES, "codec_k4v2.json")) as f:
        d = json.load(f)
    g = torch.Generator(device=DEV).manual_seed(d["seed"])
    x = torch.randn(8, 16, 128, generator=g, device=DEV)
    x = x + 3.0 * torch.randn(8, 1, 128, generator=g, device=DEV)
    x = x.to(torch.bfloat16)
    assert list(x.shape) == d["shape"]

    out = codec2.seal_blocks_v2(x, CB)
    assert _row_sha256(out["u"]) == d["u_sha256"]
    assert _row_sha256(out["mus"].view(torch.int16)) == d["mus_sha256"]

    codes_mine = out["codes"].reshape(-1, 8)
    row_match = [_row_sha256(codes_mine[i]) == d["v_codes_row_sha256"][i]
                for i in range(codes_mine.shape[0])]
    xh = codec2.dequant_tokens_v2(out["codes"], out["scale"],
                                  out["mu_hat"].unsqueeze(-2).expand(*out["codes"].shape[:-1], 128), CB)
    cost_mine = ((xh - x.to(torch.float32)) ** 2).sum(dim=-1).reshape(-1)
    cost_ref = torch.tensor(d["cost_v"], device=DEV)
    rel_gap = ((cost_ref - cost_mine) / cost_mine.clamp_min(1e-6)).abs()
    mismatch = [i for i, ok in enumerate(row_match) if not ok]
    print(f"\ncodec_k4v2 golden fixture: {len(row_match) - len(mismatch)}/{len(row_match)} "
         f"rows bitwise")
    assert not mismatch or (rel_gap[mismatch] < 0.05).all()


def test_dequant_matches_manual_state_lookup(CB):
    g = torch.Generator(device=DEV).manual_seed(3)
    x = (torch.randn(1, 1, 16, 128, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    s = codec2.seal_blocks_v2(x, CB)
    st = codec2.state_from_symbols(codec2.unpack_v2(s["codes"]))
    want = CB.float()[st] * s["scale"].float().unsqueeze(-1) + s["mu_hat"].unsqueeze(-2)
    got = codec2.dequant_blocks_v2(s["codes"], s["scale"], s["u"], s["mus"], CB)
    assert torch.equal(got, want)
