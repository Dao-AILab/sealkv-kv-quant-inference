"""Unit tests for the K2V2 codec (sealkv/codec3.py): the 2-bit K role's packing, its trellis
states, and its agreement with the K4 and V2 codecs."""
import hashlib
import json
import os

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv import codec as codec4
from sealkv import codec2, codec3

pytestmark = pytest.mark.gpu

DEV = "cuda"
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def CB():
    return cb_mod.load_codebook().to(DEV).contiguous()


def rand_sym(*shape, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 4, (*shape, 128), generator=g, dtype=torch.uint8).to(DEV)


# ---------------------------------------------------------------- packing
def test_pack_unpack_roundtrip():
    sym = rand_sym(7, 16, seed=1)
    w = codec3.pack_k2(sym)
    assert w.shape == (7, 16, 8) and w.dtype == torch.int32
    assert torch.equal(codec3.unpack_k2(w), sym)


def test_natural_bit_positions():
    """Symbol d must sit at word d//16, bits 2*(d%16)."""
    for d in (0, 1, 7, 15, 16, 17, 31, 64, 111, 126, 127):
        sym = torch.zeros(1, 128, dtype=torch.uint8, device=DEV)
        sym[0, d] = 3
        w = codec3.pack_k2(sym)[0]
        want_word, want_bit = d // 16, 2 * (d % 16)
        assert w[want_word].item() & 0xFFFFFFFF == (3 << want_bit), (d, w.tolist())
        assert (w != 0).sum().item() == 1, (d, w.tolist())


def test_pack_is_a_bijection_on_words():
    g = torch.Generator(device="cpu").manual_seed(5)
    w = torch.randint(-(2 ** 31), 2 ** 31 - 1, (64, 8), generator=g, dtype=torch.int32).to(DEV)
    assert torch.equal(codec3.pack_k2(codec3.unpack_k2(w)), w)


def test_k2_and_v2_carry_the_same_symbols(CB):
    sym = rand_sym(5, 16, seed=2)
    kc, vc = codec3.pack_k2(sym), codec2.pack_v2(sym)
    assert not torch.equal(kc, vc), "the two layouts should NOT coincide"
    assert torch.equal(codec3.k2_from_v2_codes(vc), kc)
    scale = torch.ones(5, 16, dtype=torch.bfloat16, device=DEV)
    mu = torch.zeros(5, 16, 128, device=DEV)
    a = codec3.dequant_tokens_k2(kc, scale, mu, CB)
    b = codec2.dequant_tokens_v2(vc, scale, mu, CB)
    assert torch.equal(a, b)


# ---------------------------------------------------------------- trellis states
def test_state_window_is_the_10_bit_slide():
    sym = rand_sym(3, seed=3)
    st = codec3.state_from_symbols(sym)
    s = sym.to(torch.int64)
    for b in range(3):
        for d in (0, 1, 63, 123, 124, 125, 126, 127):
            want = 0
            for i in range(5):
                want |= int(s[b, (d + i) % 128].item()) << (2 * i)
            assert int(st[b, d].item()) == want, (b, d)


def test_state_wraps_within_the_token():
    sym = torch.zeros(1, 128, dtype=torch.uint8, device=DEV)
    sym[0, 0] = 1
    st = codec3.state_from_symbols(sym)
    assert int(st[0, 124].item()) == (1 << 8), st[0, 120:128].tolist()
    assert int(st[0, 127].item()) == (1 << 2), st[0, 120:128].tolist()
    assert int(st[0, 123].item()) == 0


# ---------------------------------------------------------------- encode / seal
@pytest.mark.parametrize("shape", [(2, 16), (3, 5, 16)])
def test_encode_residual_k2_shapes_and_error(shape, CB):
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(*shape, 128, generator=g).to(DEV)
    codes, scale = codec3.encode_residual_k2(x, CB)
    assert codes.shape == (*shape, 8) and codes.dtype == torch.int32
    assert scale.shape == shape and scale.dtype == torch.bfloat16
    xh = codec3.dequant_tokens_k2(codes, scale, torch.zeros_like(x), CB)
    rel = (xh - x).norm() / x.norm()
    assert rel < 0.75, rel
    assert rel > 0.05, rel


def test_encode_k2_matches_v2_symbols_exactly(CB):
    """Same Viterbi, same scale protocol: only the packer differs."""
    g = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn(4, 16, 128, generator=g).to(DEV)
    ck, sk = codec3.encode_residual_k2(x, CB)
    cv, sv = codec2.encode_residual_v2(x, CB)
    assert torch.equal(sk, sv)
    assert torch.equal(codec3.unpack_k2(ck), codec2.unpack_v2(cv))


def test_seal_blocks_k2_mean_is_byte_identical_to_k4(CB):
    g = torch.Generator(device="cpu").manual_seed(13)
    x = (torch.randn(3, 16, 128, generator=g) * 0.4 + 2.0).to(DEV)
    s2 = codec3.seal_blocks_k2(x, CB)
    u4, mus4, mu4 = codec4.int4_block_mean(x)
    assert torch.equal(s2["u"], u4) and torch.equal(s2["mus"], mus4)
    assert torch.equal(s2["mu_hat"], mu4)


def test_seal_blocks_k2_reconstruction(CB):
    g = torch.Generator(device="cpu").manual_seed(17)
    x = (torch.randn(2, 16, 128, generator=g) * 0.4 + 1.5).to(DEV)
    s = codec3.seal_blocks_k2(x, CB)
    xh = codec3.dequant_blocks_k2(s["codes"], s["scale"], s["u"], s["mus"], CB)
    rel = ((xh - x).norm() / x.norm()).item()
    assert rel < 0.35, rel


def _row_sha256(row: torch.Tensor) -> str:
    return hashlib.sha256(row.contiguous().cpu().numpy().tobytes()).hexdigest()


def test_seal_blocks_k2_matches_golden_fixture(CB):
    """``tests/fixtures/codec_k2v2.json`` (see tests/fixtures/README.md): the K role's residual
    codes must match the recorded reference bitwise per row, or within a 5% cost tolerance on
    near-ties, for the same 8 fixed-seed blocks."""
    with open(os.path.join(FIXTURES, "codec_k2v2.json")) as f:
        d = json.load(f)
    g = torch.Generator(device=DEV).manual_seed(d["seed"])
    x = torch.randn(8, 16, 128, generator=g, device=DEV)
    x = x + 3.0 * torch.randn(8, 1, 128, generator=g, device=DEV)
    x = x.to(torch.bfloat16)
    assert list(x.shape) == d["shape"]

    out = codec3.seal_blocks_k2(x, CB)
    assert _row_sha256(out["u"]) == d["u_sha256"]
    assert _row_sha256(out["mus"].view(torch.int16)) == d["mus_sha256"]

    codes_mine = out["codes"].reshape(-1, 8)
    row_match = [_row_sha256(codes_mine[i]) == d["k_codes_row_sha256"][i]
                for i in range(codes_mine.shape[0])]
    xh = codec3.dequant_tokens_k2(out["codes"], out["scale"],
                                  out["mu_hat"].unsqueeze(-2).expand(*out["codes"].shape[:-1], 128), CB)
    cost_mine = ((xh - x.to(torch.float32)) ** 2).sum(dim=-1).reshape(-1)
    cost_ref = torch.tensor(d["cost_k"], device=DEV)
    rel_gap = ((cost_ref - cost_mine) / cost_mine.clamp_min(1e-6)).abs()
    mismatch = [i for i, ok in enumerate(row_match) if not ok]
    print(f"\ncodec_k2v2 golden fixture: {len(row_match) - len(mismatch)}/{len(row_match)} "
         f"rows bitwise")
    assert not mismatch or (rel_gap[mismatch] < 0.05).all()


def test_bytes_per_token_head():
    """77 B/token/head: 8 K words + 8 V words + 2 + 2 B of scales + 144/16 B of mean record."""
    b = codec3.KWORDS * 4 + codec2.VWORDS * 4 + 2 + 2 + 144 // 16
    assert b == 77, b
    assert 512 / b > 6.6
