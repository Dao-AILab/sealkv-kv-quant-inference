"""Parity between ``sealkv_hf`` (the PyTorch reference quantizer) and (1) the served codec (``sealkv.codec``) and
(2) recorded golden outputs of the reference CPTC block codec.

(1): ``sealkv_hf.block_codec.encode_symbols`` (called through ``_cptc_block_rotated`` with
the served system's own computed mean) must produce trellis codes bitwise equal to
``sealkv.codec.seal_blocks`` on the same rotated block. The dequantized values need not match
bitwise: the served codec stores the per-token scale as BF16 (lossy), while sealkv_hf keeps
it FP32 throughout. The trellis codes are unaffected and must be
identical.

(2): golden fixtures (``tests/fixtures/hf_codec_parity.json``) record a SHA-256 digest of the
``_cptc_block_rotated`` output on a fixed synthetic already-rotated block, for K in (2, 3, 4)
at T=128 and K=4 at T=64. The test regenerates the same input from the recorded seed and never
imports the reference implementation. For (K, T) in ``{(2, 128), (4, 128)}`` (the ``cuda``
trellis backend, bit-exact against the CPTC fp16 arithmetic) the digest must match exactly.
For (K, T) in ``{(3, 128), (4, 64)}`` (the ``reference`` backend, which searches the exact
minimum-cost tail-biting path rather than replicating the fp16 rounding), a small fraction of
elements may differ on near-tied rows, so the test checks that the fraction stays under a
ceiling instead.
"""
from __future__ import annotations

import base64
import json
import os

import pytest
import torch

from sealkv import codebook, codec
from sealkv_hf.block_codec import _cptc_block_rotated, encode_symbols
from sealkv_hf.quantizer import SimConfig, TrellisQuantizer

pytestmark = pytest.mark.gpu

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "hf_codec_parity.json")

# Maximum mismatch fraction for the reference-backend cases. The ceiling at T=64 is higher
# because near-ties are more frequent at the shorter block length.
_MISMATCH_CEILING = {(3, 128): 0.05, (4, 64): 0.20}


def _make_block(T: int, seed: int) -> torch.Tensor:
    """Fixed synthetic block: 14/16 plain N(0,1), 1/16 outlier (x4), 1/16 a 0.5-spaced
    tie-heavy grid, from a CPU generator."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_out, n_tie = 1, 1
    n_plain = 16 - n_out - n_tie
    plain = torch.randn(1, 2, n_plain, T, generator=g)
    outlier = torch.randn(1, 2, n_out, T, generator=g) * 4.0
    grid = torch.randint(-6, 7, (1, 2, n_tie, T), generator=g).to(torch.float32) * 0.5
    return torch.cat([plain, outlier, grid], dim=2)


def _fixture_cases():
    with open(FIXTURE) as f:
        return json.load(f)


def test_codes_bitwise_equal_to_served_codec():
    """``_cptc_block_rotated(..., external_mean=served mu_hat)`` produces codes bitwise
    equal to ``sealkv.codec.seal_blocks`` on the same rotated block."""
    torch.manual_seed(0)
    cfg = SimConfig(L=10, K=4, T=128, seed=0)
    k_q = TrellisQuantizer(cfg, head_dim=128)
    cb = codebook.load_codebook()

    xblk = torch.randn(1, 2, 16, 128, dtype=torch.float32).cuda()
    ref = codec.seal_blocks(xblk, cb.cuda())
    mu_hat = ref["mu_hat"]

    base_expected = xblk.to(torch.float32) - mu_hat.unsqueeze(-2)
    sym_sim = encode_symbols(k_q, base_expected)
    sym_codec = codec.unpack_natural(ref["codes"])
    assert torch.equal(sym_sim, sym_codec)

    # The quantizer's rotation is the same transform as sealkv.rotation: inverse then apply
    # recovers the input.
    assert torch.allclose(k_q.rotation.apply(k_q.rotation.inverse(xblk)), xblk, atol=1e-4)

    # The full round trip is finite and close to, but not bitwise equal to, the served
    # codec's dequantized output (see the module docstring).
    out = _cptc_block_rotated(k_q, xblk, block_mean=True, external_mean=mu_hat.unsqueeze(-2))
    served_dq = codec.dequant_blocks(ref["codes"], ref["scale"], ref["u"], ref["mus"], cb.cuda())
    assert torch.isfinite(out).all()
    assert (out - served_dq).abs().max().item() < 0.05  # BF16-scale-quantization-sized gap


@pytest.mark.parametrize("key", ["K2_T128", "K3_T128", "K4_T128", "K4_T64"])
def test_golden_fixture_matches_golden(key):
    cases = _fixture_cases()
    rec = cases[key]
    K, T, seed, head_dim = rec["K"], rec["T"], rec["seed"], rec["head_dim"]
    block = _make_block(T, seed).cuda()
    q = TrellisQuantizer(SimConfig(L=10, K=K, T=T, seed=0), head_dim=head_dim)
    with torch.no_grad():
        out = _cptc_block_rotated(q, block, block_mean=True)
    if rec["backend"] == "cuda":
        import hashlib
        digest = hashlib.sha256(out.to(torch.float32).cpu().numpy().tobytes()).hexdigest()
        assert digest == rec["digest_sha256"], (K, T, "expected bitwise equality (cuda backend)")
    else:
        import numpy as np
        arch = np.frombuffer(base64.b64decode(rec["values_f32_b64"]), dtype=np.float32).reshape(rec["shape"])
        mine = out.to(torch.float32).cpu().numpy()
        n_mismatch = int((np.abs(mine - arch) > 1e-6).sum())
        frac = n_mismatch / arch.size
        ceiling = _MISMATCH_CEILING[(K, T)]
        assert frac <= ceiling, f"{key}: {n_mismatch}/{arch.size} ({frac:.1%}) exceeds ceiling {ceiling:.0%}"
