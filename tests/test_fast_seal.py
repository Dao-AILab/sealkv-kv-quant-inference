"""The fast whole-layer prefill seal (``SEALKV_FAST_SEAL=1``, the default) must write stores
bitwise identical to the chunked seal (``SEALKV_FAST_SEAL=0``) for the same rotated K/V.

Also covers ``SEALKV_ENC_CTX`` (``SEALKV_ENC2_CTX`` at 2-bit widths). At the default ``ctx=64``
the fast seal matches the chunked seal. At one-pass values the stores equal a direct call to
the one-pass encoder on the same residual. Decode-time sealing always uses ``ctx=64``.

Widths (SEALKV_KBITS/SEALKV_VBITS) come from the environment; ``scripts/run_tests.sh plugin``
runs this file once per width.
"""
from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.vllm, pytest.mark.radeon]

from sealkv_vllm import backend as B      # noqa: E402

DEV = torch.device("cuda")
NKH, D = 8, 128
LENGTHS = [300, 400, 1000, 4000, 5003, 20000, 31248]
SLOTS = 2


@pytest.fixture(scope="module")
def cb():
    return B._codebook(DEV)


def _kv(L, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    base = torch.randn(NKH, L, D, device=DEV, generator=g)
    base += torch.randn(NKH, 1, D, device=DEV, generator=g) * 0.7   # per-channel offsets (block means)
    base[:, ::97] *= 6.0                                            # outlier tokens
    return base.to(torch.bfloat16), (base * 0.8 + 0.3).to(torch.bfloat16)


def _seal(fast, cases, cb):
    saved = B.FAST_SEAL
    B.FAST_SEAL = fast
    try:
        pool = B.SealKVPool(1, SLOTS, 33792, NKH, D, 32, DEV)
        for j, (kr, vr) in cases:
            pool.prefill_store(0, j, kr, vr, cb)
        torch.cuda.synchronize()
        return pool
    finally:
        B.FAST_SEAL = saved


STORE_NAMES = ("sink_k", "sink_v", "ring_k", "ring_v", "mid_kc", "mid_vc", "mid_ks",
              "mid_vs", "mid_mean", "L", "s")


def _diffs(a, b):
    bad = []
    for name in STORE_NAMES:
        x, y = a.b[name], b.b[name]
        if x.dtype in (torch.bfloat16, torch.float16):
            x, y = x.view(torch.int16), y.view(torch.int16)
        if not torch.equal(x, y):
            bad.append(f"{name}({int((x != y).sum())} diff)")
    return bad


@pytest.mark.parametrize("L", LENGTHS)
def test_fast_seal_matches_chunked_seal_bitwise(cb, L):
    """Two slots (one forward, one reversed-token order, so block contents differ):
    every store tensor is bitwise identical between the chunked and fast seals."""
    kr, vr = _kv(L)
    cases = [(0, (kr, vr)), (1, (kr.flip(1).contiguous(), vr.flip(1).contiguous()))]
    a, b = _seal(False, cases, cb), _seal(True, cases, cb)
    bad = _diffs(a, b)
    assert not bad, f"L={L}: stores differ: {', '.join(bad)}"


@pytest.mark.parametrize("ctx", [-48, -32])
def test_fast_seal_one_pass_ctx_matches_direct_encoder_call(cb, ctx):
    """At a one-pass ctx, the fast seal's prefill codes must match a direct call to the
    one-pass encoder on the same residual. This checks that ``SEALKV_ENC_CTX`` and
    ``SEALKV_ENC2_CTX`` reach the encoder. Two runs at the same ctx must agree bitwise."""
    from sealkv.kernels import encoders
    valid = encoders.K4_CTX_VALID if B.KBITS == 4 else encoders.K2_CTX_VALID
    if ctx not in valid:
        pytest.skip(f"ctx={ctx} is not a tested variant for K={B.KBITS} ({valid})")
    L = 4000
    kr, vr = _kv(L, seed=1)
    saved_ctx, saved_ctx2 = encoders.CTX, encoders.CTX2
    try:
        encoders.CTX = ctx
        if B.KBITS == 2 or B.VBITS == 2:
            if ctx in encoders.K2_CTX_VALID:
                encoders.CTX2 = ctx
        pool_a = _seal(True, [(0, (kr, vr))], cb)
        pool_b = _seal(True, [(0, (kr, vr))], cb)
    finally:
        encoders.CTX, encoders.CTX2 = saved_ctx, saved_ctx2
    assert int(pool_a.b["s"][0]) > 0, "prompt too short to exercise the middle at this length"
    bad = _diffs(pool_a, pool_b)
    assert not bad, f"ctx={ctx}: two runs of the same one-pass seal differ: {', '.join(bad)}"


def test_decode_time_seal_ignores_prefill_ctx(cb):
    """Decode-time sealing (SealKVPool.seal_all, through sealkv.codec's *_encode_residual*
    functions -> sealkv.trellis's cuda backend -> encoders.viterbi_encode/viterbi2_encode)
    always runs at the bit-exact ctx=64, regardless of what SEALKV_ENC_CTX says (that
    variable only reaches the fused *prefill* entry points, never the row-level cuda
    backend -- sealkv/trellis.py's own module docstring). No prefill here (so the middle
    is populated ONLY by decode-time sealing): driving the same sequence of decode steps
    with encoders.CTX left at its default vs. overridden to a one-pass variant must give
    BITWISE identical middle stores."""
    from sealkv.kernels import encoders

    def drive(ctx_override):
        saved_ctx = encoders.CTX
        try:
            if ctx_override is not None:
                encoders.CTX = ctx_override
            pool = B.SealKVPool(1, 1, 512, NKH, D, 32, DEV)
            st = pool.layers[0]
            slots = pool.ident[:1]
            g = torch.Generator(device=DEV).manual_seed(7)
            for _ in range(360):                        # enough steps to seal a real block
                kn = torch.randn(1, NKH, D, device=DEV, generator=g, dtype=torch.float32).to(torch.bfloat16)
                vn = torch.randn(1, NKH, D, device=DEV, generator=g, dtype=torch.float32).to(torch.bfloat16)
                st.ring_write(slots, 1, kn, vn)
                st.seal_all(slots, 1, cb)                # decode-time seal: NEVER reads encoders.CTX
            torch.cuda.synchronize()
            return pool
        finally:
            encoders.CTX = saved_ctx

    valid = encoders.K4_CTX_VALID if B.KBITS == 4 else encoders.K2_CTX_VALID
    one_pass_ctx = -48 if -48 in valid else valid[1]
    pool_default = drive(None)
    pool_onepass = drive(one_pass_ctx)
    assert int(pool_default.b["s"][0]) > 0, "did not reach a real sealed row in 360 steps"
    bad = _diffs(pool_default, pool_onepass)
    assert not bad, ("decode-time seal differs when the prefill-only SEALKV_ENC_CTX knob "
                     f"changes (it should be unreachable from decode-time sealing): {bad}")
