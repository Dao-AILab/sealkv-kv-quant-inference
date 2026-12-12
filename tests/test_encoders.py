"""Tests for the two prefill CUDA Viterbi encoders (``encode_k4.cu``, ``encode_2bit.cu``):
bit-exact digests against a reference Triton encoder, agreement with the one-pass fp16
emulations, CUDA-graph replay, the fused entry points, and the ``SEALKV_ENC_CTX`` and
``SEALKV_ENC2_CTX`` validation.

The fixtures ``tests/fixtures/encode_{k4,2bit}.json`` hold SHA-256 digests of reference output
(see ``tests/fixtures/README.md``). The test regenerates the same input rows from a CPU
generator, packs its own output the same way, and compares digests.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

encoders = pytest.importorskip("sealkv.kernels.encoders")

from sealkv import codebook as cb_mod  # noqa: E402
from sealkv import codec2, codec3  # noqa: E402
from sealkv import pack as pack_mod  # noqa: E402
from tests.reference import cva_ref, cva2_ref  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.radeon]

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _codebook():
    return cb_mod.load_codebook()


def _regenerate_rows(n_plain: int, n_outlier: int, n_tie: int, T: int, seed: int) -> torch.Tensor:
    """Builds test rows on a CPU generator: plain N(0, 4), outlier rows (x3), and a 0.5-spaced
    tie-heavy grid. Same recipe as ``tests/test_trellis.py``'s ``_regenerate_rows``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    plain = torch.randn(n_plain, T, generator=g) * 2.0
    outlier = torch.randn(n_outlier, T, generator=g) * 2.0 * 3.0
    grid = torch.randint(-8, 9, (n_tie, T), generator=g).to(torch.float32) * 0.5
    return torch.cat([plain, outlier, grid], dim=0)


def _sha256_of_int32_rows(codes: torch.Tensor) -> str:
    return hashlib.sha256(codes.to(torch.int32).cpu().numpy().tobytes()).hexdigest()


def _load(name):
    path = os.path.join(FIXTURES, name)
    if not os.path.exists(path):
        pytest.skip(f"fixture {name} not found")
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------ K4 exact
def test_viterbi_encode_ctx64_matches_triton_digest_gpu():
    """``encoders.viterbi_encode(ctx=64)``, packed with ``sealkv.pack``, must match the recorded
    reference digest for K=4, T=128 on the 65,536-row test mix (14/16 plain, 1/16 outlier x3,
    1/16 tie-heavy grid). Every row must match: there is no near-tie tolerance here."""
    d = _load("encode_k4.json")
    rows = _regenerate_rows(d["n_plain"], d["n_outlier"], d["n_tie"], d["T"], d["seed"]).to("cuda")
    cb = _codebook().to("cuda")
    sym = encoders.viterbi_encode(rows.to(torch.float16).contiguous(), cb, ctx=64)
    codes = pack_mod.pack_nibbles_to_int32(sym)
    digest = _sha256_of_int32_rows(codes)
    assert digest == d["codes_sha256"], (
        f"K4 ctx=64 packed-code digest differs from the recorded Triton oracle digest "
        f"(rows={rows.shape[0]}); diagnostic rows: {d['diagnostic_rows']}")
    for slot, i in enumerate(d["diagnostic_rows"]):
        oracle_row = torch.tensor(d["diagnostic_codes_triton"][slot], dtype=torch.int32, device="cuda")
        assert torch.equal(codes[i], oracle_row), f"K4 ctx=64 row {i} differs from the oracle"


# ------------------------------------------------------------------------------------ K2 exact
def test_viterbi2_encode_ctx64_matches_triton_digest_both_layouts_gpu():
    """``encoders.viterbi2_encode(ctx=64)`` (K2 natural layout, unpacked to symbols) repacked
    with ``sealkv.codec3.pack_k2`` AND ``sealkv.codec2.pack_v2`` vs the two digests the fixture
    recorded (both taken from the SAME oracle symbol rows, packed the two ways) -- 100%
    identical rows for both layouts, on the row mix the fixture recorded. Also exercises the
    compiled extension's own ``layout=1`` (V2 permuted) code path directly, not just the
    unpack/re-pack equivalence ``encoders.viterbi2_encode`` relies on."""
    d = _load("encode_2bit.json")
    rows = _regenerate_rows(d["n_plain"], d["n_outlier"], d["n_tie"], d["T"], d["seed"]).to("cuda")
    cb = _codebook().to("cuda")
    sym = encoders.viterbi2_encode(rows.to(torch.float16).contiguous(), cb, ctx=64)

    codes_k2 = codec3.pack_k2(sym)
    assert _sha256_of_int32_rows(codes_k2) == d["codes_k2_sha256"]

    codes_v2 = codec2.pack_v2(sym)
    assert _sha256_of_int32_rows(codes_v2) == d["codes_v2_sha256"]

    # Exercise the compiled extension's own layout=1 path directly, not only via unpack/re-pack.
    cbw2, vperm = encoders.codebook2(cb)
    raw_v2 = encoders.module2().viterbi2_encode(
        rows.to(torch.float16).contiguous(), cbw2, vperm, 1, encoders.BPS2, 64)
    assert torch.equal(raw_v2, codes_v2), "compiled layout=1 output disagrees with pack_v2(sym)"


# --------------------------------------------------------------------------------- one-pass K4
@pytest.mark.parametrize("E", [32, 40, 48, 64])
def test_viterbi_encode_one_pass_matches_emulation_gpu(E):
    """The one-pass CUDA kernel (``ctx = -E``) vs its exact fp16 emulation
    (``tests.reference.cva_ref.encode_cvah``), on random/outlier/tie-heavy rows: bitwise equal,
    including the rare fallback rows (the row mix here always contains at least a few, per the
    ``how`` codes ``cva_ref`` reports)."""
    torch.manual_seed(0)
    rows = _regenerate_rows(1792, 128, 128, 128, seed=1000 + E).to("cuda")
    cb = _codebook().to("cuda").to(torch.float16)
    sym_cuda = encoders.viterbi_encode(rows.to(torch.float16).contiguous(), cb, ctx=-E)
    sym_ref, how = cva_ref.encode_cvah(rows.to(torch.float16).contiguous(), cb, E)
    same = (sym_cuda.to(torch.int64) == sym_ref).all(dim=1)
    assert bool(same.all()), (
        f"E={E}: {int((~same).sum())}/{rows.shape[0]} rows differ from the emulation "
        f"(fallback rows in this batch: {int((how == 4).sum())})")


# --------------------------------------------------------------------------------- one-pass K2
@pytest.mark.parametrize("E", [32, 48, 64, 96])
def test_viterbi2_encode_one_pass_matches_emulation_gpu(E):
    """The one-pass 2-bit CUDA kernel (``ctx = -E``) vs its exact fp16 emulation
    (``tests.reference.cva2_ref.encode_cva2``): bitwise equal."""
    rows = _regenerate_rows(896, 64, 64, 128, seed=2000 + E).to("cuda")
    cb = _codebook().to("cuda").to(torch.float16)
    sym_cuda = encoders.viterbi2_encode(rows.to(torch.float16).contiguous(), cb, ctx=-E)
    sym_ref, how = cva2_ref.encode_cva2(rows.to(torch.float16).contiguous(), cb, E)
    same = (sym_cuda.to(torch.int64) == sym_ref).all(dim=1)
    assert bool(same.all()), (
        f"E={E}: {int((~same).sum())}/{rows.shape[0]} rows differ from the emulation "
        f"(fallback rows in this batch: {int((how == 4).sum())})")


# ------------------------------------------------------------------------------- in-kernel std
def test_seal_encode_into_in_kernel_std_matches_host_std_one_pass_gpu():
    """``seal_encode_into`` with an empty ``STD`` tensor (row std computed in the kernel, one-pass
    encoder only) gives the same codes and scales as passing the host-computed std. The
    row-level API always normalizes on the host, so the in-kernel path is only reachable
    through the fused entry point, called here at ``ctx=-32``."""
    torch.manual_seed(0)
    R, T = 512, 128
    x = torch.randn(R, T, device="cuda") * 2.0
    std = x.std(dim=-1, unbiased=False).clamp_min(1e-12)
    cb = _codebook().to("cuda")
    cb16, cbw = encoders.codebook(cb)
    G, rin = 1, R
    codes_a = torch.empty(G, rin, 16, dtype=torch.int32, device="cuda")
    scale_a = torch.empty(G, rin, dtype=torch.bfloat16, device="cuda")
    codes_b = torch.empty_like(codes_a)
    scale_b = torch.empty_like(scale_a)
    encoders.module().seal_encode_into(x, std, cb16, cbw, codes_a.view(-1, 16), scale_a.view(-1),
                                       rin, rin, encoders.WARPS, encoders.BPS, -32)
    encoders.module().seal_encode_into(x, torch.empty(0, device="cuda"), cb16, cbw,
                                       codes_b.view(-1, 16), scale_b.view(-1), rin, rin,
                                       encoders.WARPS, encoders.BPS, -32)
    assert torch.equal(codes_a, codes_b), "host std vs in-kernel std: codes differ"
    assert torch.equal(scale_a, scale_b), "host std vs in-kernel std: scales differ"


# ------------------------------------------------------------------------- block_mean_residual
def test_block_mean_residual_matches_codec_int4_block_mean_plus_residual_gpu():
    """``encoders.block_mean_residual`` vs ``sealkv.codec.int4_block_mean`` + the fp32
    residual, computed independently: bitwise-equal ``u``/``mus`` records and fp32 residuals."""
    from sealkv import codec
    torch.manual_seed(0)
    G, nb, T = 4, 3, 128
    x = (torch.randn(G, 16 * nb, T, device="cuda") * 2.0).to(torch.bfloat16)
    x4 = x.reshape(G, nb, 16, T)
    u_ref, mus_ref, mu_hat_ref = codec.int4_block_mean(x4)          # u/mus/mu_hat: one per block
    residual_ref = (x4.to(torch.float32) - mu_hat_ref.unsqueeze(-2)).reshape(G, 16 * nb, T)

    base = torch.empty(G, 16 * nb, T, dtype=torch.float32, device="cuda")
    u = torch.empty(G, nb, T, dtype=torch.uint8, device="cuda")
    mus = torch.empty(G, nb, dtype=torch.bfloat16, device="cuda")
    encoders.block_mean_residual(x, nb, base, u, mus)

    assert torch.equal(u, u_ref)
    assert torch.equal(mus, mus_ref)
    assert torch.equal(base, residual_ref)


# ------------------------------------------------------------------------------ seal_encode_kv
def test_seal_encode_kv_matches_seal_encode_into_split_gpu():
    """``seal_encode_kv``'s one launch over K-then-V rows gives the same codes/scales as two
    separate ``seal_encode_into`` calls on the K and V halves."""
    torch.manual_seed(0)
    G, rin, T = 2, 64, 128
    R = 2 * G * rin
    x = torch.randn(R, T, device="cuda")
    std = x.std(dim=-1, unbiased=False).clamp_min(1e-12)
    cb = _codebook().to("cuda")

    kc = torch.empty(G, rin, 16, dtype=torch.int32, device="cuda")
    ks = torch.empty(G, rin, dtype=torch.bfloat16, device="cuda")
    vc = torch.empty_like(kc)
    vs = torch.empty_like(ks)
    encoders.seal_encode_kv(x, std, cb, kc.view(-1, 16), ks.view(-1), vc.view(-1, 16),
                           vs.view(-1), rin, rin)

    kc2 = torch.empty_like(kc)
    ks2 = torch.empty_like(ks)
    vc2 = torch.empty_like(vc)
    vs2 = torch.empty_like(vs)
    xk, xv = x[: R // 2], x[R // 2:]
    sk, sv = std[: R // 2], std[R // 2:]
    encoders.seal_encode_into(xk, sk, cb, kc2.view(-1, 16), ks2.view(-1), rin, rin)
    encoders.seal_encode_into(xv, sv, cb, vc2.view(-1, 16), vs2.view(-1), rin, rin)

    assert torch.equal(kc, kc2) and torch.equal(ks, ks2)
    assert torch.equal(vc, vc2) and torch.equal(vs, vs2)


# ---------------------------------------------------------------------------- CUDA graph replay
def test_viterbi_encode_and_viterbi2_encode_survive_cuda_graph_replay_gpu():
    """``viterbi_encode``/``viterbi2_encode`` captured in a CUDA graph and replayed on new input
    of the same shape give the eager codes bitwise. Decode-time sealing relies on this."""
    torch.manual_seed(0)
    R, T = 256, 128
    cb = _codebook().to("cuda")
    W_static = torch.randn(R, T, device="cuda").to(torch.float16).contiguous()

    # Warm-up run outside the graph so the JIT build and the first cuFFT/cuBLAS-style lazy
    # allocations do not happen during capture (torch.cuda.graph requires a warm-up on a side
    # stream first).
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            encoders.viterbi_encode(W_static, cb, ctx=64)
            encoders.viterbi2_encode(W_static, cb, ctx=64)
    torch.cuda.current_stream().wait_stream(s)

    g4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g4):
        out4 = encoders.viterbi_encode(W_static, cb, ctx=64)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        out2 = encoders.viterbi2_encode(W_static, cb, ctx=64)

    for trial in range(3):
        new_rows = (torch.randn(R, T, device="cuda") * (1.0 + 0.5 * trial)).to(torch.float16).contiguous()
        W_static.copy_(new_rows)
        g4.replay()
        g2.replay()
        torch.cuda.synchronize()
        eager4 = encoders.viterbi_encode(new_rows, cb, ctx=64)
        eager2 = encoders.viterbi2_encode(new_rows, cb, ctx=64)
        assert torch.equal(out4, eager4), f"trial {trial}: K4 graph replay disagrees with eager"
        assert torch.equal(out2, eager2), f"trial {trial}: K2 graph replay disagrees with eager"


# ------------------------------------------------------------------------------------ ctx guard
@pytest.mark.parametrize("bad_ctx", [48, 32])
def test_viterbi_encode_rejects_untested_two_pass_ctx_gpu(bad_ctx):
    """The compiled ``encode_k4.cu`` launcher still accepts the narrowed two-pass ``ctx`` values
    48 and 32, but the Python row API rejects them because their quality was not validated end
    to end."""
    cb = _codebook().to("cuda")
    W = torch.randn(4, 128, device="cuda").to(torch.float16).contiguous()
    with pytest.raises(ValueError, match="ctx"):
        encoders.viterbi_encode(W, cb, ctx=bad_ctx)
    # The unmodified .cu launcher would still accept it directly.
    cb16, cbw = encoders.codebook(cb)
    got = encoders.module().viterbi_encode(W, cb16, cbw, encoders.WARPS, encoders.BPS, bad_ctx)
    assert got.shape == (4, 16)


def test_encoders_import_without_vendor_gpu():
    """The package has no ``sealkv._vendor``; importing ``sealkv.kernels.encoders`` and calling
    its row APIs must not need one."""
    import importlib.util
    assert importlib.util.find_spec("sealkv._vendor") is None
    cb = _codebook().to("cuda")
    W = torch.randn(2, 128, device="cuda").to(torch.float16).contiguous()
    assert encoders.viterbi_encode(W, cb).shape == (2, 128)
    assert encoders.viterbi2_encode(W, cb).shape == (2, 128)


# --------------------------------------------------------------------------- trellis.py, K4/K2
def test_trellis_quantize_native_backend_plumbing_gpu():
    """``sealkv.trellis.quantize(backend="cuda")`` returns the right shape and dtype and records
    ``"cuda"`` in ``backend_report()`` for K=4 and K=2 at T=128. This is a plumbing check only;
    bit-exactness is covered by ``tests/test_trellis.py``."""
    from sealkv import trellis
    backend = "hip" if torch.version.hip else "cuda"
    torch.manual_seed(0)
    cb = _codebook().to("cuda")
    for K in (4, 2):
        W = torch.randn(64, 128, device="cuda") * 2.0
        sym_cuda = trellis.quantize(W.to(torch.float16), cb, K=K, T=128, backend=backend)
        assert sym_cuda.shape == (64, 128)
        assert sym_cuda.dtype == torch.uint8
        assert int(sym_cuda.max()) < (1 << K)
        assert trellis.backend_report()[f"K{K}_T128"] == backend
