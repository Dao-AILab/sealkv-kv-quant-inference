"""Tests for ``sealkv.trellis``: the reference Viterbi backend against recorded reference
digests, backend selection (auto, explicit, ineligible), the tail-biting wrap property, and
that the module works without a vendored package.

The fixtures ``tests/fixtures/trellis_triton_K{K}_T{T}.json`` hold per-row digests, per-row
costs and a few diagnostic rows (see tests/fixtures/README.md). The test regenerates the same
input rows from a CPU generator and compares per-row SHA-256 digests against them. The
fixtures store no raw rows or raw codes.
"""
import glob
import hashlib
import json
import os

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv import trellis, trellis_ref

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
B = 128


def _codebook():
    return cb_mod.load_codebook()


def _fixture_cases():
    paths = sorted(glob.glob(os.path.join(FIXTURES, "trellis_triton_K*_T*.json")))
    assert paths, "no trellis oracle fixtures found"
    return paths


def _regenerate_rows(K: int, T: int, seed: int) -> torch.Tensor:
    """Builds the test rows on a CPU generator: 14/16 plain N(0, 4), 1/16 outlier (x3), and
    1/16 a 0.5-spaced tie-heavy grid."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_outlier = B // 16
    n_tie = B // 16
    n_plain = B - n_outlier - n_tie
    plain = torch.randn(n_plain, T, generator=g) * 2.0
    outlier = torch.randn(n_outlier, T, generator=g) * 2.0 * 3.0
    grid = torch.randint(-8, 9, (n_tie, T), generator=g).to(torch.float32) * 0.5
    return torch.cat([plain, outlier, grid], dim=0)


def _row_digest(row: torch.Tensor) -> str:
    return hashlib.sha256(row.to(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _cost(codes: torch.Tensor, rows: torch.Tensor, cb: torch.Tensor, K: int) -> torch.Tensor:
    nwin = -(-10 // K)
    state = torch.zeros_like(codes, dtype=torch.int64)
    for i in range(nwin):
        state |= (torch.roll(codes.to(torch.int64), -i, dims=-1) & ((1 << K) - 1)) << (K * i)
    state &= (1 << 10) - 1
    return ((cb.to(torch.float32)[state] - rows) ** 2).sum(dim=-1)


@pytest.mark.gpu
@pytest.mark.parametrize("path", _fixture_cases())
def test_reference_backend_matches_triton_digests_gpu(path):
    """The reference backend against the recorded reference output, on all 128 rows including
    the tie-heavy ones. A row may differ from the reference bitwise only if it is a flagged
    exact-cost tie, or if its reconstruction cost is within tolerance of the recorded cost.
    The tolerance is 5% at T=128 and 20% at T=64, because with fewer terms per row one
    near-tied dimension moves the cost gap more."""
    with open(path) as f:
        d = json.load(f)
    K, T = d["K"], d["T"]
    cb = _codebook().to("cuda")
    rows = _regenerate_rows(K, T, d["seed"]).to("cuda")
    mine = trellis_ref.quantize(rows, cb, K=K, T=T)
    mine_digest = [_row_digest(mine[i]) for i in range(B)]
    row_match = [mine_digest[i] == d["codes_triton_row_sha256"][i] for i in range(B)]
    tie_rows = set(d["tie_row_indices"])

    c_mine = _cost(mine, rows, cb, K)
    c_oracle = torch.tensor(d["cost_triton"], device="cuda")
    rel_gap = ((c_oracle - c_mine) / c_mine.clamp_min(1e-6)).abs()
    mismatch = [i for i in range(B) if not row_match[i]]
    tol = 0.05 if T == 128 else 0.20
    tie_mismatch = [i for i in mismatch if i in tie_rows]
    tolerance_only = [i for i in mismatch if i not in tie_rows]
    unexplained = [i for i in tolerance_only if rel_gap[i] >= tol]
    print(f"\nK={K} T={T}: {len(mismatch)}/{B} rows differ from the oracle bitwise "
         f"({len(tie_mismatch)} are flagged exact-cost ties, {len(tolerance_only)} pass "
         f"only via the {tol*100:.0f}% cost tolerance and are not flagged ties); "
         f"{len(unexplained)} unexplained")
    assert not unexplained, (
        f"K={K} T={T}: rows {unexplained} differ from the oracle by more than the documented "
        "tolerance and are not flagged as exact-cost ties")


@pytest.mark.cpu
def test_reference_backend_cpu_subset():
    """CPU version of the check on 16 rows per case, covering the stored diagnostic rows.
    Near-ties are allowed the same cost tolerance as the GPU test, because the reference
    encoder's tie-breaking is not fully deterministic on near-tied rows."""
    for path in _fixture_cases():
        with open(path) as f:
            d = json.load(f)
        K, T = d["K"], d["T"]
        cb = _codebook()
        rows = _regenerate_rows(K, T, d["seed"])[:16]
        mine = trellis_ref.quantize(rows, cb, K=K, T=T)
        assert mine.shape == (16, T)
        c_mine = _cost(mine, rows, cb, K)
        for i in d["diagnostic_rows"]:
            if i >= 16:
                continue
            oracle_row = torch.tensor(d["diagnostic_codes_triton"][i], dtype=torch.uint8)
            if torch.equal(mine[i], oracle_row):
                continue
            c_oracle = _cost(oracle_row.unsqueeze(0), rows[i:i + 1], cb, K)[0]
            tol = 0.05 if T == 128 else 0.20
            assert i in d["tie_row_indices"] or abs(float(c_oracle - c_mine[i])) <= tol * float(
                c_mine[i].clamp_min(1e-6))


@pytest.mark.gpu
def test_tail_biting_wrap_property():
    """The decoded state windows of the last values wrap to the first code bits: dim 127's
    trellis state is built from symbols 127, 0 and 1 (codec.py's own state rule,
    ``sym[d] | sym[d+1]<<4 | (sym[d+2]&3)<<8``), and ``sealkv.codec``'s dequant -- an
    independent code path -- must reconstruct dim 127 using exactly that wrapped state."""
    from sealkv import codec
    torch.manual_seed(0)
    K, T = 4, 128
    cb = _codebook().to("cuda")
    W = (torch.randn(2, T, device="cuda") * 2.0).to(torch.bfloat16)
    codes = codec.pack_natural(trellis_ref.quantize(W.to(torch.float32), cb, K=K, T=T))
    scale = torch.ones(2, dtype=torch.bfloat16, device="cuda")
    xh = codec.dequant_tokens(codes, scale, torch.zeros_like(W, dtype=torch.float32), cb)

    sym = codec.unpack_natural(codes).to(torch.int64)
    for b in range(2):
        state = int(sym[b, 127]) | (int(sym[b, 0]) << 4) | ((int(sym[b, 1]) & 3) << 8)
        assert torch.equal(xh[b, 127], cb.to(torch.float32)[state] * scale[b].to(torch.float32))


@pytest.mark.cpu
def test_backend_selection_auto_and_explicit():
    """auto falls back to reference (no CUDA encoders, no vendored triton, in this test
    process); an ineligible explicit backend raises; sealkv/_vendor is absent so triton is
    never eligible."""
    import importlib.util
    assert importlib.util.find_spec("sealkv._vendor") is None
    W = torch.randn(3, 128)
    cb = _codebook()
    sym = trellis.quantize(W, cb, K=4, T=128, backend="auto")
    assert sym.shape == (3, 128)
    with pytest.raises(ValueError):
        trellis.quantize(W, cb, K=4, T=128, backend="triton")
    with pytest.raises(ValueError):
        trellis.quantize(W, cb, K=4, T=128, backend="cuda")   # CPU tensor: never eligible
    report = trellis.backend_report()
    assert report.get("K4_T128") == "reference"


@pytest.mark.gpu
def test_reference_backend_throughput():
    """Not a gate: prints the reference backend's throughput for a dense batch at T=128.
    Run with ``-s`` to see it."""
    import time
    cb = _codebook().to("cuda")
    for K in (3, 4, 6):
        N, T = 2048, 128
        W = torch.randn(N, T, device="cuda") * 2.0
        torch.cuda.synchronize()
        t0 = time.time()
        trellis_ref.quantize(W, cb, K=K, T=T)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"\nreference backend, K={K} T={T}: {N * T / dt / 1e6:.3f} M values/s")


@pytest.mark.gpu
def test_backend_selection_cuda_ineligible_shape_raises():
    """cuda is explicitly ineligible for (K, T) outside {(2, 128), (4, 128)} even on CUDA."""
    W = torch.randn(3, 64, device="cuda")
    cb = _codebook().to("cuda")
    with pytest.raises(ValueError):
        trellis.quantize(W, cb, K=4, T=64, backend="cuda")


# ---------------------------------------------------------------------- cuda backend (needs compiled encoders)
def _cuda_eligible_fixture_cases():
    """The fixture cases whose (K, T) the cuda backend supports: (2, 128) and (4, 128)."""
    cases = []
    for path in _fixture_cases():
        with open(path) as f:
            d = json.load(f)
        if (d["K"], d["T"]) in {(2, 128), (4, 128)}:
            cases.append(path)
    return cases


@pytest.mark.gpu
@pytest.mark.parametrize("path", _cuda_eligible_fixture_cases())
def test_cuda_backend_matches_triton_digests_gpu(path):
    """``sealkv.trellis.quantize(backend="cuda")`` against the same recorded digests as the
    reference backend, for the two ``(K, T)`` shapes the cuda backend supports. The cuda backend
    runs the same fp16 arithmetic as the reference Triton encoder (``ctx=64``), so every row
    must match bit for bit. ``tests/test_encoders.py`` covers the encoder at larger scale."""
    encoders = pytest.importorskip("sealkv.kernels.encoders")
    with open(path) as f:
        d = json.load(f)
    K, T = d["K"], d["T"]
    cb = _codebook().to("cuda")
    rows = _regenerate_rows(K, T, d["seed"]).to("cuda")
    mine = trellis.quantize(rows, cb, K=K, T=T, backend="cuda")
    mine_digest = [_row_digest(mine[i]) for i in range(B)]
    mismatch = [i for i in range(B) if mine_digest[i] != d["codes_triton_row_sha256"][i]]
    assert not mismatch, (
        f"K={K} T={T}: cuda backend rows {mismatch} differ from the Triton oracle digest "
        f"(expected none: the cuda backend runs the same fp16 hardware arithmetic Triton does)")
    assert trellis.backend_report()[f"K{K}_T{T}"] == "cuda"
