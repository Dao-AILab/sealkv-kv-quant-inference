"""The L=10 trellis codebook: 1,024 BF16 decoded values, one per 10-bit trellis state.

``load_codebook()`` returns the packaged table (``sealkv/data/codebook_L10_bf16.bin``),
checked against a pinned SHA-256 digest. ``build_codebook()`` rebuilds the same table from its
construction: a 10-bit state maps through a small multiplicative hash to a 64-entry table of
Gaussian conditional means, each rounded to the nearest value on an 8-bit "E2M5" grid
(2 exponent bits, 5 mantissa bits, plus sign). ``build_codebook() == load_codebook()``
bitwise (``tests/test_codebook.py``).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import torch

CODEBOOK_SIZE = 1024                       # 2 ** L, L = 10
_DATA_DIR = Path(__file__).parent / "data"
_DATA_FILE = _DATA_DIR / "codebook_L10_bf16.bin"
_SHA256 = "508e632a14d78a9bac147662e749bd85015c93f8066dd3d825b413ba4c8c341d"


def load_codebook() -> torch.Tensor:
    """The packaged 1,024-entry BF16 codebook. ``SEALKV_CODEBOOK`` overrides the path (for
    testing an alternate table); the packaged file is otherwise always used -- there is no
    synthetic fallback."""
    path = Path(os.environ.get("SEALKV_CODEBOOK", _DATA_FILE))
    raw = path.read_bytes()
    if path == _DATA_FILE:
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == _SHA256, (
            f"sealkv/data/codebook_L10_bf16.bin has changed (sha256 {digest}, expected "
            f"{_SHA256}); the packaged codebook must not be edited.")
    cb = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone()
    assert cb.numel() == CODEBOOK_SIZE, cb.numel()
    return cb


# ------------------------------------------------------------------------- codebook construction
def _std_normal_icdf(x: float) -> float:
    """Standard-normal inverse CDF by bisection in double precision."""
    lo, hi = -32.0, 32.0
    while lo < hi:
        m = (lo + hi) * 0.5
        if m == lo or m == hi:
            break
        mv = 0.5 * math.erfc(-m * math.sqrt(0.5))
        if mv == x:
            return m
        if mv < x:
            lo = m
        else:
            hi = m
    return lo


def _std_normal_pdf(x: float) -> float:
    return 0.39894228040143267793994605993438 * math.exp(-0.5 * x * x)


def _conditional_mean(a: float, b: float) -> float:
    """E[X | Phi(X) in [a, b]] for the standard normal, via the closed form
    (phi(icdf(a)) - phi(icdf(b))) / (b - a)."""
    return (_std_normal_pdf(_std_normal_icdf(a)) - _std_normal_pdf(_std_normal_icdf(b))) / (b - a)


def _e2m5_grid() -> torch.Tensor:
    """The 256-entry signed 8-bit float grid used to round the codebook's conditional means:
    2 exponent bits (bias 1), 5 mantissa bits, entry 127 (and its sign-flip 255) reserved as
    NaN so it is never the nearest match."""
    E, M = 2, 5
    a = torch.zeros(256, dtype=torch.float64)
    for i in range(1 << M, 127):
        e = ((i >> M) & ((1 << E) - 1)) - ((1 << (E - 1)) - 1)
        m = i & ((1 << M) - 1)
        a[i] = math.ldexp(float((1 << M) + m), e - M)
    for i in range(0, 1 << M):
        a[i] = math.ldexp(a[1 << M].item() * i, -M)
    a[127] = float("nan")
    a[128:256] = -a[0:128]
    return a


def build_codebook(L: int = 10, a0: int = 0x39C0, a1: int = 0x4E00) -> torch.Tensor:
    """Rebuilds the packaged L=10 codebook. Only L=10 is supported; the two hash multipliers
    ``a0``/``a1`` are fixed constants of this codec.

    Each 10-bit trellis state ``w`` maps to a fold index
    ``h(w) = ((a0*w mod 2**16) >> 10) + ((a1*w mod 2**16) >> 10)`` in ``[0, 126]``. A 64-entry
    table of Gaussian conditional means is built from the EMPIRICAL distribution of ``h`` over
    all 1,024 states (an order-127 histogram, symmetrized around its midpoint since the true
    distribution of ``h`` is symmetric), each mean rounded to the nearest signed E2M5 grid
    value; ``h >= 64`` folds to ``-table[126 - h]``. The 1,024-entry codebook is then this
    table looked up (with the fold) at every state.
    """
    assert L == 10, "only the shipped L=10 codebook is implemented"
    n_states = 1 << L
    table_size = 64
    w = torch.arange(n_states, dtype=torch.int64)
    h = (((w * a0) & 0xFFFF) >> 10) + (((w * a1) & 0xFFFF) >> 10)             # [0, 126]

    size = 2 * table_size - 1                     # 127 (both hash multipliers are nonzero)
    n = float(n_states)
    h_sorted, _ = torch.sort(h)
    idx = torch.arange(size, dtype=torch.int64)
    cdf_lo = (torch.searchsorted(h_sorted, idx, right=False).to(torch.float64) / n)
    cdf_hi = (torch.searchsorted(h_sorted, idx, right=True).to(torch.float64) / n)

    for i in range(size // 2):                    # symmetrize pairs (i, size-1-i)
        j = size - 1 - i
        new_lo = (cdf_lo[i].item() + 1.0 - cdf_hi[j].item()) * 0.5
        new_hi = (cdf_hi[i].item() + 1.0 - cdf_lo[j].item()) * 0.5
        cdf_lo[i], cdf_hi[i] = new_lo, new_hi
        cdf_lo[j], cdf_hi[j] = 1.0 - new_hi, 1.0 - new_lo

    grid = _e2m5_grid()
    grid_valid = torch.where(torch.isnan(grid), torch.full_like(grid, float("inf")), grid)
    table = torch.zeros(table_size, dtype=torch.uint8)
    for i in range(table_size):
        v = _conditional_mean(cdf_lo[i].item(), cdf_hi[i].item()) * 2.0
        table[i] = int(torch.argmin(torch.abs(grid_valid - v)))

    codebook = torch.zeros(n_states, dtype=torch.float64)
    below = h < table_size
    codebook[below] = grid[table[h[below]].to(torch.int64)]
    above_h = h[~below]
    folded = 2 * table_size - 2 - above_h
    codebook[~below] = -grid[table[folded].to(torch.int64)]
    return codebook.to(torch.float32).to(torch.bfloat16)
