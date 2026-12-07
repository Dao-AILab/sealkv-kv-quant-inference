"""Frame layout of a served KV cache, as pure functions of the context length ``N``.

  * ``[0, P)``      prefix (``P = 128`` tokens), never sealed, kept in BF16.
  * ``[P, M(N))``   middle, sealed into 16-token blocks (codes, scales, mean records).
  * ``[M(N), N)``   dense tail, the most recent ``W = 256`` tokens (rounded), kept in BF16
                    in a ring buffer.

``S(N)`` rounds ``N`` up to a multiple of ``STAGE = 32``, and ``M(N) = S(N) - W``.
``seal_position(N) = N - SEAL_DISTANCE`` is the token sealed when the context reaches ``N``.
"""
from __future__ import annotations

P = 128             # prefix length (tokens), never sealed
W = 256             # ring / dense-tail window (tokens)
B = 16              # tokens per sealed block
STAGE = 32           # S(N) rounds up to a multiple of this
SEAL_DISTANCE = 226  # N - SEAL_DISTANCE = the position sealed when the context reaches N
DENSE_THRESHOLD = 384  # N < this: everything is dense, nothing sealed yet


def S(N: int) -> int:
    """``N`` rounded up to a multiple of ``STAGE``."""
    return STAGE * -(-N // STAGE)


def is_dense(N: int) -> bool:
    """True while every position is still dense (no block has been sealed yet)."""
    return N < DENSE_THRESHOLD


def M(N: int) -> int:
    """End of the middle (sealed) region / start of the dense tail. Only defined once the
    frame is no longer fully dense (``N >= DENSE_THRESHOLD``)."""
    assert N >= DENSE_THRESHOLD, f"M(N) is undefined while is_dense(N) ({N} < {DENSE_THRESHOLD})"
    return S(N) - W


def regions(N: int):
    """``(prefix, middle, tail)`` as ``(start, end)`` half-open ranges."""
    if is_dense(N):
        return (0, N), (N, N), (N, N)
    m = M(N)
    return (0, P), (P, m), (m, N)


def ring_row(t: int) -> int:
    """Dense-tail ring row of position ``t`` (only meaningful for ``t`` in the tail)."""
    return (t - P) % W


def seal_position(N: int) -> int:
    """The position sealed into a completed block exactly when the context reaches length
    ``N`` (defined for ``N >= P``)."""
    assert N >= P, f"seal_position(N) needs N >= {P}, got {N}"
    return N - SEAL_DISTANCE


def middle_row(N: int) -> int:
    """Row (0..15) of ``seal_position(N)`` inside its now-complete 16-token block."""
    return N - 354


def sim_n_sealed_blocks(N: int) -> int:
    """Sealed block count of the sealkv_hf reference's coarser schedule: a 16-token block is
    sealed as soon as it is more than ``W`` tokens old."""
    return max(N - W, 0) // B
