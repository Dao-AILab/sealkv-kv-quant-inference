"""The plugin keeps its own copy of the served-frame arithmetic in ``sealkv_vllm.backend``
(``HEAD_TOK``, ``TAIL_TOK``, ``AHEAD``, ``BLOCK`` and the row, ring-row and seal-count
formulas). This file checks that copy against ``sealkv.frame`` for every context length
``N`` in ``1..5,000``.

No GPU is needed. Importing ``sealkv_vllm.backend`` still needs vLLM, so this runs under the
``vllm`` marker with ``gpu=False``.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.vllm(gpu=False)

from sealkv import frame                                   # noqa: E402
from sealkv_vllm.backend import HEAD_TOK, TAIL_TOK, BLOCK, AHEAD  # noqa: E402

assert (HEAD_TOK, TAIL_TOK, BLOCK) == (frame.P, frame.W, frame.B), \
    "the plugin's constants have drifted from sealkv.frame's"
SEAL_LAG = HEAD_TOK + TAIL_TOK - AHEAD    # 353: the plugin's own "rows [0, L-353) are sealed"
assert SEAL_LAG == frame.SEAL_DISTANCE + HEAD_TOK - 1, (SEAL_LAG, frame.SEAL_DISTANCE)


def _plugin_S(N: int) -> int:
    """The plugin's own ceil-to-32 (SealKVPool.prefill_store's s_full/s_target rounding,
    and the fused kernel's frame boundary): (N + 31) & ~31."""
    return (N + 31) & ~31


def _plugin_smx(N: int) -> int:
    """Sealed-middle row COUNT the plugin's frame exposes at context length N (0 while
    N < HEAD_TOK + TAIL_TOK = 384)."""
    return max(0, _plugin_S(N) - HEAD_TOK - TAIL_TOK)


def _plugin_s_target(N: int) -> int:
    """SealKVPool.prefill_store's / SealKVImpl's own "sealed rows" counter: max(0, N - 353)."""
    return max(0, N - SEAL_LAG)


def _plugin_ring_row(pos: int) -> int:
    """rot_kernels._rot_qkv's / seal_kernels' own ring-row formula: (pos - HEAD_TOK) & 255."""
    return (pos - HEAD_TOK) & (TAIL_TOK - 1)


@pytest.mark.parametrize("N", list(range(1, 5001)))
def test_dense_threshold_and_middle_length_match_frame(N):
    assert (N < 384) == frame.is_dense(N)
    assert _plugin_S(N) == frame.S(N)
    # frame.is_dense(N) is a strict "N < 384", so it reports "not dense" already at N = 384
    # even though the middle region computed there is empty (M(384) - P == 0): is_dense implies
    # an empty plugin middle, but not the converse (N = 384 is the one exception).
    if frame.is_dense(N):
        assert _plugin_smx(N) == 0
    if not frame.is_dense(N):
        assert HEAD_TOK + _plugin_smx(N) == frame.M(N)
        pre, mid, tail = frame.regions(N)
        assert pre == (0, HEAD_TOK)
        assert mid == (HEAD_TOK, frame.M(N))
        assert tail == (frame.M(N), N)


@pytest.mark.parametrize("N", list(range(1, 5001, 7)) + list(range(4995, 5001)))
def test_sealed_row_count_matches_frame(N):
    """The plugin's "sealed middle rows" counter equals sealkv.frame's middle_row(N) + 1
    (a 0-based last-sealed-row index vs. a count), clamped at 0 for short contexts, and
    every already-sealed row lies at or before the frame's currently exposed middle."""
    want = max(0, frame.middle_row(N) + 1) if N >= HEAD_TOK else 0
    got = _plugin_s_target(N)
    assert got == want, (N, got, want)
    assert _plugin_smx(N) <= got, (N, _plugin_smx(N), got)   # every exposed row is sealed


@pytest.mark.parametrize("N", [1, 2, 100, 127, 128, 129, 383, 384, 385, 640, 5000])
def test_seal_position_matches_frame(N):
    """``frame.seal_position(N) == N - 226``. The plugin's ``SEAL_LAG`` (353) is the same
    offset counted in middle rows instead of absolute positions."""
    if N >= HEAD_TOK:
        assert frame.seal_position(N) == N - 226


@pytest.mark.parametrize("pos", list(range(-5, 5005, 13)))
def test_ring_row_matches_frame(pos):
    if pos >= HEAD_TOK:      # frame.ring_row is only meaningful once a position can be in the tail
        assert _plugin_ring_row(pos) == frame.ring_row(pos)
    # Sink positions never get a ring row in the served frame, but the modular formula is
    # still well defined and agrees with frame.ring_row for every pos.
    assert _plugin_ring_row(pos) == (pos - HEAD_TOK) % TAIL_TOK == frame.ring_row(pos)
