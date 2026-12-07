"""CPU tests (N = 1..5000) for ``sealkv.frame``: the region layout and the per-position
sealing schedule."""
import pytest

from sealkv import frame

pytestmark = pytest.mark.cpu

N_MAX = 5000


def test_S_rounds_up_to_stage():
    for N in range(1, N_MAX + 1):
        s = frame.S(N)
        assert s % frame.STAGE == 0
        assert s >= N > s - frame.STAGE


def test_dense_below_384():
    for N in range(1, 384):
        assert frame.is_dense(N)
    for N in range(384, N_MAX + 1):
        assert not frame.is_dense(N)


def test_regions_and_dense_tail_size():
    for N in range(384, N_MAX + 1):
        (p0, p1), (m0, m1), (t0, t1) = frame.regions(N)
        assert (p0, p1) == (0, frame.P)
        assert m0 == frame.P and m1 == frame.M(N)
        assert t0 == frame.M(N) and t1 == N
        tail_len = t1 - t0
        assert 225 <= tail_len <= 256, (N, tail_len)


def test_ring_row_range():
    for N in range(384, 2000):
        for t in range(frame.M(N), N):
            assert 0 <= frame.ring_row(t) < frame.W


def test_seal_position_and_middle_row():
    for N in range(frame.P, N_MAX + 1):
        assert frame.seal_position(N) == N - frame.SEAL_DISTANCE
        assert frame.middle_row(N) == N - 354


def test_sim_schedule_tail_length():
    """The simulated schedule keeps a dense BF16 tail of 256-271 tokens for every N >= 256."""
    for N in range(256, N_MAX + 1):
        n_sealed = frame.sim_n_sealed_blocks(N)
        tail = N - n_sealed * frame.B
        assert 256 <= tail <= 271, (N, tail)


def test_sealing_schedule_invariants():
    """Step through N = 1..5000. Every position read from the middle region was sealed at an
    earlier N, each position is sealed at most once, and its middle row stays fixed once
    assigned (row = position - 354)."""
    sealed_at = {}          # position -> N at which frame.seal_position(N) first named it
    for N in range(1, N_MAX + 1):
        if N < frame.P:
            continue
        pos = frame.seal_position(N)
        if pos < 0:
            continue
        assert pos not in sealed_at, f"position {pos} sealed twice (at {sealed_at[pos]} and {N})"
        sealed_at[pos] = N
        if not frame.is_dense(N):
            m0, m1 = frame.P, frame.M(N)
            # every position currently readable from the middle region was already sealed
            for readable in range(m0, m1):
                assert readable in sealed_at and sealed_at[readable] <= N
    # middle_row and seal_position agree on the same N: seal_position(N) = N - 226 and
    # middle_row(N) = N - 354, so for the very N that seals `pos`, middle_row(N) = pos - 128.
    for pos, seal_n in sealed_at.items():
        assert frame.middle_row(seal_n) == pos - 128
