"""Reference (exact fp16 emulation) of ``encode_k4.cu``'s one-pass tail-biting encoder
(``cva_kernel``, selected by a negative ``ctx``), used by ``tests/test_encoders.py`` to check
the kernel bit-for-bit, plus a quality sweep over the warm-up length E.

Window rotation: warm-up steps t = 0..E-1 visit columns 127-t (a = 0 at the start); window step
k = 0..127 visits column col(k) = 127-E-k (k <= 127-E) else 255-E-k, i.e. every column once, wrap
point between warm-up and window. BT1 from the terminal argmin (lowest index on ties) -> start
state s0. BT2 from s0; consistent iff it ends in s0. BT3 from BT2's start state likewise.
Otherwise ONE constrained pass over the window (a = inf except m, m = BT3's start state) +
backtrace from m, which is tail-biting by construction.
"""
from __future__ import annotations

import torch

from tests.reference.viterbi_ref import step, T, SR


def cols_of(E: int):
    return [127 - E - k if k <= 127 - E else 255 - E - k for k in range(T)]


def _bt(bps, s, col):
    R = s.shape[0]
    Q = torch.empty(R, T, dtype=torch.int64, device=s.device)
    state = s.clone()
    for k in range(T - 1, -1, -1):
        ext = state + (bps[k].gather(1, state[:, None]).squeeze(1) << 6)
        Q[:, col[k]] = ext & 15
        state = ext >> 4
    return Q, state


def _argmin(a):
    abits = a.view(torch.int16).to(torch.int64) & 0xFFFF
    return ((abits << 8) | torch.arange(SR, device=a.device)).min(dim=1).values & 0xFF


def encode_cva(W16: torch.Tensor, cb16: torch.Tensor, E: int):
    """-> codes ``[R,128]`` int64, path taken per row (1/2/3 = consistent after that many
    backtraces, 4 = fallback)."""
    R, dev = W16.shape[0], W16.device
    col = cols_of(E)
    a = torch.zeros(R, SR, dtype=torch.float16, device=dev)
    for t in range(E):
        a, _ = step(a, W16[:, 127 - t], cb16, True)
    bps = []
    for k in range(T):
        a, bp = step(a, W16[:, col[k]], cb16, True)
        bps.append(bp)
    s = _argmin(a)
    Q = torch.empty(R, T, dtype=torch.int64, device=dev)
    how = torch.zeros(R, dtype=torch.int64, device=dev)
    for it in range(3):
        Qk, s0 = _bt(bps, s, col)
        ok = (s0 == s) & (how == 0) if it > 0 else torch.zeros(R, dtype=torch.bool, device=dev)
        if it == 0:
            s = s0                       # BT1 only finds the start state
            continue
        Q[ok] = Qk[ok]
        how[ok] = it + 1 if it > 0 else 1
        s = torch.where(how > 0, s, s0)
    # BT2 is the first backtrace that emits codes, as in the kernel.
    fb = how == 0
    if fb.any():
        m = s[fb]
        Rf = int(fb.sum())
        af = torch.full((Rf, SR), float("inf"), dtype=torch.float16, device=dev)
        af[torch.arange(Rf, device=dev), m] = 0
        bpf = []
        Wf = W16[fb]
        for k in range(T):
            af, bp = step(af, Wf[:, col[k]], cb16, True)
            bpf.append(bp)
        Qf, sf = _bt(bpf, m, col)
        assert bool((sf == m).all())
        Q[fb] = Qf
        how[fb] = 4
    return Q, how


def encode_cvah(W16: torch.Tensor, cb16: torch.Tensor, E: int, K0: int = 64):
    """One-pass encoder with the hidden traceback (the CUDA kernel's own schedule): s0 = start
    state of the survivor path of the best state at window entry K0 (traced back during window
    steps K0..127); then ONE backtrace from s0 at the window end, recording states, until it
    meets the hidden path (consistent) or reaches the start (consistent iff it ends in s0); else
    BT3 from that start state; else the constrained fallback. -> codes, how (2 = first end
    backtrace consistent, 3 = BT3, 4 = fallback)."""
    R, dev = W16.shape[0], W16.device
    col = cols_of(E)
    a = torch.zeros(R, SR, dtype=torch.float16, device=dev)
    for t in range(E):
        a, _ = step(a, W16[:, 127 - t], cb16, True)
    bps, aK0 = [], None
    for k in range(T):
        if k == K0:
            aK0 = a.clone()
        a, bp = step(a, W16[:, col[k]], cb16, True)
        bps.append(bp)
    back = lambda k, st: (st + (bps[k].gather(1, st[:, None]).squeeze(1) << 6)) >> 4
    S1 = torch.empty(R, T, dtype=torch.int64, device=dev)
    hs = _argmin(aK0)
    for k in range(K0 - 1, -1, -1):
        S1[:, k] = hs
        hs = back(k, hs)
    s0 = hs
    st = s0.clone()
    merged = torch.zeros(R, dtype=torch.bool, device=dev)
    for k in range(T - 1, -1, -1):
        if k < K0:
            merged |= (S1[:, k] == st)
        live = ~merged
        S1[live, k] = st[live]
        st = torch.where(live, back(k, st), st)
    how = torch.zeros(R, dtype=torch.int64, device=dev)
    ok = merged | (st == s0)
    how[ok] = 2
    # BT3 from the end-backtrace's start state (rows not yet consistent)
    s3 = st.clone()
    st3 = s3.clone()
    S3 = torch.empty(R, T, dtype=torch.int64, device=dev)
    for k in range(T - 1, -1, -1):
        S3[:, k] = st3
        st3 = back(k, st3)
    ok3 = (~ok) & (st3 == s3)
    S1[ok3] = S3[ok3]
    how[ok3] = 3
    fb = how == 0
    if fb.any():
        m = st3[fb]
        Rf = int(fb.sum())
        af = torch.full((Rf, SR), float("inf"), dtype=torch.float16, device=dev)
        af[torch.arange(Rf, device=dev), m] = 0
        bpf = []
        Wf = W16[fb]
        for k in range(T):
            af, bp = step(af, Wf[:, col[k]], cb16, True)
            bpf.append(bp)
        Sf = torch.empty(Rf, T, dtype=torch.int64, device=dev)
        sf = m.clone()
        for k in range(T - 1, -1, -1):
            Sf[:, k] = sf
            sf = (sf + (bpf[k].gather(1, sf[:, None]).squeeze(1) << 6)) >> 4
        assert bool((sf == m).all())
        S1[fb] = Sf
        how[fb] = 4
    Q = torch.empty(R, T, dtype=torch.int64, device=dev)
    Q[:, col] = S1 & 15
    return Q, how
