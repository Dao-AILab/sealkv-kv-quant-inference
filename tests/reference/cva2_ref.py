"""One-pass tail-biting encoder for the 2-bit trellis (256 states x 4 predecessors), exact fp16
emulation (reusing :func:`tests.reference.viterbi_ref2.step`), used by ``tests/test_encoders.py``
to check ``encode_2bit.cu``'s one-pass kernel (``cva2_kernel``, selected by a negative ``ctx``)
bit-for-bit. Schedule (the CUDA kernel's own schedule): warm-up E steps over columns 127-t from
a = 0; window steps k = 0..127, column col(k) = 127-E-k (k <= 127-E) else 255-E-k, decisions
kept; BT1 from the terminal argmin -> s0; BT2 from s0 (tail-biting iff it ends in s0); BT3
likewise; else the constrained window pass from BT3's start."""
from __future__ import annotations

import torch

from tests.reference.viterbi_ref2 import step, T, SR


def cols_of(E: int):
    return [127 - E - k if k <= 127 - E else 255 - E - k for k in range(T)]


def back(bp, s):
    return (s + (bp.gather(1, s[:, None]).squeeze(1) << 8)) >> 2


def argmin(a):
    abits = a.view(torch.int16).to(torch.int64) & 0xFFFF
    return ((abits << 16) | torch.arange(SR, device=a.device)).min(dim=1).values & 0xFFFF


def bt(bps, s, col):
    Q = torch.empty(s.shape[0], T, dtype=torch.int64, device=s.device)
    st = s.clone()
    for k in range(T - 1, -1, -1):
        Q[:, col[k]] = st & 3
        st = back(bps[k], st)
    return Q, st


def encode_cva2(W16: torch.Tensor, cb16: torch.Tensor, E: int):
    R, dev = W16.shape[0], W16.device
    col = cols_of(E)
    a = torch.zeros(R, SR, dtype=torch.float16, device=dev)
    for t in range(E):
        a, _ = step(a, W16[:, 127 - t], cb16)
    bps = []
    for k in range(T):
        a, bp = step(a, W16[:, col[k]], cb16)
        bps.append(bp)
    s = argmin(a)
    _, s0 = bt(bps, s, col)
    Q = torch.empty(R, T, dtype=torch.int64, device=dev)
    how = torch.zeros(R, dtype=torch.int64, device=dev)
    cur = s0
    for it in (2, 3):
        Qk, st = bt(bps, cur, col)
        ok = (st == cur) & (how == 0)
        Q[ok] = Qk[ok]; how[ok] = it
        cur = torch.where(how > 0, cur, st)
    fb = how == 0
    if fb.any():
        m = cur[fb]; Rf = int(fb.sum())
        af = torch.full((Rf, SR), float("inf"), dtype=torch.float16, device=dev)
        af[torch.arange(Rf, device=dev), m] = 0
        bpf = []
        Wf = W16[fb]
        for k in range(T):
            af, bp = step(af, Wf[:, col[k]], cb16)
            bpf.append(bp)
        Qf, sf = bt(bpf, m, col)
        assert bool((sf == m).all())
        Q[fb] = Qf; how[fb] = 4
    return Q, how


def recon2(Q, cb16):
    st = torch.zeros_like(Q)
    for i in range(5):
        st |= (torch.roll(Q, -i, dims=1) & 3) << (2 * i)
    return cb16.float()[st & 0x3FF]
