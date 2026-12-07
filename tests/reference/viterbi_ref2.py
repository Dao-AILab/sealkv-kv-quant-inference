"""Exact torch emulation of the reference Triton encoder's ``quantize`` for the 2-bit trellis
(L=10, K=2, T=128: 256 reduced states x 4 predecessors):

    cell (p, sr): s = 256p + sr, pred = s >> 2, cost = fp16(fma(d, d, a[pred])), d = fp16(W - cb[s]);
    min over p (lowest p on ties); backtrace ext = state + (bp << 8), q = ext & 3, state = ext >> 2.

Reused by :mod:`tests.reference.cva2_ref` for its one-pass emulation's forward step."""
from __future__ import annotations

import torch

T, S, SR, P = 128, 1024, 256, 4


def step(a16: torch.Tensor, w16: torch.Tensor, cb16: torch.Tensor):
    s = torch.arange(S, device=a16.device)
    pred = s >> 2
    d16 = (w16[:, None].double() - cb16[None, :].double()).to(torch.float16)
    cost = (a16[:, pred].double() + d16.double() * d16.double()).to(torch.float16).view(-1, P, SR)
    bits = cost.view(torch.int16).to(torch.int64) & 0xFFFF
    mn = ((bits << 16) | torch.arange(P, device=a16.device).view(1, P, 1)).min(dim=1).values
    return (mn >> 16).to(torch.int16).view(torch.float16), mn & 0x3


def quantize_ref(W16: torch.Tensor, cb16: torch.Tensor) -> torch.Tensor:
    """The shipped two-pass tail-biting search, in fp16 torch ops: ``W16 [R,128]``,
    ``cb16 [1024]`` -> ``[R,128]`` uint8 symbols in ``[0,4)``."""
    R, dev = W16.shape[0], W16.device
    perm1 = [(-1 - ((t + T // 2) % T)) % T for t in range(T)]
    perm2 = [(-1 - t) % T for t in range(T)]
    a = torch.zeros(R, SR, dtype=torch.float16, device=dev)
    bps = {}
    for t in range(T):
        a, bp = step(a, W16[:, perm1[t]], cb16)
        if t >= T // 2:
            bps[t] = bp
    abits = a.view(torch.int16).to(torch.int64) & 0xFFFF
    state = ((abits << 16) | torch.arange(SR, device=dev)).min(dim=1).values & 0xFFFF
    for k in range(T // 2):
        state = (state + (bps[T - 1 - k].gather(1, state[:, None]).squeeze(1) << 8)) >> 2
    mid = state
    a = torch.full((R, SR), float("inf"), dtype=torch.float16, device=dev)
    a[torch.arange(R), mid] = 0
    bps = {}
    for t in range(T):
        a, bp = step(a, W16[:, perm2[t]], cb16)
        bps[t] = bp
    Q = torch.empty(R, T, dtype=torch.uint8, device=dev)
    state = mid
    for k in range(T):
        ext = state + (bps[T - 1 - k].gather(1, state[:, None]).squeeze(1) << 8)
        Q[:, k] = (ext & 3).to(torch.uint8)
        state = ext >> 2
    return Q
