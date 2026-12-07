"""Exact torch emulation of the reference Triton encoder's ``quantize`` for L=10, K=4, T=128
(S=1024, S_RED=64, PRED=16). It pins that encoder's fp16 numerics, so ``encode_k4.cu`` can be
checked bit for bit against it. :mod:`tests.reference.cva_ref` reuses ``step`` from this module.

    cell (p, sr): cost = a[(64p+sr)>>4] + d*d,  d = fp16(W_t - cb[64p+sr])
    FUSED=1: cost = fp16_round(a + d*d)  (one rounding: fma.rn.f16)      FUSED=0: fp16(fp16(d*d) + a)
    min over p with ties -> lowest p (the kernel's packed min.u32); argmin over a with ties -> lowest index
    forward1 over perm1 (a=0), argmin, half backtrace (T/2), forward2 over perm2 (a=inf except midpoint),
    full backtrace from the midpoint.
"""
from __future__ import annotations

import torch

T, S, SR, P = 128, 1024, 64, 16


def f16(x64: torch.Tensor) -> torch.Tensor:
    """Round an exact fp64 value to fp16 once (round-to-nearest-even)."""
    return x64.to(torch.float16)


def step(a16: torch.Tensor, w16: torch.Tensor, cb16: torch.Tensor, fused: bool):
    """``a16 [R,64]`` fp16, ``w16 [R]`` fp16 -> ``(a_new [R,64]`` fp16, ``bp [R,64]`` int64``)``,
    exactly as the CUDA kernel's own forward step."""
    s = torch.arange(S, device=a16.device)
    pred = s >> 4                                                     # [1024]
    d = (w16[:, None].double() - cb16[None, :].double())              # exact difference
    d16 = f16(d)                                                      # fp16(W - cb)
    if fused:
        cost = f16(a16[:, pred].double() + d16.double() * d16.double())
    else:
        cost = f16(a16[:, pred].double() + f16(d16.double() * d16.double()).double())
    cost = cost.view(-1, P, SR)                                       # [R, p, sr], s = 64p + sr
    bits = cost.view(torch.int16).to(torch.int64) & 0xFFFF            # fp16 bit pattern (costs >= 0)
    packed = (bits << 16) | torch.arange(P, device=a16.device).view(1, P, 1)
    mn = packed.min(dim=1).values                                     # [R, 64]
    a_new = (mn >> 16).to(torch.int16).view(torch.float16)
    return a_new, mn & 0xF


def quantize_ref(W16: torch.Tensor, cb16: torch.Tensor, fused: bool) -> torch.Tensor:
    """The shipped two-pass tail-biting search, in fp16 torch ops: ``W16 [R,128]``,
    ``cb16 [1024]`` -> ``[R,128]`` uint8 symbols in ``[0,16)``."""
    R = W16.shape[0]
    dev = W16.device
    perm1 = torch.tensor([(-1 - ((t + T // 2) % T)) % T for t in range(T)], device=dev)
    perm2 = torch.tensor([(-1 - t) % T for t in range(T)], device=dev)
    a = torch.zeros(R, SR, dtype=torch.float16, device=dev)
    bps = {}
    for t in range(T):
        a, bp = step(a, W16[:, perm1[t]], cb16, fused)
        if t >= T // 2:
            bps[t] = bp
    abits = a.view(torch.int16).to(torch.int64) & 0xFFFF
    state = ((abits << 8) | torch.arange(SR, device=dev)).min(dim=1).values & 0xFF   # argmin, lowest index
    for k in range(T // 2):
        t = T - 1 - k
        bp = bps[t].gather(1, state[:, None]).squeeze(1)
        ext = state + (bp << 6)
        state = ext >> 4
    mid = state
    a = torch.full((R, SR), float("inf"), dtype=torch.float16, device=dev)
    a[torch.arange(R), mid] = 0
    bps = {}
    for t in range(T):
        a, bp = step(a, W16[:, perm2[t]], cb16, fused)
        bps[t] = bp
    Q = torch.empty(R, T, dtype=torch.uint8, device=dev)
    state = mid
    for k in range(T):
        t = T - 1 - k
        bp = bps[t].gather(1, state[:, None]).squeeze(1)
        ext = state + (bp << 6)
        Q[:, k] = (ext & 15).to(torch.uint8)
        state = ext >> 4
    return Q
