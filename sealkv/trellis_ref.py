"""Reference tail-biting Viterbi search in pure PyTorch.

State convention (the same rule as sealkv.codec's dequant): for a length-T cyclic sequence of
K-bit symbols sym[0..T-1], value d is decoded from an L-bit state

    state[d] = sym[d] | sym[d+1] << K | sym[d+2] << 2K | ...  (indices mod T), masked to L bits

built from the ``ceil(L/K)`` symbols starting at d. The minimum-error tail-biting assignment is
found by trying every candidate cut state s0. For each s0, the best length-T path that starts
and ends at s0 comes from an ordinary Viterbi recursion, and the answer is the s0 with the
lowest closed-loop cost. All cuts run in one batched DP. The search is exact, at a cost of
``2**(L-K)`` times the arithmetic of a linear Viterbi.
"""
from __future__ import annotations

import torch

L = 10


def _window(K: int) -> int:
    """ceil(L / K): number of consecutive symbols any one position's state depends on."""
    return -(-L // K)


@torch.no_grad()
def quantize(W: torch.Tensor, codebook: torch.Tensor, K: int, T: int) -> torch.Tensor:
    """Tail-biting Viterbi quantize. ``W`` is ``[N, T]`` (any float dtype), ``codebook`` is
    ``[2**L]`` (any float dtype). Returns ``[N, T]`` uint8 symbols in ``[0, 2**K)``. Costs are
    accumulated in fp32.
    """
    assert W.dim() == 2 and W.shape[1] == T, tuple(W.shape)
    assert 1 <= K <= 8 and K * T >= L
    dev = W.device
    N = W.shape[0]
    Wf = W.to(torch.float32)
    cb = codebook.to(torch.float32).to(dev)

    P = 1 << K                                  # branches per step
    RB = max(0, L - K)
    S = 1 << RB                                  # reduced-state count = number of candidate cuts

    # full_state(ctx, p) = p | (ctx << K), masked to L bits -- matches codec.py's state rule
    ctx_idx = torch.arange(S, device=dev, dtype=torch.int64)
    p_idx = torch.arange(P, device=dev, dtype=torch.int64)
    full_state = (p_idx[None, :] | (ctx_idx[:, None] << K)) & ((1 << L) - 1)   # [S, P]
    new_ctx = ((ctx_idx[:, None] << K) | p_idx[None, :]) & (S - 1)             # [S, P]
    cbv = cb[full_state]                                                      # [S, P] fp32 values

    # Precompute, once, the (ctx, p) group feeding each new reduced state nc: static (depends
    # only on K, L), sorted so the lowest flat index (ctx * P + p) in a group is first -- this
    # is what makes the per-step reduction pick the lowest index on an exact cost tie.
    flat_new_ctx = new_ctx.reshape(S * P)
    order = torch.argsort(flat_new_ctx, stable=True)
    counts = torch.bincount(flat_new_ctx, minlength=S)
    starts = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), counts]), 0)
    group_idx = [order[int(starts[nc]):int(starts[nc + 1])] for nc in range(S)]

    col_order = list(range(T - 1, -1, -1))       # decreasing: state[d] looks at sym[d..d+w-1]
    NEG_INF_COST = float("inf")

    # a[n, s0, r]: best cost so far of a path that started at reduced state s0 and is now at
    # state r. All S cuts run in parallel; a[.., s0, s0] after T steps is the valid decode.
    a = torch.zeros(N, S, S, device=dev, dtype=torch.float32)
    for s0 in range(S):
        mask = torch.full((S,), NEG_INF_COST, device=dev)
        mask[s0] = 0.0
        a[:, s0, :] = mask

    back_ctx = torch.empty(T, N, S, S, dtype=torch.int64, device=dev)
    back_p = torch.empty(T, N, S, S, dtype=torch.int64, device=dev)
    for i, d in enumerate(col_order):
        target = Wf[:, d]                                                    # [N]
        diff = target[:, None, None, None] - cbv[None, None, :, :]           # [N, 1, S, P]
        step_cost = diff * diff + a[:, :, :, None]                          # [N, S0, R, P]
        flat_cost = step_cost.reshape(N, S, S * P)
        out = torch.empty(N, S, S, device=dev)
        out_idx = torch.empty(N, S, S, dtype=torch.int64, device=dev)
        for nc in range(S):
            g = group_idx[nc]
            seg = flat_cost[:, :, g]                                          # [N, S0, len(g)]
            mval, mloc = seg.min(dim=-1)
            out[:, :, nc] = mval
            out_idx[:, :, nc] = g[mloc]
        back_ctx[i] = out_idx // P
        back_p[i] = out_idx % P
        a = out

    # a[n, s0, r] now holds, for every cut s0, the best cost of a full-period path from s0
    # ending at r. The valid tail-biting decode for cut s0 is the one ending at r = s0.
    closed = a[:, torch.arange(S, device=dev), torch.arange(S, device=dev)]   # [N, S]
    best_s0 = torch.argmin(closed, dim=-1)                                    # [N] lowest s0 on ties

    sym = torch.empty(N, T, dtype=torch.uint8, device=dev)
    r = best_s0.clone()
    s0 = best_s0
    for i in range(T - 1, -1, -1):
        d = col_order[i]
        p = back_p[i][torch.arange(N, device=dev), s0, r]
        sym[:, d] = p.to(torch.uint8)
        r = back_ctx[i][torch.arange(N, device=dev), s0, r]
    return sym
