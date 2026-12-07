"""Randomised Hadamard rotation: ``x @ H`` with ``H = Hadamard @ diag(signs)``. The signs are
balanced (n/2 of +1 and n/2 of -1) and fixed by a seed. The sealkv_hf reference quantizer and
the vLLM plugin both use this module.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch


def walsh_hadamard(n: int) -> torch.Tensor:
    """Normalised Sylvester WHT: symmetric, orthogonal, its own inverse."""
    assert n > 0 and (n & (n - 1)) == 0, n
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


def balanced_signs(n: int, seed: int = 0) -> torch.Tensor:
    """Exactly n/2 of +1 and -1, placed by ``randperm`` with a CPU generator seeded ``seed``."""
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    s = torch.cat([torch.ones(half), -torch.ones(n - half)])
    return s[torch.randperm(n, generator=g)].contiguous()


@lru_cache(maxsize=None)
def _cpu_matrices(head_dim: int, seed: int):
    Hw = walsh_hadamard(head_dim)
    s = balanced_signs(head_dim, seed)
    H = (Hw * s[None, :]).contiguous()          # x @ H  == (x @ Hw) * s  ==  Hw @ diag(s)
    H_inv = (s[:, None] * Hw).contiguous()      # H_inv @ H == I
    return H, H_inv


def matrices(device, head_dim: int = 128, seed: int = 0):
    """(H, H_inv) fp32 on ``device``."""
    H, H_inv = _cpu_matrices(head_dim, seed)
    return H.to(device), H_inv.to(device)


def rotate(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """``x @ H`` in fp32, returned in ``x.dtype``."""
    H, _ = matrices(x.device, x.shape[-1], seed)
    return (x.to(torch.float32) @ H).to(x.dtype)


def unrotate(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """``x @ H_inv`` in fp32, returned in ``x.dtype``."""
    _, H_inv = matrices(x.device, x.shape[-1], seed)
    return (x.to(torch.float32) @ H_inv).to(x.dtype)
