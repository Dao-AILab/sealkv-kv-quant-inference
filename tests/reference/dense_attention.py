"""FP32 GQA softmax attention: the reference that the fused decode-kernel tests compare against.

Tests dequantize the cache with the codec under test, then call ``fp32_attn`` on the result.
A mismatch between a kernel's output and ``fp32_attn`` on its dequantized inputs is a kernel
bug, not a codec bug.
"""
from __future__ import annotations

import torch


def fp32_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float) -> torch.Tensor:
    """Grouped-query attention in fp32. ``q`` is ``[B, Hq, D]`` (one query position per
    sequence, i.e. decode-time attention); ``k``/``v`` are ``[B, Hkv, S, D]`` in any dtype and
    are cast to fp32 here. Each of the ``G = Hq / Hkv`` query heads in a group attends to the
    same ``Hkv``-indexed k/v head. Returns ``[B, Hq, D]`` in fp32."""
    B, Hq, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    assert G * Hkv == Hq, f"Hq={Hq} is not a multiple of Hkv={Hkv}"
    k_rep = k.float().repeat_interleave(G, dim=1)
    v_rep = v.float().repeat_interleave(G, dim=1)
    scores = torch.einsum("bhd,bhsd->bhs", q.float(), k_rep) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhs,bhsd->bhd", probs, v_rep)


def relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 error ``||a - b|| / ||b||``, computed in fp32; ``b`` is the reference."""
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()
