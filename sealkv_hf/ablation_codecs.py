"""Ablation codecs: plain INT round-to-nearest, with or without a block mean, and the
trellis codec with its block mean stored as NVFP4 or NVFP8.

These are not baselines. They separate how much of the error comes from the rotation, the
block mean, and the trellis code.
"""
from __future__ import annotations

import torch

from .block_codec import _cptc_block_rotated, quantize_mean
from .quantizer import TrellisQuantizer


def int_block_rotated(X_h: torch.Tensor, block_mean: bool, bits: int) -> torch.Tensor:
    """Plain INT symmetric round-to-nearest on one already-rotated block.

    At ``bits=2`` this is effectively ternary {-1, 0, 1} * scale, because the extra negative
    code is unreachable under symmetric absmax scaling.
    """
    orig_dtype = X_h.dtype
    xh = X_h.to(torch.float32)
    if block_mean:
        mu_h = xh.mean(dim=2, keepdim=True)
        base = xh - mu_h
    else:
        mu_h = None
        base = xh
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    amax = base.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / qmax
    q = torch.round(base / scale).clamp_(qmin, qmax)
    out = q * scale
    if block_mean:
        out = out + mu_h
    return out.to(orig_dtype)


def cptc_role_dispatched(k_quantizer: TrellisQuantizer, v_quantizer: TrellisQuantizer,
                         mean_fmt: str = "fp32"):
    """A ``fn(X_h, role) -> X_hat`` closure that uses the K or V quantizer by role, so K and
    V can have different bit widths."""

    def fn(X_h: torch.Tensor, role: str) -> torch.Tensor:
        q = k_quantizer if role == "K" else v_quantizer
        return _cptc_block_rotated(q, X_h, block_mean=True, mean_fmt=mean_fmt)

    return fn


# --------------------------------------------------------------------------- bits/value
CODE_OVERHEAD = 0.125          # one 16-bit bf16 scale per 128-element row
_MEAN_OVERHEAD_PER_16 = {       # mean bits/element, divided by the 16-token block below
    "bf16": 16.0,
    "nvfp8": 8.0,
    "nvfp4": 4.5,
}


def bits_per_value(bits: int, block_mean: bool = False, mean_fmt: str = "bf16") -> float:
    """Bits per value for the ablation codecs.

    - Plain INT: ``bits + 0.125``.
    - Trellis + block mean: ``bits + 0.125 + mean_bits / 16``. ``mean_bits`` is the mean's
      own bits per element (16 for BF16, 8 for NVFP8, 4.5 for NVFP4), spread over the
      16-token block.
    """
    if not block_mean:
        return bits + CODE_OVERHEAD
    if mean_fmt not in _MEAN_OVERHEAD_PER_16:
        raise ValueError(f"unknown mean format {mean_fmt!r} for bits/value accounting")
    return bits + CODE_OVERHEAD + _MEAN_OVERHEAD_PER_16[mean_fmt] / 16.0
