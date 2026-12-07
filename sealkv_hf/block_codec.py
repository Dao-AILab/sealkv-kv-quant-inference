"""Trellis quantization of one already-rotated block of K or V (simulated).

``_cptc_block_rotated`` does the round trip and returns dequantized values in the rotated
basis. ``mean_fmt`` sets how the block mean is stored before it is subtracted. ``"fp32"``
(the default) keeps it exact. ``"bf16"``, ``"nvfp8"``, ``"nvfp4"`` and ``"int4"`` round it
first. The served system stores its mean as INT4.
"""
from __future__ import annotations

from typing import Optional

import torch

from .quantizer import TrellisQuantizer, dequantize


def quantize_mean(mu: torch.Tensor, fmt: str) -> torch.Tensor:
    """Round-trip a block mean ``mu`` (fp32, any shape) through the given storage format.

    ``"fp32"`` adds no error. The other formats exist for the ablation codecs. See the
    README for how the simulated mean differs from the served INT4 mean.
    """
    if fmt == "fp32":
        return mu
    if fmt == "bf16":
        return mu.to(torch.bfloat16).to(torch.float32)
    if fmt == "nvfp8":
        return mu.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    if fmt == "nvfp4":
        return _nvfp4(mu)
    if fmt == "int4":
        amax = mu.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 7.0
        q = torch.round(mu / scale).clamp(-8, 7)
        return q * scale
    raise ValueError(f"unknown mean format {fmt!r}")


_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _nvfp4(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """NVFP4: E2M1 elements with one E4M3 scale per ``block`` elements along the last axis."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block == 0, f"NVFP4 needs the channel dim ({d}) to be a multiple of {block}"
    xb = x.reshape(*orig_shape[:-1], d // block, block)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32).clamp_min(1e-12)
    xn = (xb / scale).clamp(-6.0, 6.0)
    lv = _E2M1_LEVELS.to(x.device)
    mids = (lv[:-1] + lv[1:]) / 2
    idx = torch.searchsorted(mids, xn.abs().contiguous())
    q = lv[idx] * xn.sign()
    return (q * scale).reshape(orig_shape)


def encode_symbols(quantizer: TrellisQuantizer, base: torch.Tensor) -> torch.Tensor:
    """Trellis-encode a mean-subtracted, rotated ``base`` tensor, one row per (token, head).

    The values are rescaled to the codebook's N(0, 4) target first. Returns the raw ``uint8``
    symbols, with the same shape as ``base``.
    """
    T = quantizer.config.T
    std = base.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
    Xn = (base * (2.0 / std)).reshape(-1, T)
    cb = quantizer.codebook.to(Xn.device)
    from sealkv import trellis
    sym = trellis.quantize(Xn.to(torch.float16).contiguous(), cb.to(torch.float16), quantizer.config.K, T)
    return sym.reshape_as(base)


def _cptc_block_rotated(quantizer: TrellisQuantizer, X_h: torch.Tensor, block_mean: bool,
                        mean_fmt: str = "fp32",
                        external_mean: Optional[torch.Tensor] = None) -> torch.Tensor:
    """CPTC round-trip one block that is ALREADY in the rotated basis.

    ``X_h``: ``(batch, H, L, d)`` where ``L`` is a multiple of the caller's block size for
    the block-mean variant, or any length when ``block_mean=False``. Returns the
    quantized-then-dequantized block in the rotated basis, same shape/dtype.

    ``external_mean``, when given, replaces the per-(batch, head, channel) mean of ``X_h``
    with a caller-supplied mean.
    """
    orig_dtype = X_h.dtype
    Kbits = quantizer.config.K
    xh = X_h.to(torch.float32)

    if block_mean:
        mu_h = external_mean.to(torch.float32) if external_mean is not None else xh.mean(dim=2, keepdim=True)
        mu_h = quantize_mean(mu_h, mean_fmt)
        base = xh - mu_h
    else:
        mu_h = None
        base = xh

    std = base.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
    sf = 2.0 / std
    sym = encode_symbols(quantizer, base)
    cb = quantizer.codebook.to(base.device)
    Xn_hat = dequantize(sym, cb, Kbits, quantizer.config.L).to(torch.float32).reshape_as(base)
    out = Xn_hat / sf
    if block_mean:
        out = out + mu_h
    return out.to(orig_dtype)
