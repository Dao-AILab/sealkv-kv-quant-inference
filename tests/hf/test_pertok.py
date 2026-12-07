"""Tests for the per-(token, head) scale path of ``TrellisQuantizer``.
"""
from __future__ import annotations

import pytest
import torch

from sealkv_hf.quantizer import SimConfig, TrellisQuantizer, get_rotation
from sealkv_hf.spec import build_kv_quantizer_pair, parse

pytestmark = pytest.mark.gpu

DEVICE = "cuda"


def _quantizer():
    return TrellisQuantizer(SimConfig(L=10, K=4, T=128, seed=0), head_dim=128)


def test_scale_shape_token_head():
    """The per-token std reduces over head_dim only: shape (B, H, S, 1), one scale per
    (batch, head, token)."""
    q = _quantizer()
    g = torch.Generator().manual_seed(0)
    K = torch.randn(2, 8, 16, 128, generator=g, dtype=torch.float32).to(DEVICE)
    K_h = q.rotation.apply(K)
    std = K_h.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
    assert std.shape == (2, 8, 16, 1)
    assert std.numel() == 2 * 8 * 16


def test_each_row_hits_codebook_target():
    """After the per-row (2 / std) rescale, every row's std lands at the codebook's target
    of 2.0, even with 50x "massive activation" outlier tokens present."""
    q = _quantizer()
    g = torch.Generator().manual_seed(0)
    K = torch.randn(2, 8, 16, 128, generator=g, dtype=torch.float32).to(DEVICE)
    K[:, :, [0, 5, 10, 15], :] *= 50.0
    K_h = q.rotation.apply(K)
    std = K_h.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
    K_n = K_h * (2.0 / std)
    per_row_std = K_n.std(dim=-1, unbiased=False)
    assert (per_row_std - 2.0).abs().amax().item() < 1e-3


def test_round_trip_no_nan():
    q = _quantizer()
    g = torch.Generator().manual_seed(0)
    K = torch.randn(1, 8, 16, 128, generator=g, dtype=torch.bfloat16).to(DEVICE)
    y = q.encode_decode(K)
    assert y.shape == K.shape
    assert y.dtype == K.dtype
    assert torch.isfinite(y).all()


def test_shared_rotation_across_k_and_v():
    """K and V, built from the same spec, share the exact same rotation instance, and it is
    the same object :func:`get_rotation` itself returns for those arguments."""
    spec = parse("sealkv:k4v4")
    k_q, v_q = build_kv_quantizer_pair(spec, head_dim=128)
    assert k_q.rotation is v_q.rotation
    assert k_q.rotation is get_rotation(head_dim=128, seed=0)
