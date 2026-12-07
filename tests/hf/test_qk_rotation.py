"""Bilinear invariance and rotation-sharing tests.
"""
from __future__ import annotations

import pytest
import torch

from sealkv_hf.quantizer import SimConfig, TrellisQuantizer, get_rotation

pytestmark = pytest.mark.gpu

DEVICE = "cuda"


def test_bilinear_invariance_unsigned():
    """(Q @ H)(K @ H)^T == Q K^T: rotating both Q and K by the same orthogonal H leaves the
    attention score unchanged. The cache rotation relies on this identity."""
    g = torch.Generator().manual_seed(0)
    head_dim = 128
    Q = torch.randn(1, 8, 16, head_dim, generator=g, dtype=torch.float32).to(DEVICE)
    K = torch.randn(1, 8, 16, head_dim, generator=g, dtype=torch.float32).to(DEVICE)
    rot = get_rotation(head_dim=head_dim, seed=7)
    Q_h, K_h = rot.apply(Q), rot.apply(K)
    QK = Q @ K.transpose(-1, -2)
    QK_h = Q_h @ K_h.transpose(-1, -2)
    assert (QK - QK_h).abs().amax().item() < 1e-4


def test_bilinear_invariance_signed():
    """The shipped rotation (randomized ±1 signs, ``sealkv.rotation``'s default) also
    preserves the attention score: H_signed H_signed^T == I."""
    g = torch.Generator().manual_seed(0)
    head_dim = 128
    Q = torch.randn(1, 4, 8, head_dim, generator=g, dtype=torch.float32).to(DEVICE)
    K = torch.randn(1, 4, 8, head_dim, generator=g, dtype=torch.float32).to(DEVICE)
    rot = get_rotation(head_dim=head_dim, seed=42)
    Q_h, K_h = rot.apply(Q), rot.apply(K)
    QK = Q @ K.transpose(-1, -2)
    QK_h = Q_h @ K_h.transpose(-1, -2)
    assert (QK - QK_h).abs().amax().item() < 1e-4


def test_rotation_instance_shared():
    """A quantizer's ``.rotation`` and an independent ``get_rotation(...)`` call with the
    same key must be the byte-identical object (so the Q-side rotation and the K/V-side
    cache patch never desync); a different seed gives a different object."""
    head_dim = 128
    k_q = TrellisQuantizer(SimConfig(seed=0), head_dim=head_dim)
    rot_independent = get_rotation(head_dim=head_dim, seed=0)
    assert k_q.rotation is rot_independent

    rot_other_seed = get_rotation(head_dim=head_dim, seed=99)
    assert rot_other_seed is not k_q.rotation


def test_encode_decode_no_nan():
    q = TrellisQuantizer(SimConfig(), head_dim=128)
    g = torch.Generator().manual_seed(0)
    K = torch.randn(2, 4, 16, 128, generator=g, dtype=torch.bfloat16).to(DEVICE)
    y = q.encode_decode(K)
    assert y.shape == K.shape
    assert y.dtype == K.dtype
    assert torch.isfinite(y).all()


def test_round_trip_in_rotated_basis_recovers_input():
    """Manually un-rotating ``encode_decode``'s output (which stays rotated in the cache, by
    design) should approximately recover the original K, modulo quantization noise."""
    q = TrellisQuantizer(SimConfig(), head_dim=128)
    g = torch.Generator().manual_seed(0)
    K = torch.randn(2, 4, 16, 128, generator=g, dtype=torch.float32).to(DEVICE)
    K_rotated_quantized = q.encode_decode(K)
    K_recovered = q.rotation.inverse(K_rotated_quantized)
    assert (K - K_recovered).abs().mean().item() < 0.5
