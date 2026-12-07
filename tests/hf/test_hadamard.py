"""Hadamard-rotation properties, exercised through ``sealkv_hf.quantizer.get_rotation``. The
rotation is the full-head_dim randomized-sign Sylvester WHT (``sealkv.rotation``).
"""
from __future__ import annotations

import pytest
import torch

from sealkv_hf.quantizer import get_rotation

pytestmark = pytest.mark.gpu

TOL_F32 = 1e-4


def _l2(x: torch.Tensor) -> float:
    return float(x.float().pow(2).sum().sqrt().item())


@pytest.mark.parametrize("head_dim", [64, 128])
def test_l2_preserved(head_dim):
    rot = get_rotation(head_dim=head_dim, seed=0)
    g = torch.Generator().manual_seed(0)
    K = torch.randn(4, 8, 16, head_dim, generator=g, dtype=torch.float32).cuda()
    pre, post = _l2(K), _l2(rot.apply(K))
    rel = abs(pre - post) / max(pre, 1e-12)
    assert rel < TOL_F32


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seed", [0, 7])
def test_round_trip_with_signs(head_dim, seed):
    rot = get_rotation(head_dim=head_dim, seed=seed)
    g = torch.Generator().manual_seed(0)
    K = torch.randn(2, 4, 8, head_dim, generator=g, dtype=torch.float32).cuda()
    K_back = rot.inverse(rot.apply(K))
    assert (K.float() - K_back.float()).abs().amax().item() < TOL_F32


@pytest.mark.parametrize("head_dim", [64, 128])
def test_apply_actually_rotates(head_dim):
    """Sanity: ``apply(K)`` must differ from ``K`` -- otherwise the rotation would be
    silently the identity, a real bug the L2/round-trip checks alone would miss."""
    rot = get_rotation(head_dim=head_dim, seed=0)
    g = torch.Generator().manual_seed(0)
    K = torch.randn(2, 4, 8, head_dim, generator=g, dtype=torch.float32).cuda()
    diff = (K - rot.apply(K)).abs().amax().item()
    assert diff > 0.1


def test_identity_rotation_is_a_true_no_op():
    """``get_rotation(..., identity=True)`` (the ``rot=none`` option) leaves its input
    unchanged."""
    rot = get_rotation(head_dim=128, seed=0, identity=True)
    K = torch.randn(2, 4, 8, 128).cuda()
    assert torch.equal(rot.apply(K), K)
    assert torch.equal(rot.inverse(K), K)
