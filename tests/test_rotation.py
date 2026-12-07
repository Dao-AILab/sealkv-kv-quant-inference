"""CPU tests for ``sealkv.rotation``: orthogonality, sign balance, determinism, the attention
identity the rotation depends on, and a pinned digest of the matrices."""
import hashlib

import pytest
import torch

from sealkv import rotation

pytestmark = pytest.mark.cpu

D = 128


def test_orthonormal():
    H, H_inv = rotation.matrices("cpu", D, seed=0)
    I = H @ H_inv
    assert (I - torch.eye(D)).abs().max().item() <= 1e-6
    assert (H @ H.T - torch.eye(D)).abs().max().item() <= 1e-6  # symmetric WHT * balanced signs


def test_balanced_signs():
    s = rotation.balanced_signs(D, seed=0)
    assert int((s > 0).sum()) == D // 2
    assert int((s < 0).sum()) == D // 2


def test_deterministic_across_calls():
    s1 = rotation.balanced_signs(D, seed=0)
    s2 = rotation.balanced_signs(D, seed=0)
    assert torch.equal(s1, s2)
    H1, _ = rotation.matrices("cpu", D, seed=0)
    H2, _ = rotation.matrices("cpu", D, seed=0)
    assert torch.equal(H1, H2)


def test_rotate_unrotate_roundtrip():
    x = torch.randn(9, D, dtype=torch.float32)
    y = rotation.unrotate(rotation.rotate(x))
    assert (y - x).abs().max().item() <= 5e-6


def test_attention_identity():
    torch.manual_seed(0)
    q = torch.randn(8, D)
    k = torch.randn(300, D)
    v = torch.randn(300, D)
    qr, kr, vr = rotation.rotate(q), rotation.rotate(k), rotation.rotate(v)
    s = torch.softmax(q @ k.T / D ** 0.5, -1)
    sr = torch.softmax(qr @ kr.T / D ** 0.5, -1)
    assert (s - sr).abs().max().item() < 1e-5
    o = s @ v
    o_r = rotation.unrotate(sr @ vr)
    assert (o - o_r).abs().max().item() < 1e-4


def test_digest_pinned():
    """Digest of the fp32 (H, H_inv) matrices at seed 0, D=128. Regression pin for the
    deterministic construction (Sylvester WHT times balanced signs)."""
    H, H_inv = rotation.matrices("cpu", D, seed=0)
    assert hashlib.sha256(H.numpy().tobytes()).hexdigest() == (
        "c22b9e5c2f1908dae4235320fefaa68fdfdebc1041e3977630493ecb64a2497a")
    assert hashlib.sha256(H_inv.numpy().tobytes()).hexdigest() == (
        "28121ee40eca32ddba8a55d7541ea780cd04b060b2e49834965e00cf2b3c925e")
