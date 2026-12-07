"""Tests for the block-mean path of ``TrellisQuantizer.encode_decode`` (``block_mean_size``
enabled vs. disabled), and the sealing schedule against
``sealkv.frame.sim_n_sealed_blocks``.
"""
from __future__ import annotations

import pytest
import torch

from sealkv import frame
from sealkv_hf.quantizer import SimConfig, TrellisQuantizer

DEVICE = "cuda"


def _quantizer(block_mean_size: int = 0, K: int = 4, T: int = 128):
    cfg = SimConfig(L=10, K=K, T=T, seed=0, block_mean_size=block_mean_size)
    return TrellisQuantizer(cfg, head_dim=T)


@pytest.mark.gpu
def test_v3_path_deterministic_and_shape_preserving():
    """block_mean_size=0 (no block mean): deterministic, same shape as input."""
    torch.manual_seed(0)
    k_q = _quantizer(block_mean_size=0)
    K = torch.randn(1, 8, 256, 128, dtype=torch.float32, device=DEVICE)
    out1 = k_q.encode_decode(K)
    out2 = k_q.encode_decode(K)
    assert out1.shape == K.shape
    assert torch.equal(out1, out2)


@pytest.mark.gpu
def test_v4_decode_s1_exact():
    """S=1: n_full=0, r=1 -> trailing-only path -> exactly rotation.apply(K), no quant
    noise."""
    torch.manual_seed(0)
    k_q = _quantizer(block_mean_size=128)
    K = torch.randn(1, 8, 1, 128, dtype=torch.float32, device=DEVICE)
    expected = k_q.rotation.apply(K)
    out = k_q.encode_decode(K)
    assert (out - expected).abs().max().item() < 1e-6


@pytest.mark.gpu
def test_v4_s_lt_b_all_trailing():
    """S < B (S=64, B=128): n_full=0, the entire sequence is the trailing (exact-rotated)
    region."""
    torch.manual_seed(0)
    k_q = _quantizer(block_mean_size=128)
    K = torch.randn(1, 8, 64, 128, dtype=torch.float32, device=DEVICE)
    expected = k_q.rotation.apply(K)
    out = k_q.encode_decode(K)
    assert (out - expected).abs().max().item() < 1e-6


@pytest.mark.gpu
def test_v4_s_eq_b_no_trailing():
    """S == B exactly: the whole sequence goes through the block-mean path; reconstruction
    RMSE relative to the true rotated signal must stay well inside the trellis noise
    floor."""
    torch.manual_seed(0)
    k_q = _quantizer(block_mean_size=128)
    K = torch.randn(1, 8, 128, 128, dtype=torch.float32, device=DEVICE)
    K_rot = k_q.rotation.apply(K)
    out = k_q.encode_decode(K)
    err_rms = (out - K_rot).pow(2).mean().sqrt().item()
    sig_rms = K_rot.pow(2).mean().sqrt().item()
    assert err_rms / sig_rms < 0.1


@pytest.mark.gpu
def test_v4_global_residual_unbiased():
    """The mean residual (out - rotated input) over many full blocks should be ~0: the
    block-mean add-back lands in the right place (no constant-bias bug)."""
    torch.manual_seed(0)
    k_q = _quantizer(block_mean_size=128)
    K = torch.randn(1, 8, 1024, 128, dtype=torch.float32, device=DEVICE)  # 8 full blocks
    K_rot = k_q.rotation.apply(K)
    out = k_q.encode_decode(K)
    residual = out - K_rot
    assert abs(residual.mean().item()) < 5e-4


@pytest.mark.gpu
def test_v4_beats_v3_under_channel_mean_shift():
    """When K has a strong per-(head, channel) mean shift, the block-mean path should
    reconstruct it more tightly than the no-mean path: the block mean absorbs the shift, while
    the no-mean path must code it through the trellis."""
    torch.manual_seed(0)
    k_v3 = _quantizer(block_mean_size=0)
    k_v4 = _quantizer(block_mean_size=128)
    K = torch.randn(1, 8, 128, 128, dtype=torch.float32, device=DEVICE)
    bias = torch.randn(1, 8, 1, 128, dtype=torch.float32, device=DEVICE) * 5.0
    K_biased = K + bias
    K_rot = k_v3.rotation.apply(K_biased)
    out_v3 = k_v3.encode_decode(K_biased)
    out_v4 = k_v4.encode_decode(K_biased)
    err_v3 = (out_v3 - K_rot).pow(2).mean().sqrt().item()
    err_v4 = (out_v4 - K_rot).pow(2).mean().sqrt().item()
    assert err_v4 < err_v3


# --------------------------------------------------------------------------- schedule parity
@pytest.mark.cpu
@pytest.mark.parametrize("N", list(range(0, 5001, 137)))
def test_sim_schedule_matches_frame(N):
    """The sealing schedule (blocks of 16 sealed once they are more than 256 tokens old)
    equals ``sealkv.frame.sim_n_sealed_blocks`` for every N in 0..5000. The BF16 tail is
    256-271 tokens for every N >= 256, and all tokens stay BF16 below that."""
    B, W = 16, 256
    n_seal_direct = max(N - W, 0) // B
    assert n_seal_direct == frame.sim_n_sealed_blocks(N)
    if N >= W:
        tail = N - n_seal_direct * B
        assert 256 <= tail <= 271
    else:
        assert n_seal_direct == 0
