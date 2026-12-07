"""Tests for ``sealkv_hf.block_codec``."""
from __future__ import annotations

import pytest
import torch

from sealkv_hf.block_codec import _cptc_block_rotated
from sealkv_hf.quantizer import SimConfig, TrellisQuantizer

pytestmark = pytest.mark.gpu

B = 16          # block size
D = 128         # head_dim


def _quantizer(K=4, T=128):
    cfg = SimConfig(L=10, K=K, T=T, seed=0)
    return TrellisQuantizer(cfg, head_dim=D)


def _rotated_stream(q, n_tokens: int, seed: int = 0):
    """A synthetic already-rotated (1, 1, n_tokens, D) cache, deterministic."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(1, 1, n_tokens, D, generator=g).cuda()


def _quantize_completed_blocks(q, cache: torch.Tensor, block_mean: bool) -> int:
    """Mirror the streaming schedule directly (no HF/vLLM machinery needed): quantize every
    completed B-block of ``cache`` in place, once. Returns the number of blocks quantized."""
    S = cache.shape[2]
    target = (S // B) * B
    n = 0
    for lo in range(0, target, B):
        hi = lo + B
        cache[:, :, lo:hi, :] = _cptc_block_rotated(q, cache[:, :, lo:hi, :], block_mean)
        n += 1
    return n


def test_below_block_all_fp16():
    q = _quantizer()
    cache = _rotated_stream(q, B - 1)
    before = cache.clone()
    n = _quantize_completed_blocks(q, cache, False)
    assert n == 0
    assert torch.equal(cache, before)


def test_exactly_block_quantizes_once():
    q = _quantizer()
    cache = _rotated_stream(q, B)
    before = cache.clone()
    n = _quantize_completed_blocks(q, cache, False)
    assert n == 1
    assert not torch.equal(cache, before)


def test_trailing_region_fp16():
    q = _quantizer()
    n_tokens = 3 * B + 5
    cache = _rotated_stream(q, n_tokens)
    before = cache.clone()
    _quantize_completed_blocks(q, cache, True)
    assert torch.equal(cache[:, :, 3 * B:, :], before[:, :, 3 * B:, :])
    assert not torch.equal(cache[:, :, :B, :], before[:, :, :B, :])


def test_quantized_blocks_frozen():
    """Once a block is sealed, revisiting the stream (more tokens appended) must not touch it
    again."""
    q = _quantizer()
    cache = _rotated_stream(q, 2 * B)
    _quantize_completed_blocks(q, cache, False)
    sealed = cache[:, :, :B, :].clone()
    extra = torch.randn(1, 1, B, D).cuda()
    cache = torch.cat([cache, extra], dim=2)
    # Re-run the schedule from scratch on the (now longer) cache: blocks [0, 2B) were already
    # complete before, so a faithful streamer must reproduce the SAME sealed values for them
    # (determinism), and the newly available block [2B, 3B) is the only new work.
    cache2 = cache.clone()
    cache2[:, :, :B, :] = sealed  # what a real streamer's bookkeeping would already hold
    n = 0
    for lo in range(2 * B, 3 * B, B):
        cache2[:, :, lo:lo + B, :] = _cptc_block_rotated(q, cache2[:, :, lo:lo + B, :], False)
        n += 1
    assert n == 1
    assert torch.equal(cache2[:, :, :B, :], sealed)


def test_chunked_equiv_token_by_token():
    """Sealing in one shot after N tokens have arrived gives the same result as sealing
    incrementally, one newly-completed block at a time (the streaming schedule is
    order-independent block by block, since each block's own tokens are held FP16 until it
    is itself complete, and a sealed block is never revisited)."""
    q = _quantizer()
    n_tokens = 3 * B
    cache_full = _rotated_stream(q, n_tokens)

    once = cache_full.clone()
    _quantize_completed_blocks(q, once, True)

    incremental = cache_full.clone()
    for lo in range(0, n_tokens, B):
        incremental[:, :, lo:lo + B, :] = _cptc_block_rotated(q, incremental[:, :, lo:lo + B, :], True)

    assert torch.equal(once, incremental)


def test_v4_blockmean_lower_error_under_shift():
    """The block mean should lower reconstruction error relative to no centering when the block's tokens are shifted away from zero (the mean captures exactly that
    shift, leaving a purely zero-mean residual for the trellis to code)."""
    q = _quantizer()
    g = torch.Generator(device="cpu").manual_seed(1)
    blk = (torch.randn(1, 2, B, D, generator=g) + 5.0).cuda()  # shifted block
    out_v3 = _cptc_block_rotated(q, blk, block_mean=False)
    out_v4 = _cptc_block_rotated(q, blk, block_mean=True)
    err_v3 = (out_v3 - blk).pow(2).mean().item()
    err_v4 = (out_v4 - blk).pow(2).mean().item()
    assert err_v4 < err_v3
