"""Attention-sink tests for the block-streaming codec. Exercises the HF path's streaming
block-flush logic (``sealkv_hf.block_codec._cptc_block_rotated`` under the same sink rule
``sealkv_hf.hf_stream`` runs), a real ``DynamicCache`` round trip through
``hf_stream.install_block_streaming_quant`` (test g), and parity with the vLLM per-page sink
math, replicated inline (test h, no vLLM import needed).

The schedule used here is the plain ``target = (S // B) * B`` with no ``window`` subtraction,
so every call into ``install_block_streaming_quant`` below passes ``window=0``.
"""
from __future__ import annotations

import importlib

import pytest
import torch

from sealkv_hf.block_codec import _cptc_block_rotated
from sealkv_hf.hf_stream import _BlockStreamState, install_block_streaming_quant
from sealkv_hf.quantizer import FP16Identity, SimConfig, TrellisQuantizer

pytestmark = pytest.mark.gpu

DEVICE = "cuda"
H, D = 8, 128


def _quantizer():
    return TrellisQuantizer(SimConfig(L=10, K=4, T=128, seed=0), head_dim=D)


def _sink_stream(q, block_size, block_mean, total_tokens, sink, chunk=1, data=None):
    """Grow a rotated cache one chunk at a time, quantizing completed blocks in place with
    ``qlo = max(lo, sink)``. Returns ``(cache, ref, target)``."""
    B = block_size
    state = _BlockStreamState()
    cache = torch.empty(1, H, 0, D, device=DEVICE)
    ref = torch.empty(1, H, 0, D, device=DEVICE)
    if data is None:
        torch.manual_seed(0)
        data = torch.randn(1, H, total_tokens, D, device=DEVICE)
    pos = 0
    while pos < total_tokens:
        n = min(chunk, total_tokens - pos)
        new_rot = q.rotation.apply(data[:, :, pos:pos + n, :].float())
        cache = torch.cat([cache, new_rot], dim=2)
        ref = torch.cat([ref, new_rot.clone()], dim=2)
        S = cache.shape[2]
        target = (S // B) * B
        n_done = state.n_quant.get((0, "K"), 0)
        for lo in range(n_done, target, B):
            hi = lo + B
            qlo = max(lo, sink)
            if qlo < hi:
                cache[:, :, qlo:hi, :] = _cptc_block_rotated(q, cache[:, :, qlo:hi, :], block_mean)
        state.n_quant[(0, "K")] = target
        pos += n
    target = (cache.shape[2] // B) * B
    return cache, ref, target


def _bruteforce_reference(q, ref, block_size, block_mean, sink):
    B = block_size
    S = ref.shape[2]
    target = (S // B) * B
    out = ref.clone()
    for lo in range(0, target, B):
        hi = lo + B
        qlo = max(lo, sink)
        if qlo < hi:
            out[:, :, qlo:hi, :] = _cptc_block_rotated(q, out[:, :, qlo:hi, :], block_mean)
    return out


def test_a_sink0_byte_identical_to_no_sink():
    """sink=0 must reproduce the exact same cache as a loop with no sink concept at all."""
    q = _quantizer()
    B, S = 256, 600
    torch.manual_seed(3)
    data = torch.randn(1, H, S, D, device=DEVICE)

    cache_sink0, _, _ = _sink_stream(q, B, block_mean=True, total_tokens=S, sink=0, data=data)

    state = _BlockStreamState()
    cache_plain = torch.empty(1, H, 0, D, device=DEVICE)
    pos = 0
    while pos < S:
        new = data[:, :, pos:pos + 1, :]
        cache_plain = torch.cat([cache_plain, q.rotation.apply(new.float())], dim=2)
        SS = cache_plain.shape[2]
        target = (SS // B) * B
        n_done = state.n_quant.get((0, "K"), 0)
        for lo in range(n_done, target, B):
            hi = lo + B
            cache_plain[:, :, lo:hi, :] = _cptc_block_rotated(q, cache_plain[:, :, lo:hi, :], True)
        state.n_quant[(0, "K")] = target
        pos += 1

    assert torch.equal(cache_sink0, cache_plain)


@pytest.mark.parametrize("sink", [32, 64, 128, 256])
def test_b_sink_region_untouched(sink):
    q = _quantizer()
    B, S = 256, 600
    cache, ref, _ = _sink_stream(q, B, block_mean=True, total_tokens=S, sink=sink)
    assert torch.equal(cache[:, :, :sink, :], ref[:, :, :sink, :])


@pytest.mark.parametrize("sink", [32, 64, 128, 256])
def test_c_recent_window_fp16(sink):
    q = _quantizer()
    B, S = 256, 600  # target = 512
    cache, ref, target = _sink_stream(q, B, block_mean=True, total_tokens=S, sink=sink)
    assert target == 512
    assert torch.equal(cache[:, :, target:, :], ref[:, :, target:, :])


@pytest.mark.parametrize("sink", [32, 64, 128, 256])
def test_d_quantized_region_matches_bruteforce(sink):
    q = _quantizer()
    B, S = 256, 600
    torch.manual_seed(11)
    data = torch.randn(1, H, S, D, device=DEVICE)
    cache, ref, target = _sink_stream(q, B, block_mean=True, total_tokens=S, sink=sink, data=data)
    bf = _bruteforce_reference(q, ref, B, block_mean=True, sink=sink)
    assert torch.equal(cache, bf)
    # The quantized region actually changed (was not left FP16).
    assert (cache[:, :, sink:target, :] - ref[:, :, sink:target, :]).abs().max().item() > 1e-4


def test_e_distinct_caches():
    """All four sink sizes produce distinct caches (proves the sub-block split, not just
    block-granularity rounding): block 0 is complete (B=256, S=600 -> target=512)."""
    q = _quantizer()
    B, S = 256, 600
    torch.manual_seed(5)
    data = torch.randn(1, H, S, D, device=DEVICE)
    caches = {sink: _sink_stream(q, B, True, S, sink, data=data)[0] for sink in (32, 64, 128, 256)}
    sinks = sorted(caches)
    for i in range(len(sinks)):
        for j in range(i + 1, len(sinks)):
            diff = (caches[sinks[i]] - caches[sinks[j]]).abs().max().item()
            assert diff > 1e-4, f"sink={sinks[i]} vs sink={sinks[j]} not distinct"


def test_f_partial_block_mean_over_sink_to_b():
    """The partial first block's mean is over [sink, B) only, not [0, B)."""
    q = _quantizer()
    B, sink = 256, 64
    torch.manual_seed(9)
    data = torch.randn(1, H, B, D, device=DEVICE)
    rot = q.rotation.apply(data.float())

    partial = rot[:, :, sink:, :].clone()
    out_partial = _cptc_block_rotated(q, partial, block_mean=True)
    mean_partial = partial.to(torch.float32).mean(dim=2, keepdim=True)
    mean_full = rot.to(torch.float32).mean(dim=2, keepdim=True)
    mean_diff = (mean_partial - mean_full).abs().max().item()

    out_mean = out_partial.to(torch.float32).mean(dim=2, keepdim=True)
    err_to_partial = (out_mean - mean_partial).abs().max().item()
    err_to_full = (out_mean - mean_full).abs().max().item()

    assert mean_diff > 1e-3
    assert err_to_partial < 0.25 * err_to_full
    assert err_to_partial < 5e-2


def test_g_install_dynamiccache_roundtrip():
    """End to end: drive ``install_block_streaming_quant`` on a tiny stand-in model with a
    real ``DynamicCache`` round trip and check the sink invariants on the live cache."""
    try:
        from transformers.cache_utils import DynamicCache
    except Exception as e:
        pytest.skip(f"transformers cache_utils unavailable: {e}")
    fake_modtype = "llama"
    try:
        mod = importlib.import_module(f"transformers.models.{fake_modtype}.modeling_{fake_modtype}")
    except Exception as e:
        pytest.skip(f"no modeling_{fake_modtype}: {e}")
    if not hasattr(mod, "apply_rotary_pos_emb"):
        pytest.skip("no apply_rotary_pos_emb")

    q = _quantizer()
    B, S, sink = 256, 600, 64
    torch.manual_seed(2)
    data = torch.randn(1, H, S, D, device=DEVICE)

    class _Cfg:
        model_type = fake_modtype

    class _FakeModel:
        config = _Cfg()

    v_identity = FP16Identity()
    # Per-token reference (matches how install's patched_update rotates each new token).
    ref = torch.cat([q.rotation.apply(data[:, :, p:p + 1, :].float()) for p in range(S)], dim=2)

    with install_block_streaming_quant(_FakeModel(), q, v_identity, head_dim=D,
                                       block_size=B, block_mean=True, sink=sink, window=0):
        cache = DynamicCache()
        for pos in range(S):
            k_new = data[:, :, pos:pos + 1, :]
            v_new = data[:, :, pos:pos + 1, :]
            k_full, _ = cache.update(k_new, v_new, 0)
        live = k_full.detach().clone()

    target = (S // B) * B
    assert torch.equal(live[:, :, :sink, :], ref[:, :, :sink, :])
    assert torch.equal(live[:, :, target:, :], ref[:, :, target:, :])
    bf = _bruteforce_reference(q, ref, B, block_mean=True, sink=sink)
    assert torch.equal(live, bf)
    assert (live[:, :, sink:target, :] - ref[:, :, sink:target, :]).abs().max().item() > 1e-4


@pytest.mark.parametrize("sink", [0, 32, 64, 128, 256])
def test_h_vllm_page_math_parity_with_hf(sink):
    """The vLLM paged-layout sink math (per-page ``s_local = max(0, sink - blk*B)``;
    quantize page slots ``[s_local, B)``; skip the page when ``s_local >= B``) must produce
    a cache bit-identical to the HF path's ``_stream_role`` sink loop, for the same rotated
    input. Replicates ``vllm_stream``'s exact page loop without needing vLLM installed."""
    q = _quantizer()
    B, S = 256, 600
    torch.manual_seed(13)
    data = torch.randn(1, H, S, D, device=DEVICE)
    rot = torch.cat([q.rotation.apply(data[:, :, p:p + 1, :].float()) for p in range(S)], dim=2)

    def hf_path():
        cache = rot.clone()
        target = (S // B) * B
        for lo in range(0, target, B):
            hi = lo + B
            qlo = max(lo, sink)
            if qlo < hi:
                cache[:, :, qlo:hi, :] = _cptc_block_rotated(q, cache[:, :, qlo:hi, :], True)
        return cache

    def vllm_page_path():
        n_complete = S // B
        pages = [rot[0, :, blk * B:(blk + 1) * B, :].permute(1, 0, 2).contiguous()
                 for blk in range(n_complete)]
        for blk in range(n_complete):
            s_local = max(0, sink - blk * B)
            if s_local >= B:
                continue
            page = pages[blk]
            sub = page[s_local:]
            x_rot = sub.permute(1, 0, 2).unsqueeze(0)
            qdq = _cptc_block_rotated(q, x_rot, True)
            pages[blk][s_local:].copy_(qdq.squeeze(0).permute(1, 0, 2).to(page.dtype))
        out = rot.clone()
        for blk in range(n_complete):
            out[0, :, blk * B:(blk + 1) * B, :] = pages[blk].permute(1, 0, 2)
        return out

    assert torch.equal(hf_path(), vllm_page_path())
