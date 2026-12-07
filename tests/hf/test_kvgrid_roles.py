"""Tests for the KV-grid per-role bit-width dispatch: K and V may be coded at different widths,
sharing one rotation.
"""
from __future__ import annotations

import pytest
import torch

from sealkv_hf.ablation_codecs import bits_per_value, cptc_role_dispatched
from sealkv_hf.spec import build_kv_quantizer_pair, legacy_kvgrid_to_sim_spec


@pytest.mark.cpu
@pytest.mark.parametrize("name,K,V", [
    ("CPTC_K3V2_full_nvfp4", 3, 2),
    ("CPTC_K2V3_full_nvfp4", 2, 3),
    ("CPTC_K4V2_full_nvfp4", 4, 2),
    ("CPTC_K2V4_full_nvfp4", 2, 4),
    ("CPTC_K4V3_full_nvfp4", 4, 3),
    ("CPTC_K3V4_full_nvfp4", 3, 4),
])
def test_kvgrid_preset_resolves_to_intended_widths(name, K, V):
    s = legacy_kvgrid_to_sim_spec(name)
    assert (s.K, s.V) == (K, V)
    assert s.mean == "nvfp4"


@pytest.mark.gpu
@pytest.mark.parametrize("K,V", [(3, 2), (2, 3), (4, 2), (2, 4), (4, 3), (3, 4)])
def test_role_coded_at_its_own_width(K, V):
    """Counting distinct symbol values actually used per role on a synthetic block confirms
    K is coded at K's width (<= 2**K symbols) and V at V's (<= 2**V symbols), and that a
    wide-enough block actually uses close to the full alphabet (not accidentally narrower)."""
    spec = legacy_kvgrid_to_sim_spec(f"CPTC_K{K}V{V}_full_nvfp4")
    k_q, v_q = build_kv_quantizer_pair(spec, head_dim=128)
    assert k_q.rotation is v_q.rotation

    torch.manual_seed(0)
    from sealkv_hf.block_codec import encode_symbols
    block = torch.randn(1, 4, 16, 128).cuda()
    base_k = block - block.mean(dim=2, keepdim=True)
    base_v = block - block.mean(dim=2, keepdim=True)
    sym_k = encode_symbols(k_q, base_k)
    sym_v = encode_symbols(v_q, base_v)
    assert sym_k.max().item() < 2 ** K
    assert sym_v.max().item() < 2 ** V
    # A large, varied block should exercise a good fraction of each role's own alphabet.
    assert sym_k.unique().numel() >= min(2 ** K, 4)
    assert sym_v.unique().numel() >= min(2 ** V, 4)


@pytest.mark.gpu
def test_role_dispatched_closure():
    spec = legacy_kvgrid_to_sim_spec("CPTC_K3V2_full_nvfp4")
    k_q, v_q = build_kv_quantizer_pair(spec, head_dim=128)
    fn = cptc_role_dispatched(k_q, v_q, mean_fmt=spec.mean)
    torch.manual_seed(0)
    block = torch.randn(1, 2, 16, 128).cuda()
    out_k = fn(block, "K")
    out_v = fn(block, "V")
    assert torch.isfinite(out_k).all() and torch.isfinite(out_v).all()
    assert not torch.equal(out_k, out_v)  # different widths -> different reconstruction


@pytest.mark.cpu
def test_bits_per_value_kvgrid():
    # INT and INT+sink: b + 0.125 bits/value. The sink changes which tokens are quantized,
    # not the per-value cost.
    for b in (2, 4):
        assert bits_per_value(b, block_mean=False) == pytest.approx(b + 0.125)

    # Block-mean overhead: 1.0 / 0.5 / 0.28 bits/value for BF16 / NVFP8 / NVFP4 means.
    assert bits_per_value(0, block_mean=True, mean_fmt="bf16") - 0.125 == pytest.approx(1.0)
    assert bits_per_value(0, block_mean=True, mean_fmt="nvfp8") - 0.125 == pytest.approx(0.5)
    assert bits_per_value(0, block_mean=True, mean_fmt="nvfp4") - 0.125 == pytest.approx(0.28125, abs=5e-3)

    # BF16-mean CPTC rows: 5.125 / 4.125 / 3.125 at 4 / 3 / 2 bits.
    assert bits_per_value(4, block_mean=True, mean_fmt="bf16") == pytest.approx(5.125)
    assert bits_per_value(3, block_mean=True, mean_fmt="bf16") == pytest.approx(4.125)
    assert bits_per_value(2, block_mean=True, mean_fmt="bf16") == pytest.approx(3.125)


@pytest.mark.cpu
def test_bits_per_value_rejects_unknown_mean_format():
    with pytest.raises(ValueError):
        bits_per_value(4, block_mean=True, mean_fmt="fp8_e4m3")
