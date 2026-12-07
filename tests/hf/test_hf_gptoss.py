"""Tests for the GPT-OSS Hugging Face hook (``sealkv_hf.hf_gptoss``). No model download: a
tiny synthetic ``GptOssForCausalLM`` (random init, head_dim=64, attention sinks, alternating
full/sliding-window layers) built from a small ``GptOssConfig``.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "hf_codec_parity.json")


def _tiny_gptoss_model(sliding_window=4, num_hidden_layers=4):
    transformers = pytest.importorskip("transformers")
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    layer_types = ["full_attention" if i % 2 == 0 else "sliding_attention"
                  for i in range(num_hidden_layers)]
    config = GptOssConfig(
        num_hidden_layers=num_hidden_layers,
        num_local_experts=2,
        num_experts_per_tok=1,
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        head_dim=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        sliding_window=sliding_window,
        max_position_embeddings=512,
        rope_scaling=None,
        layer_types=layer_types,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = GptOssForCausalLM(config).to("cuda").eval()
    model.config._attn_implementation = "eager"
    return model


def test_rotated_attention_equals_unpatched_when_nothing_is_sealed():
    """With a short sequence (well under sink + block), nothing is ever sealed, so the
    hook's rotation is the only effect; the rotated-then-unrotated attention output must
    equal the stock (unpatched) model's output within rounding."""
    from sealkv_hf import hf_gptoss
    from sealkv_hf.spec import SimSpec

    model = _tiny_gptoss_model()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 6), device="cuda")

    with torch.no_grad():
        baseline = model(input_ids=input_ids, use_cache=False).logits.clone()

    spec = SimSpec(K=4, V=4, T=64, sink=1_000_000, window=1_000_000, block=16)
    with hf_gptoss.install(spec, model, head_dim=64):
        cache = hf_gptoss.build_gptoss_cache(model)
        with torch.no_grad():
            out = model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits

    rel = (out - baseline).abs().max().item() / baseline.abs().max().clamp_min(1e-6).item()
    assert torch.isfinite(out).all()
    assert rel < 1e-3
    stats = hf_gptoss.stats()
    assert stats["rope_calls"] > 0
    assert stats["blocks_sealed"] == 0  # sink so large nothing could ever complete a block


def test_sliding_window_layers_never_sealed():
    from sealkv_hf import hf_gptoss
    from sealkv_hf.spec import SimSpec

    model = _tiny_gptoss_model(sliding_window=4, num_hidden_layers=4)
    sliding = set(hf_gptoss.sliding_layer_indices(model))
    assert sliding == {1, 3}

    spec = SimSpec(K=4, V=4, T=64, sink=0, window=16, block=16)
    with hf_gptoss.install(spec, model, head_dim=64):
        cache = hf_gptoss.build_gptoss_cache(model)
        input_ids = torch.randint(0, model.config.vocab_size, (1, 200), device="cuda")
        with torch.no_grad():
            out = model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits

    stats = hf_gptoss.stats()
    assert torch.isfinite(out).all()
    assert stats["cache_updates"] > 0
    assert stats["blocks_sealed"] > 0
    assert set(stats["sealed_layers"]).isdisjoint(sliding)
    assert set(stats["sealed_layers"]).issubset({0, 2})


def test_sealed_block_matches_t64_fixture():
    """The block codec at T=D=64, K=4 (GPT-OSS's shape) reproduces the stored reference output
    for the same synthetic block (see ``tests/hf/test_hf_vs_served_codec.py``)."""
    from sealkv_hf.block_codec import _cptc_block_rotated
    from sealkv_hf.quantizer import SimConfig, TrellisQuantizer

    with open(FIXTURE) as f:
        rec = json.load(f)["K4_T64"]
    g = torch.Generator(device="cpu").manual_seed(rec["seed"])
    n_out, n_tie = 1, 1
    n_plain = 16 - n_out - n_tie
    plain = torch.randn(1, 2, n_plain, 64, generator=g)
    outlier = torch.randn(1, 2, n_out, 64, generator=g) * 4.0
    grid = torch.randint(-6, 7, (1, 2, n_tie, 64), generator=g).to(torch.float32) * 0.5
    block = torch.cat([plain, outlier, grid], dim=2).cuda()

    q = TrellisQuantizer(SimConfig(L=10, K=4, T=64, seed=0), head_dim=64)
    out = _cptc_block_rotated(q, block, block_mean=True)

    import numpy as np
    arch = np.frombuffer(base64.b64decode(rec["values_f32_b64"]), dtype=np.float32).reshape(rec["shape"])
    mine = out.to(torch.float32).cpu().numpy()
    frac = float((np.abs(mine - arch) > 1e-6).mean())
    assert frac <= 0.20  # documented reference-backend tie-tolerance ceiling at T=64
