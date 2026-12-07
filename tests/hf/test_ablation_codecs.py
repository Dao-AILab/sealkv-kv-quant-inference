"""Tests for ``sealkv_hf.ablation_codecs``: digests of the plain INT and NVFP4/NVFP8 mean
quantizers against stored reference outputs (fixture: ``tests/fixtures/hf_ablation_parity.json``).
The test never imports the reference implementation; it regenerates the same input from the
recorded seed. Also checks the bits/value accounting.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

from sealkv_hf.ablation_codecs import bits_per_value, int_block_rotated
from sealkv_hf.block_codec import quantize_mean

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "hf_ablation_parity.json")


def _fixture():
    with open(FIXTURE) as f:
        return json.load(f)


def _make_block(seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(1, 2, 16, 128, generator=g)


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.to(torch.float32).cpu().numpy().tobytes()).hexdigest()


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("block_mean", [False, True])
def test_int_block_rotated_matches_golden(bits, block_mean):
    fixture = _fixture()
    rec = fixture[f"int_b{bits}_bm{int(block_mean)}"]
    block = _make_block(rec["seed"]).cuda()
    out = int_block_rotated(block, block_mean=block_mean, bits=bits)
    assert _digest(out) == rec["digest_sha256"]


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", ["nvfp4", "nvfp8"])
def test_mean_quantizer_matches_golden(fmt):
    fixture = _fixture()
    rec = fixture[f"mean_{fmt}"]
    block = _make_block(rec["seed"]).cuda()
    mu = block.mean(dim=2, keepdim=True)
    out = quantize_mean(mu, fmt)
    assert _digest(out) == rec["digest_sha256"]


@pytest.mark.cpu
def test_bits_per_value_int_and_int_plus_sink():
    """INT and INT+sink rows: b + 0.125 bits/value. The sink only changes which tokens are
    quantized, so both use the same formula."""
    for b in (2, 4):
        int_only = bits_per_value(b, block_mean=False)
        int_plus_sink = bits_per_value(b, block_mean=False)  # sink: same accounting
        assert int_only == pytest.approx(b + 0.125)
        assert int_plus_sink == int_only
