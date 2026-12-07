"""GPT-OSS hook for the simulated quantizer on Hugging Face models.

GPT-OSS attention has the structure :mod:`sealkv_hf.hf_stream` patches generically. This module
adds sliding-window handling: GPT-OSS alternates full layers with 128-token sliding layers, and a
sliding layer's cache returns the full concatenation, so its shape does not identify it. The
sliding layer indices are passed as ``skip_layer``, so those layers are never quantized. Their
Q and K are still rotated, so attention matches BF16 up to rounding.
"""
from __future__ import annotations

import contextlib
from typing import Iterator

from . import hf_stream
from .spec import parse


@contextlib.contextmanager
def install(spec, model, head_dim: int = 64) -> Iterator[None]:
    """Install the SealKV streaming codec on a GPT-OSS ``transformers`` model. ``spec`` is a
    :class:`sealkv_hf.spec.SimSpec` or a spec string (``T`` should be 64,
    matching GPT-OSS's head_dim). Sliding-window layers are passed as a ``skip_layer``
    predicate (see the module docstring) so they are never sealed."""
    if isinstance(spec, str):
        spec = parse(spec)
    if spec.T != head_dim:
        raise ValueError(f"spec.T={spec.T} != head_dim={head_dim} (GPT-OSS needs T == head_dim)")
    sliding = set(sliding_layer_indices(model))
    with hf_stream.install(spec, model, head_dim=head_dim, skip_layer=lambda i: i in sliding):
        yield


def build_gptoss_cache(model):
    """A ``DynamicCache`` built from ``model.config`` so GPT-OSS's sliding-attention layers
    automatically crop to ``config.sliding_window - 1`` tokens on every write (see the
    module docstring)."""
    from transformers.cache_utils import DynamicCache
    return DynamicCache(config=model.config)


def sliding_layer_indices(model) -> list:
    """Layer indices whose ``config.layer_types`` entry is ``"sliding_attention"``."""
    layer_types = getattr(model.config, "layer_types", None) or []
    return [i for i, t in enumerate(layer_types) if t == "sliding_attention"]


def stats() -> dict:
    """Re-exported for convenience: see :func:`sealkv_hf.hf_stream.stats`."""
    return hf_stream.stats()
