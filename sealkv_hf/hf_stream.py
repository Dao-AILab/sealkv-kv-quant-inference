"""Online block-streaming KV quantization for Hugging Face ``transformers`` (simulated).

The trailing ``window`` positions stay unquantized. A full block that falls outside the window
is quantized once. The first ``sink`` tokens are never quantized, and a block that straddles
the sink is quantized only from the sink onward. K and V are rotated on every write, Q is
rotated by a patched RoPE, and the output is un-rotated before ``o_proj``.
:func:`install` is the convenience wrapper around :func:`install_block_streaming_quant`.
"""
from __future__ import annotations

import contextlib
import importlib
from typing import Iterator, Optional

import torch

from .block_codec import _cptc_block_rotated
from .quantizer import FP16Identity, TrellisQuantizer


class _BlockStreamState:
    """Per-(layer, role) running count of positions already CPTC-quantized.

    ``n_quant[(layer_idx, role)]`` is always a multiple of ``block_size`` and marks the
    boundary: positions ``[0, n_quant)`` are quantized-permanent; ``[n_quant, S)`` are the
    FP16 trailing region (at most ``block_size - 1`` of them after each step).
    """

    def __init__(self):
        self.n_quant: dict = {}

    def reset(self):
        self.n_quant.clear()


# Counters, reset by each ``install_block_streaming_quant`` call: patch firings, blocks
# sealed, and which layers were sealed. Used to check that the patches ran and that sealing
# touched only the expected layers.
_STATS = {"rope_calls": 0, "cache_updates": 0, "blocks_sealed": 0, "sealed_layers": set()}


def stats() -> dict:
    """A snapshot of the proof counters accumulated by the most recent (or still active)
    ``install_block_streaming_quant`` call."""
    return {
        "rope_calls": _STATS["rope_calls"],
        "cache_updates": _STATS["cache_updates"],
        "blocks_sealed": _STATS["blocks_sealed"],
        "sealed_layers": sorted(_STATS["sealed_layers"]),
    }


def _reset_stats() -> None:
    _STATS["rope_calls"] = 0
    _STATS["cache_updates"] = 0
    _STATS["blocks_sealed"] = 0
    _STATS["sealed_layers"] = set()


@contextlib.contextmanager
def install_block_streaming_quant(
    model,
    k_quantizer: TrellisQuantizer,
    v_quantizer: Optional[TrellisQuantizer],
    head_dim: int,
    block_size: int,
    block_mean: bool,
    sink: int = 0,
    window: int = 256,
    mean_fmt: str = "fp32",
    skip_layer=None,
) -> Iterator[None]:
    """Faithful online block-streaming K(/V) quantization on a HF model.

    - K is rotated on every write; every block that has fallen more than ``window`` tokens
      behind the sequence's current length is CPTC-quantized in place (in B-token pieces);
      the trailing ``window`` (rounded down to a multiple of ``B``) positions stay FP16.
    - Q is rotated at attention time (``apply_rotary_pos_emb`` patch).
    - ``v_quantizer`` not ``None`` and not :class:`FP16Identity`: V is rotated and
      block-streamed the same way, and the attention output is un-rotated before ``o_proj``.
      ``None`` (or :class:`FP16Identity`): V untouched (K-only).
    - K and V quantizers must share the same ``.rotation`` instance.
    - ``skip_layer``, if given, is a ``(layer_idx) -> bool`` predicate. Layers it returns
      ``True`` for are never sealed. Q and K are still rotated there. Used for GPT-OSS
      sliding-window layers, whose cache returns the full, uncropped concatenation, so the
      layer cannot be identified from the cache length.
    """
    sink = int(sink)
    window = int(window)
    if sink < 0:
        raise ValueError(f"install_block_streaming_quant: sink must be >= 0, got {sink}")
    if window < 0:
        raise ValueError(f"install_block_streaming_quant: window must be >= 0, got {window}")
    if window % block_size != 0:
        raise ValueError(f"window ({window}) must be a multiple of block_size ({block_size})")

    rotation = getattr(k_quantizer, "rotation", None)
    if rotation is None:
        raise RuntimeError("install_block_streaming_quant: k_quantizer needs .rotation")

    v_is_real = v_quantizer is not None and not isinstance(v_quantizer, FP16Identity)
    if v_is_real:
        v_rot = getattr(v_quantizer, "rotation", None)
        if v_rot is not rotation:
            raise RuntimeError("K and V must share the same rotation instance")

    state = _BlockStreamState()
    _reset_stats()

    family = getattr(getattr(model, "config", None), "model_type", None)
    if not family:
        raise RuntimeError("install_block_streaming_quant: no model_type")
    mod = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    if not hasattr(mod, "apply_rotary_pos_emb"):
        raise RuntimeError(f"{family} has no apply_rotary_pos_emb")
    original_rope = mod.apply_rotary_pos_emb

    def patched_rope(*args, **kwargs):
        _STATS["rope_calls"] += 1
        q_emb, k_emb = original_rope(*args, **kwargs)
        return rotation.apply(q_emb), k_emb  # rotate Q; K rotated in the cache patch

    from transformers.cache_utils import DynamicCache
    original_update = DynamicCache.update

    def _stream_role(cache_full: torch.Tensor, layer_idx: int, role: str, quantizer) -> None:
        """In-place: quantize all newly-completed B-blocks of ``cache_full``.

        ``cache_full``: ``(batch, H, S, d)`` rotated FP16 cache tensor (the live cache).
        For each completed block ``[lo, lo + B)`` the actually-quantized sub-range is
        ``[qlo, lo + B)`` with ``qlo = max(lo, sink)``: full block when ``sink <= lo``,
        a partial block when ``lo < sink < lo + B`` (its mean is over that sub-range only),
        skipped (stays FP16) when ``sink >= lo + B``. Does nothing at all when
        ``skip_layer(layer_idx)`` is true.
        """
        if skip_layer is not None and skip_layer(layer_idx):
            return
        S = cache_full.shape[2]
        B = block_size
        target = B * (max(S - window, 0) // B)
        n_done = state.n_quant.get((layer_idx, role), 0)
        if target <= n_done:
            return
        for lo in range(n_done, target, B):
            hi = lo + B
            qlo = max(lo, sink)
            if qlo < hi:
                block = cache_full[:, :, qlo:hi, :]
                cache_full[:, :, qlo:hi, :] = _cptc_block_rotated(quantizer, block, block_mean,
                                                                  mean_fmt=mean_fmt)
                _STATS["blocks_sealed"] += 1
                _STATS["sealed_layers"].add(layer_idx)
        state.n_quant[(layer_idx, role)] = target

    def _cache_len_before(self, layer_idx):
        """Length of this layer's K cache BEFORE the current append (0 if empty/new).
        Supports both the transformers 4.x (``self.key_cache``) and 5.x (``self.layers``)
        cache layouts."""
        layers = getattr(self, "layers", None)
        if isinstance(layers, list):
            if layer_idx < len(layers):
                keys = getattr(layers[layer_idx], "keys", None)
                if keys is not None and hasattr(keys, "dim") and keys.dim() == 4:
                    return keys.shape[2]
                return 0
            return 0  # a lazily-grown layers list: a fresh sequence's first update()
        kc = getattr(self, "key_cache", None)
        if isinstance(kc, list):
            if layer_idx < len(kc):
                t = kc[layer_idx]
                if t is not None and hasattr(t, "dim") and t.dim() == 4:
                    return t.shape[2]
                return 0
            return 0
        return None

    def patched_update(self, key_states, value_states, layer_idx, *args, **kwargs):
        _STATS["cache_updates"] += 1
        # New-sequence reset: a fresh generate() gives a fresh DynamicCache whose positions
        # restart at 0; n_quant is keyed only by (layer_idx, role) and would otherwise carry
        # over the previous sequence's target. Detect restart via a shrunk cache length.
        s_before = _cache_len_before(self, layer_idx)
        for role in ("K", "V"):
            nq = state.n_quant.get((layer_idx, role), 0)
            if nq > 0 and s_before is not None and s_before < nq:
                state.n_quant[(layer_idx, role)] = 0
        k_rot = rotation.apply(key_states.to(torch.float32)).to(key_states.dtype)
        if v_is_real:
            v_rot = rotation.apply(value_states.to(torch.float32)).to(value_states.dtype)
        else:
            v_rot = value_states
        k_full, v_full = original_update(self, k_rot, v_rot, layer_idx, *args, **kwargs)
        _stream_role(k_full, layer_idx, "K", k_quantizer)
        if v_is_real:
            _stream_role(v_full, layer_idx, "V", v_quantizer)
        return k_full, v_full

    hook_handles = []
    if v_is_real:
        layers = None
        for attr in ("model", "transformer", "base_model"):
            m = getattr(model, attr, None)
            if m is not None and hasattr(m, "layers"):
                layers = m.layers
                break
        if layers is None:
            raise RuntimeError("install_block_streaming_quant: cannot find model.layers")

        def make_unrotate_hook(hd):
            def pre_hook(module, inputs):
                if not inputs:
                    return inputs
                x = inputs[0]
                if not isinstance(x, torch.Tensor):
                    return inputs
                B_, S_, Htot = x.shape
                nh = Htot // hd
                xv = x.view(B_, S_, nh, hd)
                xu = rotation.inverse(xv)
                return (xu.reshape(B_, S_, Htot).contiguous(),) + inputs[1:]
            return pre_hook

        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            o_proj = getattr(attn, "o_proj", None)
            if o_proj is None:
                continue
            hook_handles.append(o_proj.register_forward_pre_hook(make_unrotate_hook(head_dim)))
        if not hook_handles:
            raise RuntimeError("install_block_streaming_quant: 0 o_proj hooks registered")

    DynamicCache.update = patched_update
    mod.apply_rotary_pos_emb = patched_rope
    try:
        yield
    finally:
        DynamicCache.update = original_update
        mod.apply_rotary_pos_emb = original_rope
        for h in hook_handles:
            h.remove()
        state.reset()


@contextlib.contextmanager
def install(spec, model, head_dim: int, skip_layer=None) -> Iterator[None]:
    """Convenience wrapper: resolve ``spec`` (a :class:`sealkv_hf.spec.SimSpec` or a spec
    string) into a K/V quantizer pair and install them on ``model``.
    ``skip_layer``: see :func:`install_block_streaming_quant`."""
    from .spec import build_kv_quantizer_pair, parse
    if isinstance(spec, str):
        spec = parse(spec)
    k_q, v_q = build_kv_quantizer_pair(spec, head_dim=head_dim)
    with install_block_streaming_quant(model, k_q, v_q, head_dim=head_dim, block_size=spec.block,
                                       block_mean=True, sink=spec.sink, window=spec.window,
                                       mean_fmt=spec.mean, skip_layer=skip_layer):
        yield
