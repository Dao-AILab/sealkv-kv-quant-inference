# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
#
# The rotation-only forward this module installs on OAIAttention (_make_gptoss_forward,
# below) is adapted from vLLM 0.16.0's vllm/model_executor/models/gpt_oss.py (Apache-2.0):
# the q/k/v projection split and RoPE call are copied from that file's own
# OAIAttention.forward body; the rotation calls around self.attn(...) are this file's own
# addition. See NOTICE and THIRD_PARTY.md.
"""SealKV simulated quantizer for GPT-OSS in vLLM 0.16.

Reuses :mod:`sealkv_hf.vllm_stream` and adds two things GPT-OSS needs: a rotation-only forward
for ``OAIAttention`` (head_dim 64, no q/k norm, attention sinks), and a bypass for the
sliding-window layers. Sliding layers hold at most 128 tokens, so nothing would be sealed there,
and their pages are recycled by vLLM. They run the stock BF16 path.

Usage, in-process, before ``LLM(...)``::

    st = install_sealkv_gptoss(spec_string, sink=128, window=256, max_model_len=65536)
    llm = LLM(model="openai/gpt-oss-20b", enforce_eager=True, block_size=16,
              enable_prefix_caching=False, enable_chunked_prefill=False, max_model_len=65536)
    print(st.summary())
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import vllm_stream as _vs
from .spec import legacy_to_sim_spec


@dataclass
class HookStats:
    rot_fired: int = 0          # OAIAttention forwards on the rotated path (full layers)
    swa_forward: int = 0        # OAIAttention forwards on the stock path (sliding layers)
    full_update: int = 0        # do_kv_cache_update calls routed to the streaming seal loop
    swa_bypass: int = 0         # do_kv_cache_update calls routed to the stock update
    n_full_layers: int = 0
    n_swa_layers: int = 0
    spec: str = ""
    head_dim: int = 0
    extra: dict = field(default_factory=dict)

    def done_keys(self) -> int:
        return len(_vs._DONE)

    def summary(self) -> str:
        return (f"[sealkv_hf.gptoss_hook] spec={self.spec} head_dim={self.head_dim} "
                f"layers full={self.n_full_layers} swa={self.n_swa_layers} | "
                f"rot_fired={self.rot_fired} swa_forward={self.swa_forward} "
                f"full_update={self.full_update} swa_bypass={self.swa_bypass} "
                f"done_keys={self.done_keys()}")


class _RecordingSet(set):
    """A ``set`` whose ``add()`` also appends each new key, in order, to a log list. Used by
    :func:`install_seal_recorder` to record the sequence of seal events. ``discard`` and
    ``clear`` are inherited unchanged, so the log keeps every seal that fired, even after a
    purge."""

    def __init__(self, log: list):
        super().__init__()
        self._log = log

    def add(self, key):
        if key not in self:
            self._log.append(key)
        super().add(key)


def install_seal_recorder(st: HookStats) -> None:
    """Replace ``vllm_stream``'s ``_DONE`` set with a recording one. Each seal event is then
    appended, in order, to ``st.extra["seal_log"]``.

    Call this after :func:`install_sealkv_gptoss` and before the engine runs a request. The
    install call resets ``_DONE``, which would replace the recording set.
    """
    log: list = st.extra.setdefault("seal_log", [])
    rec = _RecordingSet(log)
    rec.update(_vs._DONE)
    _vs._DONE = rec


def _is_swa_attention(attn_module) -> bool:
    """True for a vLLM ``Attention`` whose impl carries a sliding window (``(-1, -1)`` means
    none)."""
    impl = getattr(attn_module, "impl", None)
    sw = getattr(impl, "sliding_window", (-1, -1))
    return tuple(sw) != (-1, -1)


def _rot4(rotation, x, nh: int, d: int, inverse: bool = False):
    n = x.shape[0]
    x4 = x.view(n, nh, d).unsqueeze(0).transpose(1, 2)
    y4 = rotation.inverse(x4) if inverse else rotation.apply(x4)
    return y4.transpose(1, 2).squeeze(0).reshape(n, nh * d).to(x.dtype)


def _make_gptoss_forward(rotation, quant_v: bool, orig_forward, st: HookStats):
    def sealkv_forward(self, hidden_states, positions):
        swa = getattr(self, "_sealkv_swa", None)
        if swa is None:
            swa = _is_swa_attention(self.attn)
            self._sealkv_swa = swa
        if swa:
            st.swa_forward += 1
            return orig_forward(self, hidden_states, positions)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        d = self.head_dim
        nqh = self.q_size // d
        nkh = self.kv_size // d
        q = _rot4(rotation, q, nqh, d)
        k = _rot4(rotation, k, nkh, d)
        v = _rot4(rotation, v, nkh, d) if quant_v else v.contiguous()
        attn_output = self.attn(q, k, v)
        if quant_v:
            attn_output = _rot4(rotation, attn_output, nqh, d, inverse=True)
        output, _ = self.o_proj(attn_output)
        st.rot_fired += 1
        return output
    return sealkv_forward


def install_sealkv_gptoss(kv: str, *, head_dim: int = 64, sink: int = 128, window: int = 256,
                          max_model_len: Optional[int] = None, v_bits: Optional[int] = None,
                          verbose: bool = True) -> HookStats:
    """Install SealKV streaming quantization for GPT-OSS. Returns a ``HookStats`` (live
    counters). ``kv='bf16'`` installs nothing (plain vLLM) and returns zeroed stats, so the
    BF16 arm runs through the identical worker code path."""
    st = HookStats(spec=kv, head_dim=head_dim)
    if kv.strip().lower() in ("bf16", "fp16"):
        if verbose:
            print("[sealkv_hf.gptoss_hook] kv=bf16: no patch installed (plain vLLM)", flush=True)
        return st

    sim_spec = legacy_to_sim_spec(kv, v_bits=v_bits, sink=sink, window=window)

    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from vllm.model_executor.models.gpt_oss import OAIAttention

    from .spec import build_kv_quantizer_pair
    k_q, v_q = build_kv_quantizer_pair(sim_spec, head_dim=head_dim)
    rotation = k_q.rotation

    stock_update = FlashAttentionImpl.do_kv_cache_update
    stock_forward = OAIAttention.forward

    _vs.install(sim_spec, head_dim=head_dim, max_model_len=max_model_len)
    streaming_update = FlashAttentionImpl.do_kv_cache_update
    if streaming_update is stock_update:
        raise RuntimeError("install_sealkv_gptoss: vllm_stream did not patch do_kv_cache_update")

    def gated_update(self, layer, key, value, kv_cache, slot_mapping):
        if tuple(getattr(self, "sliding_window", (-1, -1))) != (-1, -1):
            st.swa_bypass += 1
            return stock_update(self, layer, key, value, kv_cache, slot_mapping)
        st.full_update += 1
        return streaming_update(self, layer, key, value, kv_cache, slot_mapping)
    FlashAttentionImpl.do_kv_cache_update = gated_update

    rotation_is_noop = (max_model_len is not None and sink + sim_spec.block > int(max_model_len))
    if rotation_is_noop:
        print(f"[sealkv_hf.gptoss_hook] sink={sink} >= max_model_len={max_model_len}: nothing "
              f"will be quantized -> rotation forward NOT installed (stock BF16 forward)", flush=True)
    elif not getattr(OAIAttention, "_sealkv_rot_patched", False):
        OAIAttention.forward = _make_gptoss_forward(rotation, True, stock_forward, st)
        OAIAttention._sealkv_rot_patched = True

    st.extra.update(dict(block=sim_spec.block, sink=sink, window=window,
                         K=sim_spec.K, V=sim_spec.V, T=sim_spec.T))
    if verbose:
        print(f"[sealkv_hf.gptoss_hook] installed: {st.extra}", flush=True)
    return st


def count_layers(llm, st: Optional[HookStats] = None):
    """``(n_full, n_swa)`` attention layers of an in-process vLLM ``LLM`` (fills ``st`` if
    given)."""
    from vllm.model_executor.layers.attention.attention import Attention
    model = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model
    attn = [m for m in model.modules() if isinstance(m, Attention)]
    n_swa = sum(1 for a in attn if _is_swa_attention(a))
    n_full = len(attn) - n_swa
    if st is not None:
        st.n_full_layers, st.n_swa_layers = n_full, n_swa
    return n_full, n_swa


def assert_engine_safe(llm, B: int) -> None:
    """Fail loud on engine settings that would silently corrupt the seal loop. Delegates to
    :func:`sealkv_hf.vllm_stream.assert_engine_safe` (identical check; one implementation)."""
    _vs.assert_engine_safe(llm, B)
