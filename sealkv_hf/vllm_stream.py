# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
#
# The rotation-only forward this module installs on Qwen3Attention/Qwen3MoeAttention
# (_make_rot_only_forward, below) is adapted from vLLM 0.16.0's
# vllm/model_executor/models/{qwen3.py,qwen3_moe.py} (Apache-2.0): the q/k projection split,
# per-head RMSNorm and RoPE call are copied from those files' own Attention.forward bodies;
# the rotation calls around self.attn(...) are this file's own addition. See NOTICE and
# THIRD_PARTY.md.
"""Online block-streaming KV quantization for vLLM 0.16 (FlashAttention backend), simulated.

The cache write (``FlashAttentionImpl.do_kv_cache_update``) is patched so that completed pages
are quantized in place right after vLLM's bf16 write. The same step's attention then reads the
quantized values. Requires ``block_size == spec.block``, ``enable_prefix_caching=False`` and
``enforce_eager=True``, because shared pages would be corrupted by in-place quantization.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

from .block_codec import _cptc_block_rotated
from .spec import SimSpec, build_kv_quantizer_pair

# Module-global: batch-row -> request_id, refreshed every forward by the runner patch.
_CUR_REQ_IDS: list = []
# (req_id, layer_name, role, logical_block) already quantized.
_DONE: set = set()
# (req_id, layer_name, role) -> next logical block index not yet visited by the seal loop
# (perf: without this, the loop would re-scan range(n_complete) every decode step).
_NEXT_BLK: dict = {}
# Observability: requests purged on PREEMPTION (recompute), and _DONE keys dropped by that.
_PREEMPT_PURGES = 0
_PREEMPT_KEYS_DROPPED = 0
# Count of model-level rotation-forward executions (proves the MODEL patch, not just the
# backend write patch, actually ran).
_ROT_FIRED = 0


def _purge_request_state(rid) -> int:
    """Drop all block-quant bookkeeping for one request id (finished or preempted)."""
    if not rid:
        return 0
    stale = [k for k in _DONE if k[0] == rid]
    for k in stale:
        _DONE.discard(k)
    for k in [k for k in _NEXT_BLK if k[0] == rid]:
        _NEXT_BLK.pop(k, None)
    return len(stale)


def _install_runner_reqid_patch():
    """Stash the row-ordered request ids into ``_CUR_REQ_IDS`` every forward, and install a
    purge hook so a preempted (recomputed) request's stale ``_DONE`` keys don't mis-skip its
    freshly re-written blocks (which would silently leak them as BF16)."""
    runner_classes = []
    for modpath in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            mod = __import__(modpath, fromlist=["GPUModelRunner"])
            cls = getattr(mod, "GPUModelRunner", None)
            if cls is not None and cls not in runner_classes:
                runner_classes.append(cls)
        except Exception:
            continue
    if not runner_classes:
        raise RuntimeError("_install_runner_reqid_patch: no GPUModelRunner found")

    def _stash_from(obj):
        global _CUR_REQ_IDS
        try:
            _CUR_REQ_IDS = list(obj.req_ids)
        except Exception:
            _CUR_REQ_IDS = []

    def _make_prepare_inputs(orig):
        def patched(self, *a, **kw):
            ib = orig(self, *a, **kw)
            _stash_from(ib)
            return ib
        return patched

    def _make_execute_model(orig):
        def patched(self, *a, **kw):
            global _CUR_REQ_IDS
            try:
                _CUR_REQ_IDS = list(self.input_batch.req_ids)
            except Exception:
                _CUR_REQ_IDS = []
            return orig(self, *a, **kw)
        return patched

    def _make_finish_requests(orig):
        def patched(self, scheduler_output, *a, **kw):
            global _PREEMPT_PURGES, _PREEMPT_KEYS_DROPPED
            try:
                fin = set(getattr(scheduler_output, "finished_req_ids", None) or ())
                pre = set(getattr(scheduler_output, "preempted_req_ids", None) or ())
                for rid in pre:
                    dropped = _purge_request_state(rid)
                    if dropped:
                        _PREEMPT_PURGES += 1
                        _PREEMPT_KEYS_DROPPED += dropped
                for rid in (fin - pre):
                    _purge_request_state(rid)
            except Exception:
                pass
            return orig(self, scheduler_output, *a, **kw)
        return patched

    def _make_remove_request(orig):
        def patched(self, req_id, *a, **kw):
            _purge_request_state(req_id)
            return orig(self, req_id, *a, **kw)
        return patched

    purge_installed = False
    for cls in runner_classes:
        if getattr(cls, "_bstream_patched", False):
            purge_installed = purge_installed or getattr(cls, "_bstream_purge_installed", False)
            continue
        if hasattr(cls, "prepare_inputs"):
            cls.prepare_inputs = _make_prepare_inputs(cls.prepare_inputs)
        elif hasattr(cls, "execute_model"):
            cls.execute_model = _make_execute_model(cls.execute_model)
        hooked = False
        if hasattr(cls, "finish_requests"):
            cls.finish_requests = _make_finish_requests(cls.finish_requests)
            hooked = True
        elif hasattr(cls, "_remove_request"):
            cls._remove_request = _make_remove_request(cls._remove_request)
            hooked = True
        cls._bstream_purge_installed = hooked
        purge_installed = purge_installed or hooked
        cls._bstream_patched = True

    if not purge_installed:
        raise RuntimeError(
            "install: could not install a preemption-purge hook (no finish_requests/"
            "_remove_request on the live GPUModelRunner) -- the recompute BF16 leak would "
            "silently return; refusing to run."
        )


def install(spec, head_dim: int, max_model_len: Optional[int] = None) -> None:
    """Install the simulated streaming quantization on the live vLLM FlashAttention backend.

    ``spec``: a :class:`sealkv_hf.spec.SimSpec`, or a spec string. Call it before the engine
    (``LLM(...)``) is built.
    """
    if isinstance(spec, str):
        from .spec import parse
        spec = parse(spec)
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0":
        raise RuntimeError(
            "sealkv_hf.vllm_stream.install: VLLM_USE_V2_MODEL_RUNNER=0 is already set; this "
            "this simulated quantizer needs the V2 runner's finish_requests purge hook. Unset it before "
            "calling install()."
        )
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")

    k_quantizer, v_quantizer = build_kv_quantizer_pair(spec, head_dim=head_dim)
    _install_vllm_block_streaming(k_quantizer, head_dim=head_dim, block_size=spec.block,
                                  block_mean=True, v_quantizer=v_quantizer,
                                  mean_fmt=spec.mean, sink=spec.sink, window=spec.window,
                                  max_model_len=max_model_len)


def _install_vllm_block_streaming(k_quantizer, head_dim, block_size, block_mean,
                                  v_quantizer=None, mean_fmt: str = "fp32", sink=0,
                                  window=0, max_model_len=None) -> None:
    """Installs the model-level rotation forward and the block-quantizing cache write."""
    rotation = getattr(k_quantizer, "rotation", None)
    if rotation is None:
        raise RuntimeError("install: k_quantizer needs .rotation")
    B = int(block_size)

    window = int(window)
    if window < 0:
        raise ValueError(f"install: window must be >= 0, got {window}")
    if window > 0:
        if window % B != 0:
            raise ValueError(f"window must be a multiple of block_size (W={window}, B={B})")
        if window < B:
            raise ValueError(f"window must be >= block_size (W={window}, B={B})")
        if sink and (sink % B != 0):
            raise ValueError(f"sink+window combo requires sink %% B == 0 (sink={sink}, B={B})")

    quant_v = v_quantizer is not None
    if quant_v:
        v_rot = getattr(v_quantizer, "rotation", None)
        if v_rot is None:
            raise RuntimeError("install: v_quantizer needs .rotation")
        if v_rot is not rotation:
            raise RuntimeError("install: K and V must share the SAME rotation instance")

    sink = int(sink)
    if sink < 0:
        raise ValueError(f"install: sink must be >= 0, got {sink}")

    reset_block_streaming_state()
    _install_runner_reqid_patch()

    # ---- MODEL-LEVEL rotation-only patch: rotate Q and K post-RoPE, NO quant ----
    def _make_rot_only_forward():
        def rot_only_forward(self, positions, hidden_states):
            global _ROT_FIRED
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
            q = self.q_norm(q_by_head).view(q.shape)
            k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
            k = self.k_norm(k_by_head).view(k.shape)
            q, k = self.rotary_emb(positions, q, k)
            nqh = self.q_size // self.head_dim
            nkh = self.kv_size // self.head_dim
            q = rotation.apply(
                q.view(q.shape[0], nqh, self.head_dim).unsqueeze(0).transpose(1, 2)
            ).transpose(1, 2).squeeze(0).reshape(q.shape).to(q.dtype)
            k = rotation.apply(
                k.view(k.shape[0], nkh, self.head_dim).unsqueeze(0).transpose(1, 2)
            ).transpose(1, 2).squeeze(0).reshape(k.shape).to(k.dtype)
            if quant_v:
                v = rotation.apply(
                    v.view(v.shape[0], nkh, self.head_dim).unsqueeze(0).transpose(1, 2)
                ).transpose(1, 2).squeeze(0).reshape(v.shape).to(v.dtype)
            attn_output = self.attn(q, k, v)
            if quant_v:
                nt = attn_output.shape[0]
                a4 = attn_output.view(nt, nqh, self.head_dim).unsqueeze(0).transpose(1, 2)
                a4 = rotation.inverse(a4)
                attn_output = a4.transpose(1, 2).squeeze(0).reshape(
                    nt, nqh * self.head_dim).to(attn_output.dtype)
            output, _ = self.o_proj(attn_output)
            _ROT_FIRED += 1
            return output
        return rot_only_forward

    _rot_classes = []
    for _modpath, _clsname in (("vllm.model_executor.models.qwen3", "Qwen3Attention"),
                               ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeAttention")):
        try:
            _mod = __import__(_modpath, fromlist=[_clsname])
            _cls = getattr(_mod, _clsname, None)
            if _cls is not None:
                _rot_classes.append(_cls)
        except Exception:
            continue
    if not _rot_classes:
        raise RuntimeError("install: no Qwen3Attention / Qwen3MoeAttention class found")

    # If the sink covers the whole context, no block can complete outside it, so nothing is
    # quantized. Then the rotation patch is skipped and the stock forward runs.
    _rotation_is_noop = (max_model_len is not None and sink + B > int(max_model_len))
    if _rotation_is_noop:
        print(f"[sealkv_hf.vllm_stream] sink={sink} >= max_model_len={max_model_len}: "
              f"nothing will be quantized -> skipping the rotation patch (stock BF16 forward).",
              flush=True)
    else:
        for _cls in _rot_classes:
            if getattr(_cls, "_bstream_rot_patched", False):
                continue
            _cls.forward = _make_rot_only_forward()
            _cls._bstream_rot_patched = True

    # ---- BACKEND: do_kv_cache_update = block-quant only (K already rotated) ----
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    if not getattr(FlashAttentionImpl, "_bstream_write_patched", False):
        orig_update = FlashAttentionImpl.do_kv_cache_update

        def _stream_quant_cache(cache, quantizer, role, seq_lens, block_table, n_rows, ln):
            for i in range(n_rows):
                rid = _CUR_REQ_IDS[i]
                n_complete = max(int(seq_lens[i].item()) - window, 0) // B
                ckey = (rid, ln, role)
                blk0 = _NEXT_BLK.get(ckey, 0)
                for blk in range(blk0, n_complete):
                    dkey = (rid, ln, role, blk)
                    if dkey in _DONE:
                        continue
                    s_local = max(0, sink - blk * B)
                    if s_local >= B:
                        _DONE.add(dkey)
                        continue
                    pid = int(block_table[i, blk].item())
                    page = cache[pid]
                    sub = page[s_local:]
                    x_rot = sub.permute(1, 0, 2).unsqueeze(0)
                    qdq = _cptc_block_rotated(quantizer, x_rot, block_mean, mean_fmt=mean_fmt)
                    cache[pid][s_local:].copy_(qdq.squeeze(0).permute(1, 0, 2).to(page.dtype))
                    _DONE.add(dkey)
                if n_complete > blk0:
                    _NEXT_BLK[ckey] = n_complete

        def patched_update(self, layer, key, value, kv_cache, slot_mapping):
            from vllm.model_executor.layers.attention.attention import get_attention_context
            orig_update(self, layer, key, value, kv_cache, slot_mapping)
            ctx = get_attention_context(layer.layer_name)
            md = ctx[0]
            if md is None or not hasattr(md, "seq_lens"):
                return
            seq_lens = md.seq_lens
            block_table = md.block_table
            n_rows = seq_lens.shape[0]
            ln = layer.layer_name
            if len(_CUR_REQ_IDS) != n_rows:
                return
            _stream_quant_cache(kv_cache[0], k_quantizer, "K", seq_lens, block_table, n_rows, ln)
            if quant_v:
                _stream_quant_cache(kv_cache[1], v_quantizer, "V", seq_lens, block_table, n_rows, ln)

        FlashAttentionImpl.do_kv_cache_update = patched_update
        FlashAttentionImpl._bstream_write_patched = True


def reset_block_streaming_state() -> None:
    """Clear quantization bookkeeping (call between independent runs)."""
    _DONE.clear()
    _NEXT_BLK.clear()
    global _CUR_REQ_IDS, _PREEMPT_PURGES, _PREEMPT_KEYS_DROPPED, _ROT_FIRED
    _CUR_REQ_IDS = []
    _PREEMPT_PURGES = 0
    _PREEMPT_KEYS_DROPPED = 0
    _ROT_FIRED = 0


def block_streaming_stats() -> dict:
    """Live bookkeeping stats for observability / fire-and-leak proofs."""
    return {
        "done_keys": len(_DONE),
        "preempt_purges": _PREEMPT_PURGES,
        "preempt_keys_dropped": _PREEMPT_KEYS_DROPPED,
        "rot_fired": _ROT_FIRED,
    }


def assert_engine_safe(llm, block_size: int) -> None:
    """Fail loud on engine settings that would silently corrupt the seal loop: chunked
    prefill or prefix caching sharing pages across requests (in-place quantization would
    corrupt a neighbor's page), a mismatched ``block_size`` (a page would no longer be
    exactly one quantization block), or eager mode disabled (untested with CUDA graphs)."""
    vc = llm.llm_engine.vllm_config
    bad = []
    if getattr(vc.scheduler_config, "chunked_prefill_enabled", False):
        bad.append("chunked prefill ENABLED")
    if getattr(vc.cache_config, "enable_prefix_caching", False):
        bad.append("prefix caching ENABLED")
    if int(getattr(vc.cache_config, "block_size", block_size)) != block_size:
        bad.append(f"block_size != {block_size}")
    if not getattr(vc.model_config, "enforce_eager", False):
        bad.append("enforce_eager is False")
    if bad:
        raise SystemExit("[sealkv_hf.vllm_stream] unsafe engine config: " + "; ".join(bad))
