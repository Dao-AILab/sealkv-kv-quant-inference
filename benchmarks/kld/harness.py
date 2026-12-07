"""KL-divergence harness for WikiText-2, with teacher-forced, chunked-prefill streaming quantization.

Each chunk runs twice through the same 16-token chunked-prefill schedule: once with an untouched
BF16 KV cache (the reference) and once with a quantization arm from ``arms.py`` installed.
``KLDStats`` accumulates the teacher-forced KL(P_ref || P_quant) at every scored position, plus
perplexity and same-top-1 agreement.
"""
from __future__ import annotations

import contextlib
import importlib
import math
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import numpy as np
import torch
import torch.nn.functional as F

WINDOW = 256      # recency window kept in BF16, in tokens
BLOCK = 16        # seal-block size in tokens; one mean per block
PIECE = 16        # chunked-prefill step in tokens (equal to BLOCK, as in paged decode)
SINK = 128        # default attention-sink length, in tokens
N_CTX = 4096
N_CHUNKS = 32


# ============================================================================ KLD statistics
@dataclass
class KLDStats:
    """Accumulates teacher-forced KL(P_ref || P_quant) and companion statistics over every
    scored position of every chunk."""

    kld: list = field(default_factory=list)
    dp: list = field(default_factory=list)
    nll_ref: float = 0.0
    nll_q: float = 0.0
    n_ppl: int = 0
    same_top1: int = 0
    n_top: int = 0

    def update(self, logp_ref: torch.Tensor, logp_q: torch.Tensor, targets: torch.Tensor) -> None:
        """``logp_ref``, ``logp_q``: ``(T, V)`` fp32 log-probabilities; ``targets``: ``(T,)``
        token ids these positions predict."""
        p_ref = logp_ref.exp()
        kld = (p_ref * (logp_ref - logp_q)).sum(dim=-1)
        self.kld.extend(kld.tolist())
        idx = targets.unsqueeze(-1)
        self.nll_ref += float(-logp_ref.gather(-1, idx).sum())
        self.nll_q += float(-logp_q.gather(-1, idx).sum())
        self.n_ppl += targets.numel()
        top_ref = logp_ref.argmax(dim=-1)
        top_q = logp_q.argmax(dim=-1)
        p_ref_top = p_ref.gather(-1, top_ref.unsqueeze(-1)).squeeze(-1)
        p_q_top = logp_q.exp().gather(-1, top_ref.unsqueeze(-1)).squeeze(-1)
        self.dp.extend((p_q_top - p_ref_top).tolist())
        self.same_top1 += int((top_ref == top_q).sum())
        self.n_top += targets.numel()

    def report(self) -> dict:
        kld = np.asarray(self.kld, dtype=np.float64)
        dp = np.asarray(self.dp, dtype=np.float64)
        n = kld.size
        if n == 0:
            return {"error": "no tokens scored"}
        ppl_ref = math.exp(self.nll_ref / self.n_ppl)
        ppl_q = math.exp(self.nll_q / self.n_ppl)
        pct = lambda q: float(np.percentile(kld, q))
        return {
            "tokens_scored": int(n),
            "mean_kld": float(kld.mean()),
            "se_kld": float(kld.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "median_kld": pct(50), "kld_p90": pct(90), "kld_p99": pct(99),
            "kld_p999": pct(99.9), "max_kld": float(kld.max()),
            "ppl_ref": ppl_ref, "ppl_quant": ppl_q,
            "delta_ppl": ppl_q - ppl_ref,
            "ln_ppl_ratio": math.log(ppl_q / ppl_ref) if ppl_q > 0 and ppl_ref > 0 else float("nan"),
            "mean_dp_pct": float(dp.mean() * 100),
            "rms_dp_pct": float(np.sqrt((dp ** 2).mean()) * 100),
            "same_top1_pct": 100.0 * self.same_top1 / self.n_top if self.n_top > 0 else 0.0,
        }


# ============================================================================ data loading
def load_wikitext2_tokens(tokenizer, path: str, n_ctx: int = N_CTX,
                         n_chunks: Optional[int] = N_CHUNKS) -> list[torch.Tensor]:
    """Load the WikiText-2-raw test file at ``path`` and slice it into non-overlapping
    ``n_ctx``-token chunks (BOS prepended when the tokenizer defines one). Keeps the first
    ``n_chunks`` (``None`` = every chunk)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    enc = tokenizer(text, return_tensors="pt").input_ids[0]
    bos = tokenizer.bos_token_id
    body = n_ctx - (1 if bos is not None else 0)
    total = enc.numel() // body
    if n_chunks is not None:
        total = min(total, n_chunks)
    if total == 0:
        raise ValueError(
            f"load_wikitext2_tokens: 0 chunks of {n_ctx} tokens fit {enc.numel()} tokenized "
            f"characters from {path!r}; use a smaller --n-ctx or a longer corpus file")
    chunks = []
    for i in range(total):
        c = enc[i * body:(i + 1) * body]
        if bos is not None:
            c = torch.cat([torch.tensor([bos], dtype=c.dtype), c])
        chunks.append(c)
    return chunks


# ============================================================================ chunked-prefill forward
@torch.no_grad()
def chunk_logprobs_streamed(model, chunk: torch.Tensor, first: int, piece: int = PIECE) -> torch.Tensor:
    """Teacher-forced forward in ``piece``-token increments with a live KV cache, so any
    installed streaming-quant hook seals blocks progressively exactly as it would in real
    decode. Returns fp32 log-probs ``(T, V)`` for positions ``[first, n_ctx - 2]`` (each
    predicts the token that follows it; the caller compares against ``chunk[first+1:]``)."""
    from transformers.cache_utils import DynamicCache
    n_ctx = chunk.numel()
    cache = DynamicCache()
    rows = []
    for start in range(0, n_ctx, piece):
        ids = chunk[start:start + piece].unsqueeze(0).to(model.device)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[0]
        for j in range(logits.shape[0]):
            pos = start + j
            if first <= pos <= n_ctx - 2:
                rows.append(logits[j].float())
    logits_sel = torch.stack(rows, dim=0)
    return F.log_softmax(logits_sel, dim=-1)


# ============================================================================ generic SW-BMS install
QuantBlockFn = Callable[[torch.Tensor, str, int], torch.Tensor]


@contextlib.contextmanager
def install_swbms_streaming(model, head_dim: int, quant_block_fn: QuantBlockFn, rotation,
                            window: int = WINDOW, block_size: int = BLOCK, sink: int = 0,
                            quantize_v: bool = True) -> Iterator[None]:
    """SW-BMS (sliding-window block-mean-subtraction) lifecycle on K (and, when
    ``quantize_v``, V) of a HF ``transformers`` model.

    * K, V rotated losslessly on every write (a no-op when ``rotation`` is the identity);
      Q rotated at attention time so the rotation cancels in QK^T; the attention output is
      un-rotated before ``o_proj`` (undoes V's rotation) when V is quantized.
    * Seal boundary ``target = B * floor(max(S - window, 0) / B)``: only tokens older than
      the ``window``-token recency window are sealed, in ``block_size``-token blocks, each
      exactly once, permanently.
    * ``sink``: positions ``[0, sink)`` are never quantized; a block straddling the sink
      boundary is a partial block (quantizes only its ``[sink, block_end)`` sub-range).
    * ``quant_block_fn(block, role, layer_idx) -> block``: returns the quantized replacement
      for one already-rotated ``(batch, H, block_size, head_dim)`` block; ``role`` is ``"K"``
      or ``"V"``.
    """
    assert window % block_size == 0, f"window ({window}) must be a multiple of block_size ({block_size})"
    assert sink % block_size == 0, f"sink ({sink}) must be a multiple of block_size ({block_size})"
    n_quant: dict = {}
    family = getattr(getattr(model, "config", None), "model_type", None)
    if not family:
        raise RuntimeError("install_swbms_streaming: model.config.model_type is not set")
    mod = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    original_rope = mod.apply_rotary_pos_emb

    def patched_rope(*args, **kwargs):
        q_emb, k_emb = original_rope(*args, **kwargs)
        return rotation.apply(q_emb), k_emb

    from transformers.cache_utils import DynamicCache
    original_update = DynamicCache.update

    def _stream_role(cache_full: torch.Tensor, layer_idx: int, role: str) -> None:
        S = cache_full.shape[2]
        B = block_size
        target = B * (max(S - window, 0) // B)
        n_done = n_quant.get((layer_idx, role), 0)
        if target <= n_done:
            return
        for lo in range(n_done, target, B):
            hi = lo + B
            qlo = max(lo, sink)
            if qlo < hi:
                block = cache_full[:, :, qlo:hi, :]
                cache_full[:, :, qlo:hi, :] = quant_block_fn(block, role, layer_idx)
        n_quant[(layer_idx, role)] = target

    def _cache_len_before(self, layer_idx):
        layers = getattr(self, "layers", None)
        if isinstance(layers, list):
            if layer_idx < len(layers):
                keys = getattr(layers[layer_idx], "keys", None)
                if keys is not None and hasattr(keys, "dim") and keys.dim() == 4:
                    return keys.shape[2]
                return 0
            return 0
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
        s_before = _cache_len_before(self, layer_idx)
        for role in ("K", "V"):
            nq = n_quant.get((layer_idx, role), 0)
            if nq > 0 and s_before is not None and s_before < nq:
                n_quant[(layer_idx, role)] = 0
        k_rot = rotation.apply(key_states.to(torch.float32)).to(key_states.dtype)
        if quantize_v:
            v_rot = rotation.apply(value_states.to(torch.float32)).to(value_states.dtype)
        else:
            v_rot = value_states
        k_full, v_full = original_update(self, k_rot, v_rot, layer_idx, *args, **kwargs)
        _stream_role(k_full, layer_idx, "K")
        if quantize_v:
            _stream_role(v_full, layer_idx, "V")
        return k_full, v_full

    hook_handles = []
    if quantize_v:
        layers = None
        for attr in ("model", "transformer", "base_model"):
            m = getattr(model, attr, None)
            if m is not None and hasattr(m, "layers"):
                layers = m.layers
                break
        if layers is None:
            raise RuntimeError("install_swbms_streaming: cannot find model.layers")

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
            raise RuntimeError("install_swbms_streaming: 0 o_proj hooks registered")

    DynamicCache.update = patched_update
    mod.apply_rotary_pos_emb = patched_rope
    try:
        yield
    finally:
        DynamicCache.update = original_update
        mod.apply_rotary_pos_emb = original_rope
        for h in hook_handles:
            h.remove()
        n_quant.clear()


def piece_schedule(n_ctx: int, piece: int = PIECE) -> list[int]:
    """Piece start offsets that ``chunk_logprobs_streamed`` walks through."""
    return list(range(0, n_ctx, piece))


def scored_positions(n_ctx: int, first: Optional[int] = None) -> tuple[int, int, int]:
    """``(first, last, count)`` for the scoring protocol: the second half of the chunk,
    positions ``[first, n_ctx - 2]`` inclusive (``count = n_ctx - 1 - first``)."""
    if first is None:
        first = n_ctx // 2
    last = n_ctx - 2
    return first, last, last - first + 1
