"""SealKV vLLM 0.16 attention backend: decode over exact bf16 rows plus a quantized middle.

K and V are rotated with a randomized Hadamard transform and stored as bf16 sink and ring
buffers. Older tokens move into 16-token blocks, each stored as an INT4 mean plus a
trellis-coded residual. The fused decode kernel adds the means back while dequantizing, so
K and V are never materialized.

Storage (SealKVPool; all layers in one tensor each). The middle costs SLOT_B bytes per token
and head for K and V together: 141 (K4V4), 109 (K4V2), 77 (K2V2).
    sink_k/v  bf16 [nL, maxN, nkh, 128, D]      rotated
    ring_k/v  bf16 [nL, maxN, nkh, 256, D]      rotated, slot = position % 256
    mid_kc/vc int32[nL, maxN, nkh, SM, KWORD/VWORD]  residual trellis codes
    mid_ks/vs bf16 [nL, maxN, nkh, SM]          residual per-token scale
    mid_mean  int32[nL, maxN, nkh, SM/16, 36]   block-mean records (sealkv.codec)
    L, s, S   int32[maxN]                       context length, sealed rows, kernel
                                                seq_lens (shared by the layers)
"""
from __future__ import annotations
import os

import torch
from sealkv.kernels import native_hip
import torch.nn.functional as F

from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend, TritonAttentionImpl)

import functools

from sealkv import codec, codec2, codec3, rotation
from sealkv.bits import SLOT_B as _SLOT_B_TABLE
from sealkv.kernels import k4v4, k4v2, k2v2
from sealkv_vllm import rot_kernels, seal_kernels, _env


def _log():
    """vLLM's logger, resolved lazily (this module can be imported before every vLLM
    submodule it eventually needs is initialised, so a module-level init_logger would
    risk inverting the import order)."""
    import vllm.logger
    return vllm.logger.init_logger(__name__)


HEAD_TOK, TAIL_TOK, BLOCK = 128, 256, 16
# SEALKV_VBITS: 4 (default) gives the K4V4 codec, with 16 int32 words of V codes per token.
# 2 gives K4V2 (sealkv.kernels.k4v2), with 8 words. SEALKV_KBITS=2 selects the K2V2 kernel
# (sealkv.kernels.k2v2) instead of the 4-bit K side. K2V4 has no kernel, so KBITS=2 requires
# VBITS=2.
VBITS = int(os.environ.get("SEALKV_VBITS", "4"))
KBITS = int(os.environ.get("SEALKV_KBITS", "4"))
assert VBITS in (2, 4), f"SEALKV_VBITS must be 2 or 4, got {VBITS}"
assert KBITS in (2, 4), f"SEALKV_KBITS must be 2 or 4, got {KBITS}"
assert not (KBITS == 2 and VBITS == 4), "K2V4 has no fused kernel; use KBITS=2 VBITS=2"
VWORD = 128 * VBITS // 32                     # int32 V code words per token: 16 or 8
KWORD = 128 * KBITS // 32                     # int32 K code words per token: 16 or 8
SLOT_B = _SLOT_B_TABLE[(KBITS, VBITS)]        # 141 (K4V4) | 109 (K4V2) | 77 (K2V2)
AHEAD = 31            # the seal runs this many tokens ahead of the ring edge, so the middle
                      # of the exact frame is always sealed

# The three kernel modules share the same helpers; only the decode entry point's name differs.
# The extension is built on first use, not at import.
if VBITS == 4:
    _K, _DECODE = k4v4, k4v4.sealkv_decode
elif KBITS == 4:
    _K, _DECODE = k4v2, k4v2.sealkv_k4v2_decode
else:
    _K, _DECODE = k2v2, k2v2.sealkv_k2v2_decode

# Prefill: FA3 prompt attention, and a whole-layer seal that runs on the bit-exact CUDA
# encoders (sealkv.kernels.encoders). The switches exist for A/B timing. The fast seal writes
# the same stores as the chunked seal.
PREFILL_ATTN = os.environ.get("SEALKV_PREFILL_ATTN", "sdpa" if torch.version.hip else "fa3")      # "fa3" | "sdpa" | "fi_trtllm" | "fi_ragged" (B300)
FAST_SEAL = _env.flag("SEALKV_FAST_SEAL", True)
FAST_SEAL2 = _env.flag("SEALKV_FAST_SEAL2", True)     # 2-bit sides via the CUDA 2-bit encoder
DECROW_BATCH = _env.flag("SEALKV_DECROW_BATCH", True)   # prefill-step decode rows: one call per run
MD_HOST_CACHE = _env.flag("SEALKV_MD_HOST_CACHE", True)  # cache the per-step host metadata copy


_ENC = None


def _encoders():
    """sealkv.kernels.encoders (the prefill Viterbi encoders), imported on first use so that
    importing this module does not touch the GPU or build the extensions."""
    global _ENC
    if _ENC is None:
        from sealkv.kernels import encoders
        _ENC = encoders
    return _ENC


_FA_CU = {}
_MD_HOST = {}          # per-step host copies of the prefill metadata (see SealKVImpl._prefill)
_NOSTD_T = {}


def _NOSTD(dev):
    """empty std tensor: tells the one-pass encoder to compute each row's std in the kernel"""
    t = _NOSTD_T.get(dev)
    if t is None:
        t = _NOSTD_T[dev] = torch.empty(0, dtype=torch.float32, device=dev)
    return t


def _fa3_prompt(q, k, v, scale, out=None):
    """Causal prompt attention for ONE sequence with vLLM's FA3 varlen kernel (native GQA, no K/V expansion),
    written into `out` when given (the layer's output rows: no intermediate tensor, no copies)."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    L = q.shape[0]
    key = (q.device, L)
    cu = _FA_CU.get(key)
    if cu is None:
        cu = _FA_CU[key] = torch.tensor([0, L], dtype=torch.int32, device=q.device)
    return flash_attn_varlen_func(q, k, v, max_seqlen_q=L, cu_seqlens_q=cu, max_seqlen_k=L, cu_seqlens_k=cu,
                                  causal=True, softmax_scale=scale, fa_version=3, out=out)


_FI_WS = {}
_FI_PLAN = {}


def _fi_ws(dev):
    w = _FI_WS.get(dev)
    if w is None:
        w = _FI_WS[dev] = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    return w


def _fi_prompt(q, k, v, scale, out=None):
    """Blackwell (B300) prompt attention, ONE causal sequence, native GQA, written into `out`.
    FA3 is Hopper-only. "fi_trtllm" runs FlashInfer's TRT-LLM-gen context kernel -- the kernel
    vLLM's own BF16 FLASHINFER backend runs for prefill on B300 -- over a one-sequence paged
    (HND, page 16) copy of this prompt's K/V; "fi_ragged" runs FlashInfer's ragged prefill
    (backend SEALKV_FI_PREFILL_BACKEND, default cutlass) on the contiguous K/V directly."""
    L = q.shape[0]
    dev = q.device
    if PREFILL_ATTN == "fi_trtllm":
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache
        nkh, D = k.shape[1], k.shape[2]
        npg = (L + 15) // 16
        kv = torch.zeros(npg, 2, nkh, 16, D, dtype=k.dtype, device=dev)
        kv[:, 0].copy_(
            torch.nn.functional.pad(k, (0, 0, 0, 0, 0, npg * 16 - L)).view(npg, 16, nkh, D).permute(0, 2, 1, 3))
        kv[:, 1].copy_(
            torch.nn.functional.pad(v, (0, 0, 0, 0, 0, npg * 16 - L)).view(npg, 16, nkh, D).permute(0, 2, 1, 3))
        key = (dev, L, "trt")
        meta = _FI_PLAN.get(key)
        if meta is None:
            meta = _FI_PLAN[key] = (torch.arange(npg, dtype=torch.int32, device=dev).view(1, npg),
                                    torch.tensor([L], dtype=torch.int32, device=dev),
                                    torch.tensor([0, L], dtype=torch.int32, device=dev))
        bt, sl, cu = meta
        return trtllm_batch_context_with_kv_cache(q, kv, _fi_ws(dev), bt, sl, L, L, scale, 1.0, 1, cu, cu,
                                                  out=out, kv_layout="HND")
    import flashinfer
    key = (dev, L, "ragged")
    w = _FI_PLAN.get(key)
    if w is None:
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _fi_ws(dev), "NHD", backend=os.environ.get("SEALKV_FI_PREFILL_BACKEND", "cutlass"))
        ind = torch.tensor([0, L], dtype=torch.int32, device=dev)
        w.plan(ind, ind, q.shape[1], k.shape[1], q.shape[2], causal=True, sm_scale=scale,
               q_data_type=q.dtype, kv_data_type=k.dtype)
        _FI_PLAN[key] = w
    return w.run(q, k, v, out=out)


_K2V2_GRAPH_NOTICE = [False]   # one-time log.warning for K2V2 pools
_CALLS = [0, 0]      # [decode forward calls, capturing calls] -- replay diagnostic
_CB = {}
_ROT = {}
_POOL = {}            # dev -> SealKVPool (all layers; layer order is counted on the pool)
_TUNED = {}           # (N, SM, nkh, D, Hq) -> cfg; tune once, not per layer
_SCRATCH = {}         # (dev, N, Hq, D, cfg) -> (op, lse, ptab, obuf, qbuf) SHARED BY ALL LAYERS
_TUNE_CFGS = ((32, 2, 12), (32, 2, 11), (32, 3, 8), (32, 2, 8), (16, 3, 12), (16, 2, 12))


def _scratch(dev, N, nkh, Hq, D, cfg):
    """Balanced-mode piece buffers + rotated q / rotated output buffers, shared across
    all 36 layers (layers run sequentially on one stream; the rotation, the kernel and
    its merge consume them within one layer's call)."""
    key = (str(dev), N, nkh, Hq, D, cfg)
    s = _SCRATCH.get(key)
    if s is None:
        op, lse, ptab = _K.alloc_workspace(N, nkh, Hq // nkh, cfg, dev)
        obuf = torch.zeros(N, Hq, D, dtype=torch.bfloat16, device=dev)
        qbuf = torch.zeros(N, Hq, D, dtype=torch.bfloat16, device=dev)
        s = (op, lse, ptab, obuf, qbuf)
        _SCRATCH[key] = s
    return s


def _codebook(dev):
    cb = _CB.get(dev)
    if cb is None:
        from sealkv.codebook import load_codebook
        cb = load_codebook().to(dev).contiguous()
        _CB[dev] = cb
    return cb


def _rot(dev):
    """(H, H_inv) fp32 on `dev`, cached (rotation.matrices allocates per call)."""
    r = _ROT.get(dev)
    if r is None:
        r = rotation.matrices(dev)
        _ROT[dev] = r
    return r


def _fp32_mm(x, M):
    """x @ M in true fp32. TF32 would round the +-1/sqrt(128) entries and the products."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return torch.matmul(x.to(torch.float32), M)
    finally:
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True


def rotate_bf16(x, inverse=False):
    """rotation.rotate (or its inverse) for bf16 x [..., 128] with the plugin's Triton
    tensor-core kernel (rot_kernels: sign(H) bf16 mma, fp32 accumulate, scale). Same
    kernel as the fused decode path, so prefill and decode stores agree bitwise."""
    assert x.dtype == torch.bfloat16 and x.shape[-1] == 128
    x3 = x if (x.dim() == 3 and x.stride(-1) == 1) else \
        x.contiguous().reshape(-1, x.shape[-2] if x.dim() >= 2 else 1, 128)
    y3 = torch.empty(x3.shape, dtype=torch.bfloat16, device=x.device)
    rot_kernels.rot_rows(x3, y3, inverse=inverse)
    return y3.reshape(x.shape)


def unrotate_bf16(x):
    return rotate_bf16(x, inverse=True)


class SealKVAttentionBackend(TritonAttentionBackend):
    forward_includes_kv_cache_update: bool = True
    supported_kv_cache_dtypes = ["auto", "bfloat16", "sealkv"]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype) -> bool:
        return kv_cache_dtype in (None, "auto", "bfloat16", "sealkv")

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes():
        from vllm.v1.attention.backend import MultipleOf
        return [MultipleOf(16)]

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return SealKVImpl

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size,
                           cache_dtype_str="auto"):
        # Must match SealKVFullAttentionSpec.real_page_size_bytes.
        from sealkv_vllm.spec import _DECL
        return (num_blocks, block_size, num_kv_heads, _DECL or SLOT_B)

    @staticmethod
    def get_kv_cache_stride_order(include_num_layers_dimension: bool = False):
        return (1, 0, 2, 3, 4) if include_num_layers_dimension else (0, 1, 2, 3)


# ------------------------------------------------------------------------------- store
PER_LAYER = ("sink_k", "sink_v", "ring_k", "ring_v", "mid_kc", "mid_vc", "mid_ks",
             "mid_vs", "mid_mean", "sh_k", "sh_v")


class SealKVPool:
    """KV stores for all layers, in one set of [nL, maxN, ...] tensors, plus the per-sequence
    counters. Keeping every layer in one tensor lets the per-step seal run as a single launch
    for all layers. The counters are shared because every layer of a sequence has the same L."""

    def __init__(self, nL, N, maxL, nkh, D, Hq, dev, shadow=False):
        assert not torch.cuda.is_current_stream_capturing(), \
            "buffers must exist before graph capture"
        # SMexp rows cover the middle for any L up to maxL. SM adds 32 trash rows (two
        # blocks) for seal writes that run ahead of the exposed rows.
        SMexp = max(32, ((maxL - HEAD_TOK - TAIL_TOK + 31) // 32) * 32)
        SM = SMexp + 32
        self.nL, self.N, self.maxL, self.nkh, self.D, self.Hq = nL, N, maxL, nkh, D, Hq
        self.SM, self.SMexp, self.NBLK = SM, SMexp, SM // BLOCK
        self.dev = dev
        # N batch rows map to N + 1 store slots, through a lookup table keyed by vLLM's
        # block_table[:, 0]. Slot N is a dummy that takes the writes from CUDA-graph padding.
        self.nslot, self.dummy = N + 1, N
        N = N + 1
        z = lambda *s, dt: torch.zeros(*s, dtype=dt, device=dev)
        zl = lambda *s, dt: torch.zeros(nL, *s, dtype=dt, device=dev)
        self.b = dict(
            sink_k=zl(N, nkh, HEAD_TOK, D, dt=torch.bfloat16),
            sink_v=zl(N, nkh, HEAD_TOK, D, dt=torch.bfloat16),
            ring_k=zl(N, nkh, TAIL_TOK, D, dt=torch.bfloat16),   # RING -- never shifted
            ring_v=zl(N, nkh, TAIL_TOK, D, dt=torch.bfloat16),
            mid_kc=zl(N, nkh, SM, KWORD, dt=torch.int32),
            mid_vc=zl(N, nkh, SM, VWORD, dt=torch.int32),
            mid_ks=zl(N, nkh, SM, dt=torch.bfloat16),
            mid_vs=zl(N, nkh, SM, dt=torch.bfloat16),
            mid_mean=zl(N, nkh, SM // BLOCK, codec.REC_U32, dt=torch.int32),
            # ---- ALL per-step state on DEVICE (graph-safe), shared by the layers ----
            L=z(N, dt=torch.int32),          # TRUE context length per SLOT (= kernel seq_lens)
            s=z(N, dt=torch.int32),          # sealed middle rows = max(0, L-353) (diagnostic)
            hidx=torch.arange(nkh, device=dev).view(1, -1),   # [1,nkh]
        )
        if shadow:
            # VALIDATION ONLY: full bf16 KV shadow (UNROTATED, as vLLM hands it over)
            self.b["sh_k"] = zl(N, nkh, maxL, D, dt=torch.bfloat16)
            self.b["sh_v"] = zl(N, nkh, maxL, D, dt=torch.bfloat16)
            self.b["errs"] = [[] for _ in range(nL)]   # per layer (shadow-log cadence)
        # fp32 K/V token residuals of one seal step (seal_kernels.seal_mean -> Viterbi)
        self.b["res"] = torch.empty(2 * nL * N * nkh * D, dtype=torch.float32, device=dev)
        if native_hip.enabled():
            self.b["native_std"] = torch.zeros(2 * nL * N * nkh, dtype=torch.float32, device=dev)
        self.layers = [SealKVStore(self, li) for li in range(nL)]
        self.cfg = None
        # engine identity (see SealKVImpl._ensure). self.N, not the local N, which has been
        # rebound to the SLOT count (batch + dummy) above: every layer of one engine must
        # compute the same signature or layer 1 would rebuild layer 0's pool.
        self.sig = (nL, self.N, maxL, nkh, D, Hq)
        self.n_impls = 0                        # attention layers bound so far == layer index
        # ---- slot lifecycle (host side; the device LUT is what decode steps read) ----
        self.key2slot, self.slot2key = {}, {}
        self.free = list(range(self.N - 1, -1, -1))        # pop() -> slot 0 first
        self.n_freed = self.n_reclaimed = 0                 # lifecycle counters (diagnostics)
        self.slot_lut = None                                # int32 [num_blocks + 1], lazily
        self.ident = torch.arange(self.N, dtype=torch.int32, device=dev)   # tests / tuning

    # ---------------------------------------------------------------- slot lifecycle
    def init_lut(self, num_blocks):
        """slot_lut[block_id + 1] = slot of the request whose first block is block_id
        (entry 0 = vLLM's padding id -1 -> the dummy slot). Called once the engine's
        block count is known (first forward)."""
        if self.slot_lut is None or self.slot_lut.numel() < num_blocks + 1:
            self.slot_lut = torch.full((num_blocks + 1,), self.dummy, dtype=torch.int32,
                                       device=self.dev)

    def slot_for_key(self, key, live_keys=()):
        """Slot of the request keyed by its first block id; assigns a free slot to a new
        key (reclaiming slots whose key is no longer live if the free list is empty)."""
        j = self.key2slot.get(key)
        if j is not None:
            return j
        if not self.free:
            for k in [k for k in self.key2slot if k not in live_keys]:
                self.free_key(k)
                self.n_reclaimed += 1
        if not self.free:
            raise RuntimeError(f"sealkv: no free store slot for block key {key} "
                               f"({len(self.key2slot)} live keys, {self.N} slots)")
        j = self.free.pop()
        self.key2slot[key] = j; self.slot2key[j] = key
        assert key + 1 < self.slot_lut.numel(), f"sealkv: block id {key} beyond the LUT"
        self.slot_lut[key + 1] = j
        return j

    def free_key(self, key):
        j = self.key2slot.pop(key, None)
        if j is not None:
            self.slot2key.pop(j, None)
            self.free.append(j)
            self.slot_lut[key + 1] = self.dummy
            self.n_freed += 1
        return j

    def slots_of(self, bt0):
        """Device gather: vLLM block_table[:, 0] (int32 [N], -1 for padding) -> slots."""
        return torch.index_select(self.slot_lut, 0, bt0 + 1)

    # -------------------------------------------------------------- device indices
    def _rows(self, slots, per, idx):
        """flat rows of a [nslot, nkh, per, ...] store for (slot slots[n], all heads) at
        device index idx [N] or [N, k]."""
        seq = slots.long().view(-1, 1)
        head = (seq * self.nkh + self.b["hidx"]) * per                 # [N, nkh]
        if idx.dim() == 1:
            return (head + idx.view(-1, 1)).reshape(-1)
        return (head.unsqueeze(-1) + idx.view(seq.shape[0], 1, -1)).reshape(-1)

    # ---------------------------------------------------------------------- prefill
    @torch.no_grad()
    def prefill_store(self, li, j, kr, vr, cb):
        """Store one prompt's ROTATED K/V `kr, vr [nkh, L, D]` bf16 for layer li into
        slot j: sink = tokens [0, min(L,128)), ring = tokens [max(128, L-256), L) at rows
        (pos-128) % 256, sealed middle up to the block containing s_target = max(0,
        L-353). Any L >= 1 (short prompts have no middle; the kernel's frame is exact).
        The shared counters are (re)written by every layer with identical values."""
        nkh, D, b = self.nkh, self.D, self.b
        L = kr.shape[1]
        # A prompt longer than the pool can hold would be only partly sealed, so fail here.
        # vLLM caps L at max_model_len, so this only happens with a misconfigured pool.
        if L > self.maxL:
            raise RuntimeError(f"sealkv: prompt of {L} tokens exceeds the pool's maximum "
                               f"context {self.maxL} (max_model_len); rebuild the pool")
        ns = min(L, HEAD_TOK)
        b["sink_k"][li, j, :, :ns].copy_(kr[:, :ns])
        b["sink_v"][li, j, :, :ns].copy_(vr[:, :ns])
        w0 = max(L - TAIL_TOK, HEAD_TOK)
        if L > w0:
            idx = (torch.arange(w0, L, device=self.dev) - HEAD_TOK) % TAIL_TOK
            b["ring_k"][li, j, :, idx] = kr[:, w0:L]
            b["ring_v"][li, j, :, idx] = vr[:, w0:L]
        # Seal whole blocks up to the one containing s_target. The decode sealer later
        # re-seals rows [s_target, s_full) with the same values.
        s_target = max(0, L - (HEAD_TOK + TAIL_TOK - AHEAD))            # = max(0, L - 353)
        s_full = min(((s_target + BLOCK - 1) // BLOCK) * BLOCK, self.SM)
        if FAST_SEAL and s_full > 0:
            # Whole layer at once. The chunked loop below gives the same stores.
            enc = _encoders()
            nb = s_full // BLOCK
            xk_rows = kr[:, HEAD_TOK:HEAD_TOK + s_full]              # [nkh, s_full, D] views (row stride D)
            xv_rows = vr[:, HEAD_TOK:HEAD_TOK + s_full]
            if native_hip.enabled() and enc.CTX == enc.CTX2 == 64 and FAST_SEAL2:
                native_hip.prefill(xk_rows, xv_rows, cb, b["mid_kc"][li,j], b["mid_ks"][li,j],
                                   b["mid_vc"][li,j], b["mid_vs"][li,j], b["mid_mean"][li,j])
                b["L"][j] = L
                b["s"][j] = s_target
                return
            if KBITS == 4 and VBITS == 4:
                (uk, kmus), (uv, vmus) = self._seal44(enc, li, j, xk_rows, xv_rows, cb, s_full)
            else:
                xk = xk_rows.reshape(nkh, nb, BLOCK, D)
                xv = xv_rows.reshape(nkh, nb, BLOCK, D)
                uk, kmus = (self._seal4(enc, li, j, xk_rows, cb, "k", s_full) if KBITS == 4 else
                            self._seal2(enc, li, j, xk_rows, cb, "k", s_full) if FAST_SEAL2 else
                            self._seal_torch(li, j, codec3.seal_blocks_k2(xk, cb), "k", s_full))
                uv, vmus = (self._seal4(enc, li, j, xv_rows, cb, "v", s_full) if VBITS == 4 else
                            self._seal2(enc, li, j, xv_rows, cb, "v", s_full) if FAST_SEAL2 else
                            self._seal_torch(li, j, codec2.seal_blocks_v2(xv, cb), "v", s_full))
            b["mid_mean"][li, j, :, :nb] = codec.pack_mean_records(uk, uv, kmus, vmus)
            b["L"][j] = L
            b["s"][j] = s_target
            return
        CH = 2048
        for r0 in range(0, s_full, CH):
            r1 = min(r0 + CH, s_full)
            nb = (r1 - r0) // BLOCK
            xk = kr[:, HEAD_TOK + r0:HEAD_TOK + r1].reshape(nkh, nb, BLOCK, D)
            xv = vr[:, HEAD_TOK + r0:HEAD_TOK + r1].reshape(nkh, nb, BLOCK, D)
            sk = (codec.seal_blocks(xk, cb) if KBITS == 4
                  else codec3.seal_blocks_k2(xk, cb))
            sv = (codec.seal_blocks(xv, cb) if VBITS == 4
                  else codec2.seal_blocks_v2(xv, cb))
            b["mid_kc"][li, j, :, r0:r1] = sk["codes"].reshape(nkh, r1 - r0, KWORD)
            b["mid_vc"][li, j, :, r0:r1] = sv["codes"].reshape(nkh, r1 - r0, VWORD)
            b["mid_ks"][li, j, :, r0:r1] = sk["scale"].to(torch.bfloat16).reshape(nkh, r1 - r0)
            b["mid_vs"][li, j, :, r0:r1] = sv["scale"].to(torch.bfloat16).reshape(nkh, r1 - r0)
            b["mid_mean"][li, j, :, r0 // BLOCK:r1 // BLOCK] = codec.pack_mean_records(
                sk["u"], sv["u"], sk["mus"], sv["mus"])
        b["L"][j] = L
        b["s"][j] = s_target

    def _prologue(self, enc, x_rows, nb):
        """exact int4_block_mean + residual (one CUDA pass) -> (base fp32 [nkh*16nb,128], u, mus)"""
        G, D = x_rows.shape[0], x_rows.shape[-1]
        base = torch.empty(G, nb * BLOCK, D, dtype=torch.float32, device=x_rows.device)
        u = torch.empty(G, nb, D, dtype=torch.uint8, device=x_rows.device)
        mus = torch.empty(G, nb, dtype=torch.bfloat16, device=x_rows.device)
        enc.block_mean_residual(x_rows, nb, base, u, mus)
        return base, u, mus

    def _seal4(self, enc, li, j, x, cb, side, s_full):
        """4-bit side of the fast seal: block-mean prologue, torch std, then one CUDA launch
        that normalises, encodes and writes the codes and scales into the store."""
        base, u, mus = self._prologue(enc, x, s_full // BLOCK)
        base = base.view(-1, x.shape[-1])
        std = _NOSTD(x.device) if enc.CTX < 0 else base.std(dim=-1, unbiased=False).clamp_min(1e-12)
        kc, ks = ("mid_kc", "mid_ks") if side == "k" else ("mid_vc", "mid_vs")
        enc.seal_encode_into(base, std, cb, self.b[kc][li, j], self.b[ks][li, j], s_full, self.SM)
        return u, mus

    def _seal44(self, enc, li, j, xk, xv, cb, s_full):
        """K4V4: both sides through the prologue, one std over [K; V], ONE encoder launch for the layer."""
        nb = s_full // BLOCK
        G, D = xk.shape[0], xk.shape[-1]
        base = torch.empty(2, G, nb * BLOCK, D, dtype=torch.float32, device=xk.device)
        u = torch.empty(2, G, nb, D, dtype=torch.uint8, device=xk.device)
        mus = torch.empty(2, G, nb, dtype=torch.bfloat16, device=xk.device)
        enc.block_mean_residual(xk, nb, base[0], u[0], mus[0])
        enc.block_mean_residual(xv, nb, base[1], u[1], mus[1])
        flat = base.view(-1, D)
        # the one-pass encoder (SEALKV_ENC_CTX < 0) computes each row's std itself; the exact path uses torch's
        std = _NOSTD(xk.device) if enc.CTX < 0 else flat.std(dim=-1, unbiased=False).clamp_min(1e-12)
        b = self.b
        enc.seal_encode_kv(flat, std, cb, b["mid_kc"][li, j], b["mid_ks"][li, j], b["mid_vc"][li, j],
                          b["mid_vs"][li, j], s_full, self.SM)
        return (u[0], mus[0]), (u[1], mus[1])

    def _seal2(self, enc, li, j, x, cb, side, s_full):
        """2-bit side of the fast seal: block-mean prologue, torch std, then one CUDA launch
        that encodes 2-bit codes into the store. Matches codec2 and codec3 bit for bit."""
        base, u, mus = self._prologue(enc, x, s_full // BLOCK)
        base = base.view(-1, x.shape[-1])
        std = base.std(dim=-1, unbiased=False).clamp_min(1e-12)
        kc, ks, layout = ("mid_kc", "mid_ks", 0) if side == "k" else ("mid_vc", "mid_vs", 1)
        enc.seal2_encode_into(base, std, cb, self.b[kc][li, j], self.b[ks][li, j], s_full, self.SM, layout)
        return u, mus

    def _seal_torch(self, li, j, sealed, side, s_full):
        """2-bit side of the fast seal, from the torch codec output, for the whole layer."""
        kc, ks, W = ("mid_kc", "mid_ks", KWORD) if side == "k" else ("mid_vc", "mid_vs", VWORD)
        self.b[kc][li, j, :, :s_full] = sealed["codes"].reshape(self.nkh, s_full, W)
        self.b[ks][li, j, :, :s_full] = sealed["scale"].to(torch.bfloat16).reshape(self.nkh, s_full)
        return sealed["u"], sealed["mus"]

    # ----------------------------------------------------------------------- decode
    @torch.no_grad()
    def rot_write(self, li, slots, N, q, k, v, qr):
        """ONE launch: rotate q [N, Hq, D] -> qr (contiguous [N, Hq, D]) and rotate +
        scatter the new token k/v [N, nkh, D] (model basis) into layer li's store slot
        slots[n]: ring row (L-1-128) % 256 and, while L-1 < 128, sink row L-1. Layer 0
        bumps the shared L first (dummy slot pinned at 0)."""
        b = self.b
        if li == 0:
            rot_kernels.bump_L(b["L"], slots, N, self.dummy)
        rot_kernels.rot_qkv(q, k, v, qr, b["ring_k"][li], b["ring_v"][li],
                            b["sink_k"][li], b["sink_v"][li], b["L"], slots)
        return qr

    @torch.no_grad()
    def ring_write(self, li, slots, N, k, v):
        """Tests: the k/v part of rot_write alone (no q)."""
        self.rot_write(li, slots, N, k[:, :0], k, v, k.new_empty(N, 0, self.D))

    @torch.no_grad()
    def seal_all(self, slots, N, cb):
        """Seals one token per batch row, for all layers. The row comes from each slot's
        length on the device, so the call has a fixed shape and can be captured in a graph."""
        nL, nkh, D, b = self.nL, self.nkh, self.D, self.b
        res = b["res"][: 2 * nL * N * nkh * D].view(2, nL, N, nkh, D)
        if native_hip.enabled():
            native_hip.seal_step(b, res, slots, N, cb)
            return
        # One Triton launch: block means and records for K and V, plus the residuals.
        seal_kernels.seal_mean(b["ring_k"], b["ring_v"], b["L"], b["mid_mean"], res, slots, N)
        mrows = self._rows(slots, self.SM, seal_kernels.seal_rows(b["L"], slots, N, self.SM))
        self._encode_scatter(res, mrows, cb)
        # diagnostic counter (never read by the kernel)
        b["s"][slots.long()] = torch.clamp(b["L"][slots.long()] - (HEAD_TOK + TAIL_TOK - AHEAD), min=0)

    @torch.no_grad()
    def _encode_scatter(self, res, mrows, cb):
        """Viterbi-encode the K/V residuals res [2, nL, R, nkh, D] and scatter codes + scales
        into the middle rows mrows [R * nkh] of every layer (seal_all's second half)."""
        nL, b = self.nL, self.b
        # K and V residuals share one encoder launch, except at VBITS=2, where the two roles
        # use different trellis widths and need one launch each.
        if VBITS == 4:
            codes, scl = codec._encode_residual(res, cb)   # [2,nL,N,nkh,16], [2,nL,N,nkh]
            kco, vco, scl = codes[0], codes[1], scl.to(torch.bfloat16)
            kscl, vscl = scl[0], scl[1]
        elif KBITS == 2:
            # K2V2: both roles are 2-bit, so one encoder launch covers both.
            sym, scl = codec3.encode_symbols_2bit(res, cb)
            kco, vco = codec3.pack_k2(sym[0]), codec2.pack_v2(sym[1])
            scl = scl.to(torch.bfloat16)
            kscl, vscl = scl[0], scl[1]
        else:
            kco, kscl = codec._encode_residual(res[0], cb)
            vco, vscl = codec2.encode_residual_v2(res[1], cb)
            kscl, vscl = kscl.to(torch.bfloat16), vscl.to(torch.bfloat16)
        b["mid_kc"].view(nL, -1, KWORD)[:, mrows] = kco.reshape(nL, -1, KWORD)
        b["mid_vc"].view(nL, -1, VWORD)[:, mrows] = vco.reshape(nL, -1, VWORD)
        b["mid_ks"].view(nL, -1)[:, mrows] = kscl.reshape(nL, -1)
        b["mid_vs"].view(nL, -1)[:, mrows] = vscl.reshape(nL, -1)

    @torch.no_grad()
    def attend(self, li, qr, slots, N, cb, sm_scale, cfg, op, lse, ptab, out):
        """Fused decode over the exact frame [sink | sealed middle | circular ring] of
        layer li for ROTATED q [N, Hq, D] whose rows live in store slots slots[:N];
        returns the ROTATED output (view of `out[:N]`)."""
        b = self.b
        return _DECODE(
            qr, b["sink_k"][li], b["sink_v"][li],
            b["mid_kc"][li], b["mid_ks"][li], b["mid_vc"][li], b["mid_vs"][li],
            b["ring_k"][li], b["ring_v"][li], b["mid_mean"][li], cb,
            sm_scale=float(sm_scale), balanced=True, out=out, cfg=cfg,
            seqlen=self.SM + HEAD_TOK + TAIL_TOK, seq_lens=b["L"],
            op=op, lse=lse, ptab=ptab, slot_map=slots)

class SealKVStore:
    """One layer's VIEW of the pool: `b` holds that layer's [maxN, ...] store views and
    the shared counters; the methods forward to the pool with the layer index."""

    def __init__(self, pool, li):
        self.pool, self.li = pool, li
        self.b = {k: (v[li] if k in PER_LAYER or k == "errs" else v) for k, v in pool.b.items()}
        for a in ("N", "nslot", "dummy", "maxL", "nkh", "D", "Hq", "SM", "SMexp", "NBLK", "dev"):
            setattr(self, a, getattr(pool, a))

    def prefill_store(self, j, kr, vr, cb):
        return self.pool.prefill_store(self.li, j, kr, vr, cb)

    def rot_write(self, slots, N, q, k, v, qr):
        return self.pool.rot_write(self.li, slots, N, q, k, v, qr)

    def ring_write(self, slots, N, k, v):
        return self.pool.ring_write(self.li, slots, N, k, v)

    def seal_all(self, slots, N, cb):
        return self.pool.seal_all(slots, N, cb)

    def attend(self, qr, slots, N, cb, sm_scale, cfg, op, lse, ptab, out):
        return self.pool.attend(self.li, qr, slots, N, cb, sm_scale, cfg, op, lse, ptab, out)

# --------------------------------------------------------------------------------- impl
_STEP = {"prefill": False}    # set per step by the _update_states hook: any prompt scheduled?


def _engine_config_error(c):
    """Engine settings this backend cannot serve CORRECTLY (not merely slower). Returns a
    message, or None. Checked once per layer at construction so a misconfigured engine
    fails at startup instead of silently corrupting a request's KV."""
    sc = getattr(c, "scheduler_config", None)
    cc = getattr(c, "cache_config", None)
    if cc is not None and getattr(cc, "enable_prefix_caching", False):
        return ("prefix caching is ENABLED: two requests can then share their first block, "
                "and this backend keys its per-request KV store on block_table[:, 0] -- they "
                "would share one store slot and corrupt each other. Start the engine with "
                "enable_prefix_caching=False")
    if sc is not None and getattr(sc, "enable_chunked_prefill",
                                  getattr(sc, "chunked_prefill_enabled", False)):
        return ("chunked prefill is ENABLED: a prompt would arrive in pieces, but the store "
                "seals whole blocks from one contiguous prompt. Start the engine with "
                "enable_chunked_prefill=False")
    if getattr(c, "speculative_config", None) is not None:
        return "speculative decoding is not supported by this backend"
    pc = getattr(c, "parallel_config", None)
    if pc is not None and int(getattr(pc, "pipeline_parallel_size", 1)) > 1:
        return "pipeline parallelism is not supported by this backend (layer indices are per rank)"
    return None


class SealKVImpl(TritonAttentionImpl):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._st = None
        err = None
        try:
            from vllm.config import get_current_vllm_config
            c = get_current_vllm_config()
            self._maxN = int(c.scheduler_config.max_num_seqs)
            self._maxL = int(c.model_config.max_model_len)
            self._nL = int(c.model_config.get_num_layers(c.parallel_config))
            err = _engine_config_error(c)
        except Exception as e:
            # Do not guess the shape: a wrong guess mis-sizes the store and skips the
            # engine-config checks. SEALKV_ASSUME_ENGINE=maxN,maxL,nL is an explicit override.
            fb = os.environ.get("SEALKV_ASSUME_ENGINE")
            if not fb:
                raise RuntimeError(
                    "sealkv: could not read the vLLM engine config "
                    f"({type(e).__name__}: {e}); refusing to guess max_num_seqs / "
                    "max_model_len / num_layers, because a wrong guess silently "
                    "mis-sizes the KV store and skips the prefix-caching and "
                    "chunked-prefill safety checks. Set SEALKV_ASSUME_ENGINE="
                    "<max_num_seqs>,<max_model_len>,<num_layers> to override.") from e
            self._maxN, self._maxL, self._nL = (int(x) for x in fb.split(","))
            _log().warning("sealkv: engine config unreadable (%s); using "
                           "SEALKV_ASSUME_ENGINE=%s and SKIPPING the engine-config "
                           "safety checks", e, fb)
        if err and not _env.flag("SEALKV_UNSAFE_ALLOW_ANY_ENGINE", False):
            raise RuntimeError("sealkv: " + err)
        if os.environ.get("SEALKV_NLAYERS"):
            self._nL = int(os.environ["SEALKV_NLAYERS"])

    # ------------------------------------------------------------------ buffers
    def _ensure(self, nkh, D, Hq, dev):
        """First call (layer 0) builds the all-layer pool and tunes the kernel; every
        layer's impl gets its layer view in forward-call order."""
        if self._st is not None:
            return self._st
        sig = (self._nL, self._maxN, self._maxL, nkh, D, Hq)
        pool = _POOL.get(str(dev))
        if pool is not None and pool.sig != sig:
            # a SECOND engine in this process (benchmark loops do this). Its stores must not
            # be the previous engine's: drop them, unless the old engine still has live
            # requests, which would mean two engines are serving from one GPU at once.
            if pool.key2slot:
                raise RuntimeError(
                    f"sealkv: a second engine (config {sig}) is starting on {dev} while the "
                    f"previous one (config {pool.sig}) still has {len(pool.key2slot)} live "
                    "requests; one GPU cannot serve two SealKV engines at once")
            for d in (_SCRATCH, _TUNED):
                for k in [k for k in d if str(dev) in str(k)]:
                    d.pop(k, None)
            _POOL.pop(str(dev), None)
            pool = None
            torch.cuda.empty_cache()
        if pool is None:
            if torch.version.hip:
                arch = torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0]
                if arch != "gfx1201":
                    raise RuntimeError(f"SealKV Radeon serving requires gfx1201, found {arch}")
            pool = SealKVPool(self._nL, self._maxN, self._maxL, nkh, D, Hq, dev,
                              shadow=bool(os.environ.get("SEALKV_SHADOW")))
            _POOL[str(dev)] = pool
            cb0 = _codebook(dev)
            rot_kernels.sign_matrices(dev)
            # Warm the encoders' codebook caches in eager mode. If the first call happened
            # inside a CUDA-graph capture, the cached table would belong to that capture's
            # memory pool and break later graph replays.
            _enc0 = _encoders()
            if native_hip.enabled():
                with torch.cuda.device(dev):
                    native_hip.module()
            if not native_hip.enabled() or _enc0.CTX != 64 or _enc0.CTX2 != 64:
                if KBITS == 4 or not torch.version.hip:
                    _enc0.codebook(cb0)
                if VBITS == 2 or not torch.version.hip:
                    _enc0.codebook2(cb0)
            # slot LUT sized by the engine's block count (known after profiling); the
            # finish hook returns slots when vLLM retires a request
            nblk = None
            try:
                from vllm.config import get_current_vllm_config
                nblk = get_current_vllm_config().cache_config.num_gpu_blocks
            except Exception:
                pass
            pool.init_lut(int(nblk or os.environ.get("SEALKV_LUT_BLOCKS", 1 << 18)))
            _install_finish_hook()
            cfg = os.environ.get("SEALKV_CFG")
            pool.cfg = tuple(int(x) for x in cfg.split(",")) if cfg else \
                self._tune_kernel(pool.layers[0], dev)
            # Allocate the workspace for every CUDA-graph capture size now, in eager mode,
            # for the same reason as the codebook warm-up above.
            try:
                from vllm.config import get_current_vllm_config
                cc = get_current_vllm_config().compilation_config
                sizes = list(getattr(cc, "cudagraph_capture_sizes", None) or [])
            except Exception:
                # The config can be unavailable during graph capture. Then only pool.N is
                # pre-warmed, which the union below always includes.
                sizes = []
            for n in {int(n) for n in sizes if 0 < int(n) <= pool.N} | {pool.N}:
                _scratch(dev, n, nkh, Hq, D, pool.cfg)
            # K2V2 notice: vLLM's compiled graph forward is not bitwise identical to its eager
            # forward. K2V2 has less quantization margin, so it can flip tokens more often.
            # Logged once per process.
            if KBITS == 2 and VBITS == 2 and not _K2V2_GRAPH_NOTICE[0]:
                _K2V2_GRAPH_NOTICE[0] = True
                _log().warning(
                    "sealkv: K2V2 (SEALKV_KBITS=2 SEALKV_VBITS=2) is in use. Under CUDA graphs "
                    "(enforce_eager=False), eager and graph decode may sample different tokens, "
                    "because vLLM's compiled forward is not bitwise identical to eager. For exact "
                    "eager output, pass enforce_eager=True or compilation_config={'mode': 'NONE'}.")
        li = pool.n_impls
        assert li < pool.nL, f"sealkv: more attention layers ({li + 1}) than pool " \
            f"layers ({pool.nL}); set SEALKV_NLAYERS"
        st = pool.layers[li]
        st.cfg = pool.cfg
        st.op, st.lse, st.ptab, st.obuf, st.qbuf = _scratch(dev, st.N, nkh, Hq, D, st.cfg)
        self._st = st
        pool.n_impls += 1
        return st

    # -------------------------------------------------------------- cfg autotune
    def _tune_kernel(self, st, dev):
        """Pick (BLOCK_N, NSTAGE, NWARP) for THIS shape by measuring once at startup on
        the real (zero) buffers, full-length seq_lens (~30 ms, before graph capture).
        The balanced schedule spreads every shape over all SMs, so the config only
        sets warps/SM and stage depth; (32,2,12) is expected to win nearly everywhere."""
        if torch.version.hip:
            return _K.DEFAULT_CFG  # Radeon selects its decode implementation and split count in radeon.decode.
        key = (st.N, st.SMexp, st.nkh, st.D, st.Hq)
        if key in _TUNED:
            return _TUNED[key]      # all 36 layers share one shape
        cb = _codebook(dev)
        q = torch.zeros(st.N, st.Hq, st.D, dtype=torch.bfloat16, device=dev)
        st.b["L"][:st.N] = HEAD_TOK + TAIL_TOK + st.SMexp      # full contexts, slots 0..N-1
        slots = st.pool.ident[:st.N]
        best, best_ms = _K.DEFAULT_CFG, float("inf")
        for cfg in _TUNE_CFGS:
            try:
                op, lse, ptab, obuf, _ = _scratch(dev, st.N, st.nkh, st.Hq, st.D, cfg)
                call = lambda: st.attend(q, slots, st.N, cb, self.scale, cfg, op, lse, ptab,
                                         obuf)
                call(); torch.cuda.synchronize()
                ts = []
                for _ in range(3):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); call(); e1.record(); torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1))
                ms = sorted(ts)[1]
                if ms < best_ms:
                    best, best_ms = cfg, ms
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                continue
        st.b["L"].zero_()
        if os.environ.get("SEALKV_TUNELOG"):
            with open(os.environ["SEALKV_TUNELOG"], "a") as f:
                f.write(f"N={st.N} SM={st.SMexp} cfg={best} {best_ms*1000:.1f}us\n")
        _TUNED[key] = best
        return best

    # ------------------------------------------------------------------ prefill
    @torch.no_grad()
    def _prefill(self, q, k, v, md, st, cb, nkh, D, Hq, out=None):
        # Host copies of the step's metadata. All layers of a step share one metadata object,
        # so the copy is done once per step (cached on `md`). SEALKV_MD_HOST_CACHE=0 copies
        # it in every layer instead.
        if MD_HOST_CACHE:
            if _MD_HOST.get("md") is not md:
                qsl = md.query_start_loc.tolist()
                sls = md.seq_lens.tolist()
                bt0 = md.block_table[:len(qsl) - 1, 0].tolist()
                _MD_HOST.update(md=md, qsl=qsl, sls=sls, bt0=bt0)     # holding md keeps its identity unique
            qsl, sls, bt0 = _MD_HOST["qsl"], _MD_HOST["sls"], _MD_HOST["bt0"]
        else:
            qsl = md.query_start_loc.tolist()
            sls = md.seq_lens.tolist()
            bt0 = md.block_table[:len(qsl) - 1, 0].tolist()
        nreq = len(qsl) - 1
        live = set(bt0)
        pool = st.pool
        if out is None:
            out = torch.empty_like(q)
        G = Hq // nkh
        dec_rows = []
        b = st.b
        for i in range(nreq):
            key = bt0[i]
            # slot keyed by the request's first block id (stable for its life; freed by
            # the finish hook, reclaimed if absent from the batch). A recycled slot needs
            # no clearing: the prefill rewrites the sink, the ring rows it owns and the
            # sealed rows the kernel can expose (< ceil32(L)-384).
            j = pool.slot_for_key(key, live) if (i == 0 or st.li == 0 or key not in pool.key2slot) \
                else pool.key2slot[key]
            s0, s1 = qsl[i], qsl[i + 1]
            L = s1 - s0
            if i < len(sls) and sls[i] != L:
                if L == 1:
                    dec_rows.append((i, s0))
                    continue
                raise RuntimeError("chunked prefill split a sequence; use "
                                   "enable_chunked_prefill=False")
            ki = k[s0:s1].permute(1, 0, 2).unsqueeze(0)
            vi = v[s0:s1].permute(1, 0, 2).unsqueeze(0)
            # prompt attention on the UNROTATED tensors (basis-invariant)
            if PREFILL_ATTN == "fa3":
                # vLLM's FA3 varlen kernel, native GQA: the same prompt attention the BF16 engine computes
                _fa3_prompt(q[s0:s1], k[s0:s1], v[s0:s1], float(self.scale), out=out[s0:s1])
            elif PREFILL_ATTN in ("fi_trtllm", "fi_ragged"):
                # B300: FlashInfer (see _fi_prompt), native GQA, written in place like the FA3 path
                _fi_prompt(q[s0:s1], k[s0:s1], v[s0:s1], float(self.scale), out=out[s0:s1])
            else:
                qi = q[s0:s1].permute(1, 0, 2).unsqueeze(0)
                if torch.version.hip:
                    o = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True,
                                                       scale=float(self.scale), enable_gqa=G > 1)
                else:
                    with torch.nn.attention.sdpa_kernel(
                        [torch.nn.attention.SDPBackend.FLASH_ATTENTION,
                         torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                        o = F.scaled_dot_product_attention(
                            qi, ki.repeat_interleave(G, 1), vi.repeat_interleave(G, 1),
                            is_causal=True, scale=float(self.scale))
                out[s0:s1] = o[0].permute(1, 0, 2).to(out.dtype)
            # the stores hold the ROTATED K/V
            kr = rotate_bf16(ki[0])                           # [nkh, L, D] (strided view)
            vr = rotate_bf16(vi[0])
            st.prefill_store(j, kr, vr, cb)
            if "sh_k" in b:
                b["sh_k"][j, :, :L].copy_(ki[0]); b["sh_v"][j, :, :L].copy_(vi[0])
        return out, dec_rows

    # ------------------------------------------------------------------ forward
    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        md = attn_metadata
        if md is None:
            return output.fill_(0) if output is not None else query
        nkh, D = key.shape[1], key.shape[2]
        Hq = query.shape[1]
        st = self._ensure(nkh, D, Hq, query.device)
        cb = _codebook(query.device)
        na = md.num_actual_tokens
        q, k, v = query[:na], key[:na], value[:na]

        # a prompt step: some request has more than one new token, or the step schedules a new or resumed
        # request (a 1-token prompt has query length 1, like a decode row, but no store slot yet)
        if getattr(md, "max_query_len", None) != 1 or \
                (_STEP["prefill"] and not torch.cuda.is_current_stream_capturing()):
            ov = output[:na].view(na, Hq, D) if (output is not None and output.is_contiguous()) else None
            pout, dec_rows = self._prefill(q, k, v, md, st, cb, nkh, D, Hq, out=ov)
            if pout is not ov:
                output[:na] = pout.reshape(output[:na].shape)
            # Decode rows inside a prefill step: one call per run of consecutive rows.
            runs = []
            for (i, row) in dec_rows:
                if DECROW_BATCH and runs and runs[-1][0] + runs[-1][2] == i and runs[-1][1] + runs[-1][2] == row:
                    runs[-1][2] += 1
                else:
                    runs.append([i, row, 1])
            for i0, r0, n in runs:
                slots = st.pool.slots_of(md.block_table[i0:i0 + n, 0])
                self._decode_rows(st, cb, q[r0:r0 + n], k[r0:r0 + n], v[r0:r0 + n], n, output, r0, slots)
            return output

        if _env.flag("SEALKV_ATTN_OFF", False):
            # Timing only: the output is garbage. Skips the whole decode attention path, to
            # measure the rest of the model.
            output[:na].zero_()
            return output

        # ---------------- DECODE: 100% device-driven, capture-safe ----------------
        _CALLS[0] += 1
        if torch.cuda.is_current_stream_capturing():
            _CALLS[1] += 1
        if os.environ.get("SEALKV_CALLLOG") and _CALLS[0] % 360 == 0:
            with open(os.environ["SEALKV_CALLLOG"], "w") as f:
                f.write(f"decode_forward_calls={_CALLS[0]} during_capture={_CALLS[1]}\n")
        N = q.shape[0]
        # batch row -> store slot through the device LUT (padding rows: block id -1 ->
        # dummy slot). Fixed shapes, no host sync: capturable.
        slots = st.pool.slots_of(md.block_table[:N, 0])
        if _env.flag("SEALKV_SLOTCHECK", False) and st.li == 0:     # validation: host check
            exp = [st.pool.key2slot.get(kk, st.pool.dummy) for kk in md.block_table[:N, 0].tolist()]
            got = slots.tolist()
            if exp != got:
                msg = f"sealkv: slot LUT {got[:8]} != host map {exp[:8]}"
                if _env.flag("SEALKV_STRICT", False):
                    raise RuntimeError(msg)
                with open(os.environ.get("SEALKV_SLOTLOG", "/tmp/sealkv_slot.txt"), "a") as f:
                    f.write(msg + "\n")
        self._decode_rows(st, cb, q, k, v, N, output, 0, slots)
        return output

    @torch.no_grad()
    def _decode_rows(self, st, cb, q, k, v, N, output, orow, slots):
        """Rotate q/k/v, write the new token into its slot's ring (and sink while the
        context is < 128), seal one token for all layers (first layer only), run the
        fused kernel on the exact frame, rotate the output back. All per-step state is
        device-resident (slots, L), shapes are fixed, no branches -> capturable; short
        contexts are handled inside the kernel (all-dense frame)."""
        b = st.b
        nkh, D, Hq = st.nkh, st.D, st.Hq
        # 1) ONE launch: rotate q -> qbuf, rotate k/v -> ring row (L-1-128) % 256 [+ sink]
        qr = st.rot_write(slots, N, q.view(N, Hq, D), k.view(N, nkh, D), v.view(N, nkh, D),
                          st.qbuf[:N])
        # 2) ONE fused cross-layer seal per STEP (first layer only)
        if st.li == 0:
            st.seal_all(slots, N, cb)
        abl = os.environ.get("SEALKV_ABLATE", "")
        if abl == "ring":           # zero THIS layer's dense window after its own rot_write
            st.b["ring_k"].zero_(); st.b["ring_v"].zero_()   # (all-zero ring, every layer)
        elif abl and st.li == 0:
            pb = st.pool.b            # whole pool (all layers), once per step
            if abl == "mid":        # zero the quantised middle: output MUST change a lot
                pb["mid_ks"].zero_(); pb["mid_vs"].zero_(); pb["mid_mean"].zero_()
            elif abl == "mean":     # zero only the block means (u=0 -> -8 mus): BMS is read
                pb["mid_mean"].zero_()
            elif abl == "sink":
                pb["sink_k"].zero_(); pb["sink_v"].zero_()
        # 3) fused decode over the exact frame, rotated basis
        o_r = st.attend(qr, slots, N, cb, self.scale, st.cfg, st.op, st.lse, st.ptab,
                        st.obuf[:N])
        # 4) back to the model's basis, written straight into vLLM's output rows
        ov = output[orow:orow + N]
        if ov.dtype == torch.bfloat16 and ov.stride(-1) == 1:
            o = rot_kernels.rot_rows(o_r, ov.view(N, Hq, D), inverse=True)
        else:
            o = unrotate_bf16(o_r)
            ov.copy_(o.reshape(ov.shape))
        if "sh_k" in b:
            self._shadow_check(st, cb, q, k, v, N, slots.tolist(), o)

    # --------------------------------------------------------------- validation
    @torch.no_grad()
    def _shadow_check(self, st, cb, q, k, v, N, slots, o):
        """Debug check (SEALKV_SHADOW): compares the fused kernel's output with fp32 references
        computed per row from a full unrotated shadow copy of the KV. Reports the worst row."""
        b = st.b
        nkh, D, Hq = st.nkh, st.D, st.Hq
        G = Hq // nkh
        sc = float(self.scale)
        sl_ = torch.tensor(slots, dtype=torch.long, device=q.device)
        Ls = b["L"][sl_].tolist()
        for i in range(N):
            b["sh_k"][slots[i], :, Ls[i] - 1] = k[i]
            b["sh_v"][slots[i], :, Ls[i] - 1] = v[i]

        def att(qq, kk, vv):                       # qq [Hq, D], kk/vv [Hq, T, D]
            s_ = torch.einsum("hd,htd->ht", qq, kk)
            return torch.einsum("ht,htd->hd", torch.softmax(s_ * sc, -1), vv)

        def rel(x, y):
            return ((x.float() - y).norm() / y.norm()).item()

        def unrot(x):            # rotated bf16 store -> model basis, fp32
            _, Hi = _rot(x.device)
            return _fp32_mm(x, Hi)

        acc = {}
        full_norms = []     # per-row ||r_full|| (the "full" metric's reference norm)
        full_errs = []      # per-row "full" relative error, paired with full_norms
        for i in range(N):
            j = slots[i]
            Lh = Ls[i]
            qf = q[i].float()
            oi = o[i].float()
            skk = b["sh_k"][j, :, :Lh].float()
            svv = b["sh_v"][j, :, :Lh].float()
            r_full = att(qf, skk.repeat_interleave(G, 0), svv.repeat_interleave(G, 0))
            full_norms.append(r_full.norm().item())
            r_blk = att(qf, skk.repeat(G, 1, 1), svv.repeat(G, 1, 1))
            # exact frame: sink [0,128) u sealed middle [128, 128+smx) u ring [rlo, L)
            Sf = (Lh + 31) & ~31
            smx = max(0, Sf - HEAD_TOK - TAIL_TOK)
            ns_ = min(Lh, HEAD_TOK)
            rlo = max(HEAD_TOK + smx, ns_)
            ii = torch.cat([torch.arange(0, ns_),
                            torch.arange(HEAD_TOK, HEAD_TOK + smx),
                            torch.arange(rlo, max(rlo, Lh))]).to(q.device)
            r_reg = att(qf, skk[:, ii].repeat_interleave(G, 0),
                        svv[:, ii].repeat_interleave(G, 0))
            nb = smx // BLOCK
            if smx > 0:
                u_k, u_v, kmus, vmus = codec.unpack_mean_records(b["mid_mean"][j, :, :nb])
                _deq_k = (codec.dequant_blocks if KBITS == 4 else codec3.dequant_blocks_k2)
                dk = _deq_k(b["mid_kc"][j, :, :smx].reshape(nkh, nb, BLOCK, KWORD),
                            b["mid_ks"][j, :, :smx].reshape(nkh, nb, BLOCK),
                            u_k, kmus, cb).reshape(nkh, smx, D)
                _deq_v = (codec.dequant_blocks if VBITS == 4 else codec2.dequant_blocks_v2)
                dv = _deq_v(b["mid_vc"][j, :, :smx].reshape(nkh, nb, BLOCK, VWORD),
                            b["mid_vs"][j, :, :smx].reshape(nkh, nb, BLOCK),
                            u_v, vmus, cb).reshape(nkh, smx, D)
                _deq_k0 = (codec.dequant_tokens if KBITS == 4 else codec3.dequant_tokens_k2)
                dk0 = _deq_k0(b["mid_kc"][j, :, :smx], b["mid_ks"][j, :, :smx],
                              torch.zeros(1, device=q.device), cb)
            else:
                dk = dv = dk0 = torch.zeros(nkh, 0, D, device=q.device)
            rpos = torch.arange(rlo, max(rlo, Lh), device=q.device)
            rings = torch.remainder(rpos - HEAD_TOK, TAIL_TOK)
            kq = torch.cat([unrot(b["sink_k"][j][:, :ns_]), unrot(dk),
                            unrot(b["ring_k"][j][:, rings])], 1)
            vq = torch.cat([unrot(b["sink_v"][j][:, :ns_]), unrot(dv),
                            unrot(b["ring_v"][j][:, rings])], 1)
            r_deq = att(qf, kq.repeat_interleave(G, 0), vq.repeat_interleave(G, 0))
            vals = dict(
                full=rel(oi, r_full), blocked=rel(oi, r_blk), regions=rel(oi, r_reg),
                dequant=rel(oi, r_deq), reg_vs_full=rel(r_reg, r_full),
                e_sink=rel(unrot(b["sink_k"][j][:, :ns_]), skk[:, :ns_]),
                e_mid=rel(unrot(dk), skk[:, HEAD_TOK:HEAD_TOK + smx]) if smx else 0.0,
                e_mid_nomean=rel(unrot(dk0), skk[:, HEAD_TOK:HEAD_TOK + smx]) if smx else 0.0,
                e_ring=rel(unrot(b["ring_k"][j][:, rings]), skk[:, rpos]) if rpos.numel() else 0.0)
            full_errs.append(vals["full"])
            for kk_, vv_ in vals.items():
                acc[kk_] = max(acc.get(kk_, 0.0), vv_)     # report the WORST row
        # Report the reference norm of the worst row too. A relative error is unstable when the
        # reference norm is near zero, so filter on the norm when aggregating across steps.
        best_i = full_errs.index(acc["full"])
        acc["full_norm"] = full_norms[best_i]
        b["errs"].append(acc["full"])
        if len(b["errs"]) % 8 == 0:
            with open(os.environ["SEALKV_SHADOW"], "a") as f:
                f.write(f"lay={id(self)%10000} step={len(b['errs'])} L={Ls} "
                        f"smx={[max(0, ((x + 31) & ~31) - 384) for x in Ls]} "
                        + " ".join(f"{kk_}={vv_:.5f}" for kk_, vv_ in acc.items())
                        + f" rel_err={acc['full']:.5f}\n")


_HOOKED = [False]


_RID2KEY = {}         # request id -> its first block id (our slot key), while it is live


def _install_finish_hook():
    """Return store slots when vLLM retires requests. vLLM 0.16 drops a finished request
    from the persistent batch BEFORE the next step's _update_states reports it in
    scheduler_output.finished_req_ids, so the block id cannot be read at that point:
    instead the wrapper keeps a request-id -> first-block-id map, refreshed from the
    live batch before and after every _update_states (the post-call refresh catches
    requests admitted in this very step, so even a one-token request is covered), and
    frees the slot of every reported finished id. The absence-based reclaim in
    slot_for_key stays as the safety net."""
    if _HOOKED[0]:
        return
    _HOOKED[0] = True
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception:
        return
    orig = GPUModelRunner._update_states
    trace_prefix = os.environ.get("SEALKV_LENGTH_TRACE")
    if trace_prefix:
        from .length_trace import record_lengths

    def _refresh(ib):
        try:
            bt = ib.block_table[0].get_numpy_array()
            for rid, idx in ib.req_id_to_index.items():
                _RID2KEY[rid] = int(bt[idx, 0])
        except Exception as e:
            if _env.flag("SEALKV_STRICT", False):
                raise
            with open(os.environ.get("SEALKV_SLOTLOG", "/tmp/sealkv_slot.txt"), "a") as f:
                f.write(f"finish hook refresh error: {e!r}\n")

    def _update_states(self, scheduler_output, *a, **kw):
        nonlocal trace_prefix
        # Does this step schedule any prompt (a new or a resumed request)? forward() needs to know,
        # without a device sync, when a step that looks like pure decode also carries a prompt.
        try:
            cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
            resumed = bool(getattr(cached, "resumed_req_ids", None)) or \
                any(getattr(cached, "resumed_from_preemption", None) or ())
            _STEP["prefill"] = bool(getattr(scheduler_output, "scheduled_new_reqs", None)) or resumed
        except Exception:
            _STEP["prefill"] = True          # unknown -> the host path, which handles anything
        fin = getattr(scheduler_output, "finished_req_ids", None)
        dbg = os.environ.get("SEALKV_HOOKLOG")
        _refresh(self.input_batch)
        if fin:
            for rid in list(fin):
                key = _RID2KEY.pop(rid, None)
                if key is not None:
                    for pool in _POOL.values():
                        j = pool.free_key(key)
                        if dbg:
                            with open(dbg, "a") as f:
                                f.write(f"freed rid={rid} key={key} slot={j}\n")
                elif dbg:
                    with open(dbg, "a") as f:
                        f.write(f"rid={rid} finished but unknown key (never seen live)\n")
        r = orig(self, scheduler_output, *a, **kw)
        _refresh(self.input_batch)        # requests admitted in this step
        if trace_prefix:
            try:
                record_lengths(trace_prefix, self.input_batch, scheduler_output.num_scheduled_tokens)
            except (OSError, AttributeError, LookupError, TypeError, ValueError) as exc:
                _log().warning("Disabling SealKV length tracing (%s)", type(exc).__name__)
                trace_prefix = None
        return r

    GPUModelRunner._update_states = _update_states

    # A step with a new one-token prompt looks like a uniform decode step, but the request has
    # no store slot yet. Treat any step with a prompt as non-uniform. Capture and warm-up pass
    # force_uniform_decode explicitly, so they are unaffected.
    orig_uniform = GPUModelRunner._is_uniform_decode

    def _is_uniform_decode(max_num_scheduled_tokens, uniform_decode_query_len, num_tokens, num_reqs,
                           force_uniform_decode=None):
        if force_uniform_decode is None and _STEP["prefill"]:
            return False
        return orig_uniform(max_num_scheduled_tokens, uniform_decode_query_len, num_tokens, num_reqs,
                            force_uniform_decode)

    GPUModelRunner._is_uniform_decode = staticmethod(_is_uniform_decode)


def release(dev=None, force=False):
    """Frees the buffers this backend holds for `dev`, or for all devices: stores, workspaces,
    codebook and rotation matrices. Raises if requests are still mapped to slots, unless
    force=True. Call it after dropping an LLM, before building the next one in the same process.

    The autotuned kernel config (`_TUNED`) is kept. It depends only on the engine shape, and
    re-tuning can pick a different config, which changes greedy output. Set SEALKV_CFG to pin it."""
    keys = [str(dev)] if dev is not None else list(_POOL)
    for k in keys:
        pool = _POOL.get(k)
        if pool is not None and pool.key2slot and not force:
            raise RuntimeError(f"sealkv: release({k}) called with {len(pool.key2slot)} requests "
                               "still mapped to slots; finish them, or pass force=True if the "
                               "engine has already been dropped")
        _POOL.pop(k, None)
    for d in (_SCRATCH, _CB, _ROT):
        for kk in [kk for kk in d if dev is None or str(dev) in str(kk)]:
            d.pop(kk, None)
    rot_kernels._SIGNS.clear()
    codec._DEV_PERMS.clear()
    seal_kernels._INV.clear()
    _CALLS[0] = _CALLS[1] = 0
    _STEP["prefill"] = False
    torch.cuda.empty_cache()


def register():
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum, register_backend)
    register_backend(AttentionBackendEnum.CUSTOM,
                     "sealkv_vllm.backend.SealKVAttentionBackend")
    _install_finish_hook()
