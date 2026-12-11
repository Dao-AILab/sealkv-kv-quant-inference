"""Trellis front end: picks the Viterbi encoder implementation, and provides the two residual
encoders the codecs call (std-normalize, Viterbi, bf16 scale).

Backends:
  * ``cuda``      -- the CUDA encoders in ``sealkv.kernels.encoders``, for K in {2, 4} and
                     T = 128. Always the ``ctx=64`` search; ``SEALKV_ENC_CTX`` does not apply.
                     No host synchronization and no allocation outside the caching allocator,
                     so it is safe inside a captured CUDA graph.
  * ``hip``       -- the gfx1201 HIP encoders with the same row format and exact ctx=64 search.
  * ``triton``    -- a Triton encoder from ``sealkv._vendor.cptc_trellis``. This release does
                     not ship it, so this backend is never eligible.
  * ``reference`` -- :mod:`sealkv.trellis_ref`, an exact tail-biting Viterbi in pure PyTorch.
                     Runs on CPU or CUDA, any K in 1..8.

``auto`` (the default) picks the eligible native CUDA or HIP encoder, else ``triton`` when installed, else
``reference``. ``SEALKV_TRELLIS_BACKEND`` or the ``backend`` argument overrides the choice; an
explicit choice that is not eligible for the given (K, T, device) raises.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Optional, Tuple

import torch

from . import trellis_ref

_BACKENDS = ("cuda", "hip", "triton", "reference")
_CUDA_ELIGIBLE = {(2, 128), (4, 128)}
_last_backend: dict = {}
_fp16_cb_cache: dict = {}


def _fp16_codebook(codebook: torch.Tensor) -> torch.Tensor:
    """Cached bf16 (or any dtype) -> fp16 conversion of a codebook tensor, keyed by (device,
    data pointer). Callers pass one persistent codebook per device, so the encoders' own
    per-codebook caches hit. Without this cache each call would allocate a new tensor, which
    also rebuilds the packed codebook and is not safe inside CUDA-graph capture."""
    if codebook.dtype == torch.float16 and codebook.is_contiguous():
        return codebook
    key = (codebook.device, codebook.data_ptr())
    cached = _fp16_cb_cache.get(key)
    if cached is None or cached.shape != codebook.shape:
        cached = _fp16_cb_cache[key] = codebook.to(torch.float16).contiguous()
    return cached


def _vendored_triton_available() -> bool:
    try:
        return importlib.util.find_spec("sealkv._vendor.cptc_trellis") is not None
    except ModuleNotFoundError:
        return False  # sealkv._vendor is not part of this release


def _cuda_encoders():
    try:
        from .kernels import encoders
    except Exception:
        return None
    return encoders


def _eligible(backend: str, W: torch.Tensor, K: int, T: int) -> Tuple[bool, str]:
    if backend in ("cuda", "hip"):
        if (backend == "hip") != bool(torch.version.hip):
            return False, f"{backend} backend is unavailable in this PyTorch build"
        if not W.is_cuda:
            return False, f"{backend} backend needs a GPU tensor"
        if backend == "hip" and torch.cuda.get_device_properties(W.device).gcnArchName.split(":")[0] != "gfx1201":
            return False, "hip encoder requires gfx1201"
        if (K, T) not in _CUDA_ELIGIBLE:
            return False, f"{backend} backend only supports (K, T) in {sorted(_CUDA_ELIGIBLE)}"
        if _cuda_encoders() is None:
            return False, "sealkv.kernels.encoders is not available (import failed)"
        return True, ""
    if backend == "triton":
        if not _vendored_triton_available():
            return False, "sealkv._vendor.cptc_trellis is not installed"
        if not W.is_cuda:
            return False, "triton backend needs a CUDA tensor"
        return True, ""
    if backend == "reference":
        return True, ""
    return False, f"unknown backend {backend!r}"


def _pick_auto(W: torch.Tensor, K: int, T: int) -> str:
    for backend in ("hip" if torch.version.hip else "cuda", "triton"):
        ok, _ = _eligible(backend, W, K, T)
        if ok:
            return backend
    return "reference"


def quantize(W_fp16: torch.Tensor, codebook_fp16: torch.Tensor, K: int, T: int,
            backend: Optional[str] = None) -> torch.Tensor:
    """Viterbi-quantize ``W_fp16 [..., T]`` against ``codebook_fp16 [2**L]``. Returns
    ``[..., T]`` uint8 symbols in ``[0, 2**K)``."""
    requested = backend or os.environ.get("SEALKV_TRELLIS_BACKEND") or "auto"
    if requested == "auto":
        chosen = _pick_auto(W_fp16, K, T)
    else:
        ok, reason = _eligible(requested, W_fp16, K, T)
        if not ok:
            raise ValueError(f"trellis backend {requested!r} is not eligible here: {reason}")
        chosen = requested
    _last_backend[(K, T)] = chosen

    orig_shape = W_fp16.shape
    Wf = W_fp16.reshape(-1, T)
    if chosen in ("cuda", "hip"):
        encoders = _cuda_encoders()
        fn = encoders.viterbi_encode if K == 4 else encoders.viterbi2_encode
        sym = fn(Wf.to(torch.float16).contiguous(), _fp16_codebook(codebook_fp16))
    elif chosen == "triton":
        from sealkv._vendor.cptc_trellis import triton_viterbi
        sym = triton_viterbi.quantize(Wf.to(torch.float16).contiguous(),
                                      _fp16_codebook(codebook_fp16), K=K, T=T)
    else:
        sym = trellis_ref.quantize(Wf, codebook_fp16, K=K, T=T)
    return sym.reshape(*orig_shape).to(torch.uint8)


def backend_report() -> dict:
    """The backend actually used per ``(K, T)`` so far in this process, for ``run_config.json``."""
    return {f"K{k}_T{t}": v for (k, t), v in _last_backend.items()}


# --------------------------------------------------------------------- naive residual encode
def _naive_encode(x: torch.Tensor, codebook_bf16: torch.Tensor, K: int, T: int, pack_fn):
    """Common body of ``encode_residual_k4`` / ``encode_residual_2bit``: per-token std over
    the last dim, rescale to the codebook's N(0, 4) target, Viterbi, pack, bf16 scale."""
    assert x.shape[-1] == T
    orig_shape = x.shape
    xf = x.reshape(-1, T).to(torch.float32)
    std = xf.std(dim=-1, unbiased=False).clamp_min(1e-12)
    xn = (xf * (2.0 / std).unsqueeze(-1)).to(torch.float16).contiguous()
    cb = _fp16_codebook(codebook_bf16.to(xn.device))
    sym = quantize(xn, cb, K=K, T=T)                       # [N, T] uint8
    codes = pack_fn(sym).reshape(*orig_shape[:-1], -1)
    scale = (std / 2.0).to(torch.bfloat16).reshape(orig_shape[:-1])
    return codes, scale


def encode_residual_k4(x: torch.Tensor, codebook_bf16: torch.Tensor, T: int = 128):
    """The K=4 naive residual encoder (``codec.py``'s ``_encode_residual``): returns
    ``(codes [..., 16] int32, scale [...] bf16)``."""
    from . import pack
    return _naive_encode(x, codebook_bf16, K=4, T=T, pack_fn=pack.pack_nibbles_to_int32)


def encode_residual_2bit(x: torch.Tensor, codebook_bf16: torch.Tensor, T: int = 128,
                        pack_fn=None):
    """The K=2 naive residual encoder (``codec2.py``/``codec3.py``): returns
    ``(codes [..., 8] int32, scale [...] bf16)`` in whatever 2-bit storage order ``pack_fn``
    lays out (V's permuted order or K's natural order)."""
    assert pack_fn is not None
    return _naive_encode(x, codebook_bf16, K=2, T=T, pack_fn=pack_fn)
