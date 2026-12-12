"""Prefill Viterbi encoders for K=4 and K=2 (L=10, T=128): the CUDA and HIP Viterbi encoders, the fused
per-token normalise+encode+pack entry points used by the prefill seal, and the INT4 block-mean
prologue.

Two compiled extensions sit behind this module: ``encode_k4.cu`` (K=4) and ``encode_2bit.cu``
(K=2). ``module()`` and ``module2()`` build and cache them; ``module()`` also builds the K=2
extension on CUDA. On ROCm the two widths warm independently. ``sealkv.trellis``'s ``cuda`` backend calls
``viterbi_encode`` and ``viterbi2_encode`` at ``ctx=64`` regardless of ``SEALKV_ENC_CTX``.
That variable only changes the fused entry points below (``seal_encode_into``,
``seal_encode_kv``, ``seal2_encode_into``).
"""
from __future__ import annotations

import os
from typing import Tuple

import torch

from . import _build, native_hip

# ---------------------------------------------------------------------------------- ctx values
# Accepted ctx values. ctx=64 is the two-pass tail-biting search; a negative ctx = -E selects
# the one-pass encoder with E warm-up columns. The compiled K4 launcher also takes ctx in
# {48, 32} (a two-pass search with a narrowed forward context), but the wrapper rejects them
# because their reconstruction quality was not validated.
K4_CTX_VALID: Tuple[int, ...] = (64, -32, -40, -48, -64)
K2_CTX_VALID: Tuple[int, ...] = (64, -32, -48, -64, -96)


def _validate_ctx(name: str, value: int, valid: Tuple[int, ...]) -> int:
    if value not in valid:
        raise ValueError(f"{name}={value} is not one of the supported encoder variants {valid}.")
    return value


def parse_ctx_env(name: str, k: int, default: int) -> int:
    """Parses an integer environment variable strictly against the tested ``ctx`` values for
    ``K`` bits (``K4_CTX_VALID`` for ``k=4``, ``K2_CTX_VALID`` for ``k=2``); unset means
    ``default``. Exposed as a plain function (rather than only run once at import time) so a
    test can exercise the exact validation ``SEALKV_ENC_CTX``/``SEALKV_ENC2_CTX`` get without
    reloading this module."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    valid = K4_CTX_VALID if k == 4 else K2_CTX_VALID
    return _validate_ctx(name, value, valid)


# CTX (K=4) and CTX2 (K=2): the variants the fused entry points use. CTX2 follows CTX when the
# 2-bit kernel supports that variant, else it falls back to ctx=64.
CTX = parse_ctx_env("SEALKV_ENC_CTX", 4, 64)
CTX2 = parse_ctx_env("SEALKV_ENC2_CTX", 2, CTX if CTX in K2_CTX_VALID else 64)

WARPS = int(os.environ.get("SEALKV_ENC_WARPS", "4"))
BPS = int(os.environ.get("SEALKV_ENC_BPS", "16"))
BPS2 = int(os.environ.get("SEALKV_ENC2_BPS", "16"))

_mod = None
_mod2 = None
_cbw: dict = {}
_cbw2: dict = {}
_vperm: dict = {}


# --------------------------------------------------------------------------------- build/cache
def module():
    """Builds (once per process) and returns the compiled K4 encoder extension
    (``encode_k4.cu``). CUDA also builds the K2 extension for existing callers."""
    global _mod
    if _mod is None:
        _mod = _build.load_extension(
            name="sealkv_encode_k4",
            sources=[_build.csrc_path("encode_k4.cu")],
            defs_env="SEALKV_ENC_K4_DEFS",
        )
    if not torch.version.hip:
        module2()
    return _mod


def module2():
    """Builds (once per process) and returns the compiled K2 encoder extension
    (``encode_2bit.cu``)."""
    global _mod2
    if _mod2 is None:
        _mod2 = _build.load_extension(
            name="sealkv_encode_2bit",
            sources=[_build.csrc_path("encode_2bit.cu")],
            defs_env="SEALKV_ENC_2BIT_DEFS",
        )
    return _mod2


def codebook(cb_bf16: torch.Tensor):
    """(fp16 codebook, per-lane packed codebook words) for the K4 encoder, cached per
    ``(device, data pointer)``."""
    key = (cb_bf16.device, cb_bf16.data_ptr())
    if key not in _cbw:
        cb16 = cb_bf16.to(torch.float16).contiguous()
        _cbw[key] = (cb16, module().codebook_words(cb16))
    return _cbw[key]


def codebook2(cb_bf16: torch.Tensor):
    """(per-lane packed codebook pairs, the K2/V2 storage permutation) for the K2 encoder,
    cached per ``(device, data pointer)`` / device. The permutation comes from ``sealkv.codec2``."""
    key = (cb_bf16.device, cb_bf16.data_ptr())
    if key not in _cbw2:
        cb16 = cb_bf16.to(torch.float16).contiguous()
        _cbw2[key] = module2().codebook_words2(cb16)
    if cb_bf16.device not in _vperm:
        from sealkv import codec2
        _vperm[cb_bf16.device] = codec2._perm_on(cb_bf16.device).to(torch.int32).contiguous()
    return _cbw2[key], _vperm[cb_bf16.device]


# ------------------------------------------------------------------------------- row-level API
def viterbi_encode(W_fp16: torch.Tensor, cb_bf16: torch.Tensor, ctx: int = 64) -> torch.Tensor:
    """CUDA Viterbi quantize at K=4, T=128: ``W_fp16 [R, 128]`` (already rescaled to the
    codebook's target N(0, 4) scale) -> ``[R, 128]`` uint8 symbols in ``[0, 16)``, one per
    trellis dimension. ``sealkv.trellis``'s ``cuda`` backend calls this with the default
    ``ctx=64``. ``ctx`` accepts any value in ``K4_CTX_VALID``.

    The compiled extension returns nibble-packed codes (``[R, 16]`` int32); this wrapper
    unpacks them with ``sealkv.pack.unpack_int32_to_nibbles``."""
    from sealkv import pack as pack_mod
    assert W_fp16.dim() == 2 and W_fp16.shape[1] == 128, f"W [R, 128] fp16, got {tuple(W_fp16.shape)}"
    ctx = _validate_ctx("ctx", ctx, K4_CTX_VALID)
    if ctx == 64 and native_hip.enabled():
        return pack_mod.unpack_int32_to_nibbles(native_hip.encode(W_fp16.half().contiguous(), cb_bf16, 4))
    cb16, cbw = codebook(cb_bf16)
    packed = module().viterbi_encode(W_fp16.to(torch.float16).contiguous(), cb16, cbw, WARPS, BPS, ctx)
    return pack_mod.unpack_int32_to_nibbles(packed)


def viterbi2_encode(W_fp16: torch.Tensor, cb_bf16: torch.Tensor, ctx: int = 64) -> torch.Tensor:
    """CUDA Viterbi quantize at K=2, T=128: ``W_fp16 [R, 128]`` -> ``[R, 128]`` uint8 symbols in
    ``[0, 4)``, the same contract as ``viterbi_encode``.

    The compiled call uses ``layout=0`` (natural order), and this wrapper unpacks with
    ``sealkv.codec3.unpack_k2``. The symbols do not depend on the storage layout, which only
    changes the final packing step."""
    from sealkv import codec3
    assert W_fp16.dim() == 2 and W_fp16.shape[1] == 128, f"W [R, 128] fp16, got {tuple(W_fp16.shape)}"
    ctx = _validate_ctx("ctx", ctx, K2_CTX_VALID)
    if ctx == 64 and native_hip.enabled():
        return codec3.unpack_k2(native_hip.encode(W_fp16.half().contiguous(), cb_bf16, 2))
    cbw2, vperm = codebook2(cb_bf16)
    packed = module2().viterbi2_encode(W_fp16.to(torch.float16).contiguous(), cbw2, vperm, 0, BPS2, ctx)
    return codec3.unpack_k2(packed)


# ------------------------------------------------------------------------- fused prefill seal
def seal_encode_into(X: torch.Tensor, std: torch.Tensor, cb_bf16: torch.Tensor,
                     codes_out: torch.Tensor, scale_out: torch.Tensor, rin: int, rout: int) -> None:
    """Fused prefill seal: residual ``X [G*rin, 128]`` fp32 + per-row ``std`` fp32 -> nibble-packed
    codes written into ``codes_out`` rows ``(g*rout + r)`` and ``bf16(std/2)`` into ``scale_out``,
    in one launch. Uses the module-level ``CTX`` (``SEALKV_ENC_CTX``). ``viterbi_encode`` does not
    read this variable."""
    if CTX == 64 and native_hip.enabled():
        native_hip.encode(X, cb_bf16, 4, std=std, codes=codes_out, scales=scale_out, rin=rin, rout=rout)
        return
    cb16, cbw = codebook(cb_bf16)
    module().seal_encode_into(X, std, cb16, cbw, codes_out, scale_out, rin, rout, WARPS, BPS, CTX)


def seal_encode_kv(X: torch.Tensor, std: torch.Tensor, cb_bf16: torch.Tensor, kc: torch.Tensor,
                   ks: torch.Tensor, vc: torch.Tensor, vs: torch.Tensor, rin: int, rout: int) -> None:
    """K rows then V rows of one layer (``X [2*G*rin, 128]``) in one launch. Always the
    module-level ``CTX``."""
    if CTX == 64 and native_hip.enabled():
        pairs = zip(X.chunk(2), std.chunk(2), (kc, vc), (ks, vs))
        for x, sd, codes, scales in pairs:
            native_hip.encode(x, cb_bf16, 4, std=sd, codes=codes, scales=scales, rin=rin, rout=rout)
        return
    cb16, cbw = codebook(cb_bf16)
    module().seal_encode_kv(X, std, cb16, cbw, kc, ks, vc, vs, rin, rout, WARPS, BPS, CTX)


def seal2_encode_into(X: torch.Tensor, std: torch.Tensor, cb_bf16: torch.Tensor,
                      codes_out: torch.Tensor, scale_out: torch.Tensor, rin: int, rout: int,
                      layout: int) -> None:
    """Fused 2-bit prefill seal, the K=2 counterpart of ``seal_encode_into``: residual
    ``X [G*rin, 128]`` fp32 + ``std`` fp32 -> codes ``[G, rout, 8]`` int32 (``layout=0``:
    ``sealkv.codec3`` order, ``layout=1``: ``sealkv.codec2`` order) + ``bf16(std/2)`` scales.
    Uses the module-level ``CTX2`` (``SEALKV_ENC2_CTX``)."""
    if CTX2 == 64 and native_hip.enabled():
        native_hip.encode(X, cb_bf16, 2, bool(layout), std=std, codes=codes_out, scales=scale_out, rin=rin, rout=rout)
        return
    cbw2, vperm = codebook2(cb_bf16)
    module2().seal2_encode_into(X, std, cbw2, vperm, codes_out, scale_out, rin, rout, layout, BPS2, CTX2)


def block_mean_residual(x_rows: torch.Tensor, nb: int, base: torch.Tensor, u: torch.Tensor,
                        mus: torch.Tensor) -> None:
    """Exact ``sealkv.codec.int4_block_mean`` + residual for ``x_rows`` (bf16
    ``[G, >=16*nb, 128]``, row stride 128) into ``base`` (fp32 ``[G, 16*nb, 128]``), ``u``
    (uint8 ``[G, nb, 128]``), ``mus`` (bf16 ``[G, nb]``)."""
    if nb == 0 or x_rows.shape[0] == 0:
        return
    if native_hip.enabled():
        native_hip.launch("seal", [x_rows, None, None, None, None, base, None, u, mus],
                          [1, x_rows.shape[0], 1, nb, nb * 16, 0, 1, x_rows.stride(0), 0])
        return
    module().block_mean_residual(x_rows, x_rows.stride(0), nb, base, u, mus)
