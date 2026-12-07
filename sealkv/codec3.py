"""SealKV K2V2 codec: K and V both coded at 2 bits/value on the same L=10 trellis and codebook,
with the same INT4 per-channel block mean and per-token bf16 residual scale. Each (token, head)
takes 8 int32 words for K and 8 for V: 77 B/token/head, against 109 for K4V2 and 141 for K4V4.

The V role uses codec2's layout. The K role uses the natural storage order:

    symbol d  ->  word d // 16,  bits 2 * (d % 16)

which is the 2-bit analogue of codec.py's 4-bit K layout. The mean records (kmu, vmu) stay
permuted as in codec.py.

Trellis decode for K=2 (L=10, T=128), the same rule as the V role:

    state[d] = sym[d] | sym[d+1]<<2 | sym[d+2]<<4 | sym[d+3]<<6 | sym[d+4]<<8   (d+i mod 128)
    x_hat[t, d] = scale[t] * cb[state[d]] + mu_hat[d]
"""
from __future__ import annotations

import torch

from sealkv import codec as codec4
from sealkv import codec2

BLOCK = codec4.BLOCK          # 16 tokens per sealed block
D = codec4.D                  # 128 dims
KBITS = 2
KWORDS = D * KBITS // 32      # 8 int32 words per token per head
SYM_PER_WORD = 32 // KBITS    # 16 symbols per int32 word

# V role: same layout as K4V2 (codec2).
VBITS = codec2.VBITS
VWORDS = codec2.VWORDS
pack_v2 = codec2.pack_v2
unpack_v2 = codec2.unpack_v2
encode_residual_v2 = codec2.encode_residual_v2
dequant_tokens_v2 = codec2.dequant_tokens_v2
dequant_blocks_v2 = codec2.dequant_blocks_v2
state_from_symbols = codec2.state_from_symbols


# ------------------------------------------------------------------ pack / unpack (K role)
def pack_k2(sym: torch.Tensor) -> torch.Tensor:
    """``[..., 128] uint8`` 2-bit symbols -> ``[..., 8] int32``, NATURAL order:
    symbol d lands in word d // 16 at bits 2 * (d % 16), little-endian within the word."""
    assert sym.shape[-1] == D, tuple(sym.shape)
    s = (sym.to(torch.int64) & 0x3).reshape(*sym.shape[:-1], KWORDS, SYM_PER_WORD)
    shifts = torch.arange(SYM_PER_WORD, device=sym.device, dtype=torch.int64) * KBITS
    w = (s << shifts).sum(-1)
    w = torch.where(w >= (1 << 31), w - (1 << 32), w)
    return w.to(torch.int32).contiguous()


def unpack_k2(words: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_k2` -> ``[..., 128] uint8`` symbols in dim order."""
    assert words.shape[-1] == KWORDS, tuple(words.shape)
    u = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(SYM_PER_WORD, device=words.device, dtype=torch.int64) * KBITS
    sym = (u.unsqueeze(-1) >> shifts) & 0x3
    return sym.reshape(*words.shape[:-1], D).to(torch.uint8).contiguous()


# ------------------------------------------------------------------ encode / decode (K role)
def encode_residual_k2(x: torch.Tensor, codebook_bf16: torch.Tensor):
    """Per-token CPTC-2 encode of the mean-subtracted residual ``x [..., 128]``.
    Returns (codes [..., 8] int32 in natural order, scale [...] bf16). Only the packer
    differs from codec2, so the same residual gives the same symbols in either layout."""
    from sealkv import trellis
    return trellis.encode_residual_2bit(x, codebook_bf16, T=D, pack_fn=pack_k2)


def dequant_tokens_k2(codes, scale, mu_hat, codebook_bf16) -> torch.Tensor:
    """Golden fp32 dequant ``cb[state] * scale + mu_hat`` for ``codes [..., 8]`` int32."""
    st = state_from_symbols(unpack_k2(codes))
    cb = codebook_bf16.to(torch.float32).to(codes.device)
    return cb[st] * scale.to(torch.float32).unsqueeze(-1) + mu_hat.to(torch.float32)


def dequant_blocks_k2(codes, scale, u, mus, codebook_bf16) -> torch.Tensor:
    """codes [...,16,8], scale [...,16], u [...,128], mus [...] -> x_hat [...,16,128] fp32."""
    mu_hat = codec4.mean_from_int4(u, mus)
    return dequant_tokens_k2(codes, scale,
                             mu_hat.unsqueeze(-2).expand(*codes.shape[:-1], D), codebook_bf16)


def seal_blocks_k2(xblk: torch.Tensor, codebook_bf16: torch.Tensor):
    """Seal whole blocks for the K role at 2 bits. ``xblk [..., 16, 128]`` rotated.
    The INT4 block mean is the same as K4V4's (codec.int4_block_mean)."""
    u, mus, mu_hat = codec4.int4_block_mean(xblk)
    base = xblk.to(torch.float32) - mu_hat.unsqueeze(-2)
    codes, scale = encode_residual_k2(base, codebook_bf16)
    return dict(codes=codes, scale=scale, u=u, mus=mus, mu_hat=mu_hat)


# ------------------------------------------------------------------ cross-role invariant
def k2_from_v2_codes(vcodes: torch.Tensor) -> torch.Tensor:
    """Re-lay a V2 (permuted) code stream into K2 (natural) order. Same symbols, same states,
    so dequant_tokens_k2(k2_from_v2_codes(c), ...) == dequant_tokens_v2(c, ...) exactly.
    Only used by the tests, as an independent check that the two packers agree."""
    return pack_k2(unpack_v2(vcodes))


def encode_symbols_2bit(x: torch.Tensor, codebook_bf16: torch.Tensor):
    """One Viterbi launch for BOTH 2-bit roles: ``x [..., 128]`` -> (sym [..., 128] uint8,
    scale [...] bf16). K2V2 codes the K and V residuals at the same width, so the serving
    path can encode them together exactly as K4V4 did and only the packer differs
    (pack_k2 for K, codec2.pack_v2 for V). Per-row work, so this is bitwise identical to
    calling encode_residual_k2 / encode_residual_v2 separately."""
    from sealkv import trellis

    orig = x.shape
    xf = x.reshape(-1, D).to(torch.float32)
    std = xf.std(dim=-1, unbiased=False).clamp_min(1e-12)
    xn = (xf * (2.0 / std).unsqueeze(-1)).to(torch.float16).contiguous()
    # Use the cached fp16 codebook. A new tensor per call would miss the encoder's build cache,
    # which is not safe inside CUDA-graph capture.
    cb = trellis._fp16_codebook(codebook_bf16.to(xn.device))
    sym = trellis.quantize(xn, cb, K=KBITS, T=D)
    return sym.reshape(*orig[:-1], D), (std / 2.0).to(torch.bfloat16).reshape(orig[:-1])
