"""SealKV K4V2 codec: the V role coded at 2 bits/value on the same L=10 trellis and codebook as
K4, with the same INT4 per-channel block mean and per-token bf16 residual scale. A token's 128
symbols take 8 int32 words (16 for K4).

Trellis decode for K=2 (L=10, T=128): the state of value d is the 10 consecutive bits
[2d, 2d+10) of the token's 256-bit symbol stream (5 symbols, wrapping mod 128):

    state[d] = sym[d] | sym[d+1]<<2 | sym[d+2]<<4 | sym[d+3]<<6 | sym[d+4]<<8   (d+i mod 128)
    v_hat[t, d] = scale[t] * cb[state[d]] + mu_hat[d]

Storage layout: a token's 128 symbols form 32 "logical bytes" (logical byte c holds the
symbols of dims 4c..4c+3, at bit 2*(d%4)). The bytes are stored permuted into 8 int32 words,
so that one ldmatrix.x4.trans per 16-token block gives each lane the bytes its mma A
fragments need:

    storage byte position p  <-  logical byte  c(p) = ((p & 15) >> 1) + 8*(p & 1) + 16*(p >> 4)

The dim-to-lane map matches K4, so the mean records and the per-token scales are the same as
in K4V4.
"""
from __future__ import annotations

import torch

from sealkv import codec as codec4

BLOCK = codec4.BLOCK          # 16 tokens per sealed block
D = codec4.D                  # 128 dims
VBITS = 2
VWORDS = D * VBITS // 32      # 8 int32 words per token per head
SYM_PER_BYTE = 8 // VBITS     # 4 symbols per logical byte
NLBYTE = D // SYM_PER_BYTE    # 32 logical bytes per token


# ------------------------------------------------------------------ storage permutation
def storage_byte_perm() -> torch.Tensor:
    """perm[p] = the LOGICAL byte stored at storage byte position p (see the module doc)."""
    p = torch.arange(NLBYTE, dtype=torch.int64)
    c = ((p & 15) >> 1) + 8 * (p & 1) + 16 * (p >> 4)
    assert c.sort().values.equal(torch.arange(NLBYTE)), "v2 storage byte map is not a permutation"
    return c


_PERM = storage_byte_perm()
_DEV_PERM: dict = {}


def _perm_on(device) -> torch.Tensor:
    key = str(device)
    t = _DEV_PERM.get(key)
    if t is None:
        t = _PERM.to(device)
        _DEV_PERM[key] = t
    return t


# ------------------------------------------------------------------ pack / unpack
def pack_v2(sym: torch.Tensor) -> torch.Tensor:
    """``[..., 128] uint8`` 2-bit symbols -> ``[..., 8] int32`` in the kernel's storage order."""
    assert sym.shape[-1] == D, tuple(sym.shape)
    s = sym.to(torch.int64) & 0x3
    # logical bytes: byte c = sym[4c] | sym[4c+1]<<2 | sym[4c+2]<<4 | sym[4c+3]<<6
    s = s.reshape(*sym.shape[:-1], NLBYTE, SYM_PER_BYTE)
    shifts = torch.arange(SYM_PER_BYTE, device=sym.device, dtype=torch.int64) * VBITS
    lb = (s << shifts).sum(-1)                                   # [..., 32] logical bytes
    sb = lb[..., _perm_on(sym.device)]                           # -> storage byte order
    sb = sb.reshape(*sym.shape[:-1], VWORDS, 4)
    w = (sb << torch.arange(4, device=sym.device, dtype=torch.int64) * 8).sum(-1)
    w = torch.where(w >= (1 << 31), w - (1 << 32), w)
    return w.to(torch.int32).contiguous()


def unpack_v2(words: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_v2` -> ``[..., 128] uint8`` symbols in dim order."""
    assert words.shape[-1] == VWORDS, tuple(words.shape)
    u = words.to(torch.int64) & 0xFFFFFFFF
    sb = ((u.unsqueeze(-1) >> (torch.arange(4, device=words.device, dtype=torch.int64) * 8)) & 0xFF)
    sb = sb.reshape(*words.shape[:-1], NLBYTE)                   # storage byte order
    lb = torch.empty_like(sb)
    lb[..., _perm_on(words.device)] = sb                         # -> logical byte order
    sym = ((lb.unsqueeze(-1) >> (torch.arange(SYM_PER_BYTE, device=words.device,
                                              dtype=torch.int64) * VBITS)) & 0x3)
    return sym.reshape(*words.shape[:-1], D).to(torch.uint8).contiguous()


# ------------------------------------------------------------------ encode / decode
def encode_residual_v2(x: torch.Tensor, codebook_bf16: torch.Tensor):
    """Per-token CPTC-2 encode of the mean-subtracted residual ``x [..., 128]``.
    Returns (codes [..., 8] int32, scale [...] bf16). Same protocol as the K=4 encoder
    (fp32 std over the head dim, rescale to the codebook's N(0,4) target, Viterbi, bf16 scale)."""
    from sealkv import trellis
    return trellis.encode_residual_2bit(x, codebook_bf16, T=D, pack_fn=pack_v2)


def state_from_symbols(sym: torch.Tensor) -> torch.Tensor:
    """10-bit trellis state per dim from ``[..., 128]`` 2-bit symbols (5-symbol sliding ring)."""
    s = sym.to(torch.int64)
    st = torch.zeros_like(s)
    for i in range(5):
        st |= (torch.roll(s, -i, dims=-1) & 0x3) << (2 * i)
    return st & 0x3FF


def dequant_tokens_v2(codes, scale, mu_hat, codebook_bf16) -> torch.Tensor:
    """Golden fp32 dequant ``cb[state] * scale + mu_hat`` for ``codes [..., 8]`` int32."""
    st = state_from_symbols(unpack_v2(codes))
    cb = codebook_bf16.to(torch.float32).to(codes.device)
    return cb[st] * scale.to(torch.float32).unsqueeze(-1) + mu_hat.to(torch.float32)


def dequant_blocks_v2(codes, scale, u, mus, codebook_bf16) -> torch.Tensor:
    """codes [...,16,8], scale [...,16], u [...,128], mus [...] -> x_hat [...,16,128] fp32."""
    mu_hat = codec4.mean_from_int4(u, mus)
    return dequant_tokens_v2(codes, scale,
                             mu_hat.unsqueeze(-2).expand(*codes.shape[:-1], D), codebook_bf16)


def seal_blocks_v2(xblk: torch.Tensor, codebook_bf16: torch.Tensor):
    """Seal whole blocks for the V role at 2 bits. ``xblk [..., 16, 128]`` rotated.
    The INT4 block mean is the same as K4V4's (codec.int4_block_mean)."""
    u, mus, mu_hat = codec4.int4_block_mean(xblk)
    base = xblk.to(torch.float32) - mu_hat.unsqueeze(-2)
    codes, scale = encode_residual_v2(base, codebook_bf16)
    return dict(codes=codes, scale=scale, u=u, mus=mus, mu_hat=mu_hat)
