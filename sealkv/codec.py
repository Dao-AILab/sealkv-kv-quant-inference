"""SealKV block codec: an INT4 block mean (offset-binary, one bf16 scale per 16-token block)
plus per-token CPTC-4 trellis codes of the mean-subtracted residual.

All functions take tensors already in the rotated basis (see rotation.py). A block is 16 tokens
x 128 channels of one head.

Kernel storage layout:
  codes  [..., 16] int32   nibble d in word d//8, bits 4*(d%8)
  scale  [...]     bf16    per token, = std(residual)/2
  kmu    [..., 16] int32   permuted for the QK-mean mma B fragments: word 4*wsel+m (m<4),
                           low-half nibble s (bits 4s, s<4) = dim 32wsel + 16(m>>1) + 4(m&1) + s,
                           high-half nibble s (bits 16+4s)  = that dim + 8
  vmu    [..., 16] int32   PERMUTED for the PV-mean mma A fragments: halfword h=4*gp+q (gp<8, q<4)
                           holds nibbles of dims 32q + 8(gp>>1) + 4(gp&1) + {0,1,2,3}
  mus    [...]     bf16    per block mean scale, mu_hat[d] = mus * (u[d] - 8)
"""
from __future__ import annotations

from typing import Tuple

import torch

from sealkv import trellis

BLOCK = 16
D = 128
MEAN_LEVELS = 7          # |u - 8| <= 7 -> u in [1, 15]; 0 is never produced but decodes fine


def _encode_residual(x: torch.Tensor, codebook_bf16: torch.Tensor):
    """Per-token CPTC-4 encode of ``x [..., 128]`` -> (codes [...,16] int32, scale [...] bf16)."""
    return trellis.encode_residual_k4(x, codebook_bf16, T=D)


# --------------------------------------------------------------------------- INT4 block mean
def block_mean_f32(xblk: torch.Tensor) -> torch.Tensor:
    """``xblk [..., 16, 128]`` -> fp32 mean over the 16 tokens, summed as a fixed pairwise
    tree and scaled by 1/16. The order is fixed so the result does not depend on the tensor
    shape: one fp32 ulp can flip ``round(mu / mus)`` and change the INT4 mean of a block."""
    x = xblk.to(torch.float32)
    while x.shape[-2] > 1:
        x = x[..., 0::2, :] + x[..., 1::2, :]
    return x.squeeze(-2) * (1.0 / BLOCK)


def int4_block_mean(xblk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``xblk [..., 16, 128]`` (any float dtype) -> (u [...,128] uint8, mus [...] bf16,
    mu_hat [...,128] fp32).  mu_hat is what BOTH the encoder and the kernel use."""
    assert xblk.shape[-2] == BLOCK and xblk.shape[-1] == D, tuple(xblk.shape)
    mu = block_mean_f32(xblk)                                       # [..., 128]
    mus = (mu.abs().amax(dim=-1) / MEAN_LEVELS).to(torch.bfloat16)  # [...]
    musf = mus.to(torch.float32)
    q = mu / musf.unsqueeze(-1).clamp_min(1e-30)   # mus == 0 -> mu == 0 -> q == 0
    u = (torch.round(q) + 8).clamp_(0, 15).to(torch.uint8)
    mu_hat = musf.unsqueeze(-1) * (u.to(torch.float32) - 8.0)
    return u, mus, mu_hat


def mean_from_int4(u: torch.Tensor, mus: torch.Tensor) -> torch.Tensor:
    """Kernel-side reconstruction ``mus * (u - 8)`` in fp32."""
    return mus.to(torch.float32).unsqueeze(-1) * (u.to(torch.float32) - 8.0)


# --------------------------------------------------------------------------- mean packing
def pack_natural(nib: torch.Tensor) -> torch.Tensor:
    """Natural nibble order (the codes' packer): nibble d -> word d//8, bits 4*(d%8)."""
    from sealkv.pack import pack_nibbles_to_int32
    return pack_nibbles_to_int32(nib)


def unpack_natural(w: torch.Tensor) -> torch.Tensor:
    from sealkv.pack import unpack_int32_to_nibbles
    return unpack_int32_to_nibbles(w)


def kmu_perm() -> torch.Tensor:
    """perm[n] = dim stored at nibble position n (word n//8, nibble n%8)."""
    perm = torch.empty(D, dtype=torch.int64)
    for wsel in range(4):
        for m in range(4):
            for s in range(4):
                dim = 32 * wsel + 16 * (m >> 1) + 4 * (m & 1) + s
                perm[32 * wsel + 8 * m + s] = dim
                perm[32 * wsel + 8 * m + s + 4] = dim + 8
    assert perm.sort().values.equal(torch.arange(D)), "kmu perm is not a permutation"
    return perm


_KPERM = kmu_perm()
_DEV_PERMS: dict = {}


def _on(perm: torch.Tensor, device) -> torch.Tensor:
    """Cached device copy of a CPU permutation. A new H2D copy is not allowed inside CUDA-graph
    capture."""
    key = (id(perm), str(device))
    t = _DEV_PERMS.get(key)
    if t is None:
        t = perm.to(device)
        _DEV_PERMS[key] = t
    return t


def pack_kmu(u: torch.Tensor) -> torch.Tensor:
    """Permuted nibble order for the K-mean mma B fragments (see module doc)."""
    return pack_natural(u[..., _on(_KPERM, u.device)])


def unpack_kmu(kmu: torch.Tensor) -> torch.Tensor:
    nib = unpack_natural(kmu)
    out = torch.empty_like(nib)
    out[..., _on(_KPERM, nib.device)] = nib
    return out


def vmu_perm() -> torch.Tensor:
    """perm[n] = dim stored at nibble position n (n = 4*h + i, h = halfword 0..31)."""
    perm = torch.empty(D, dtype=torch.int64)
    for gp in range(8):
        for q in range(4):
            h = 4 * gp + q
            base = 32 * q + 8 * (gp >> 1) + 4 * (gp & 1)
            for i in range(4):
                perm[4 * h + i] = base + i
    assert perm.sort().values.equal(torch.arange(D)), "vmu perm is not a permutation"
    return perm


_VPERM = vmu_perm()


def pack_vmu(u: torch.Tensor) -> torch.Tensor:
    """Permuted nibble order for the V-mean mma fragments."""
    return pack_natural(u[..., _on(_VPERM, u.device)])


def unpack_vmu(vmu: torch.Tensor) -> torch.Tensor:
    nib = unpack_natural(vmu)
    out = torch.empty_like(nib)
    out[..., _on(_VPERM, nib.device)] = nib
    return out


# --------------------------------------------------------------------------- seal / dequant
def seal_blocks(xblk: torch.Tensor, codebook_bf16: torch.Tensor):
    """Seal whole blocks. ``xblk [..., 16, 128]`` rotated.
    Returns dict: codes [...,16,16] int32, scale [...,16] bf16, u [...,128] uint8, mus [...] bf16,
    mu_hat [...,128] fp32."""
    u, mus, mu_hat = int4_block_mean(xblk)
    base = xblk.to(torch.float32) - mu_hat.unsqueeze(-2)
    codes, scale = _encode_residual(base, codebook_bf16)
    return dict(codes=codes, scale=scale, u=u, mus=mus, mu_hat=mu_hat)


def seal_tokens(x: torch.Tensor, mu_hat: torch.Tensor, codebook_bf16: torch.Tensor):
    """Seal individual tokens ``x [..., 128]`` given their block's ``mu_hat [..., 128]``
    (the per-step 1-token seal in the serving plugin)."""
    base = x.to(torch.float32) - mu_hat.to(torch.float32)
    return _encode_residual(base, codebook_bf16)


def dequant_tokens(codes: torch.Tensor, scale: torch.Tensor, mu_hat: torch.Tensor,
                   codebook_bf16: torch.Tensor) -> torch.Tensor:
    """Golden fp32 dequant ``cb[state] * scale + mu_hat`` for ``codes [...,16]``."""
    nib = unpack_natural(codes).to(torch.int64)                      # [...,128] symbols
    s1 = torch.roll(nib, -1, dims=-1)
    s2 = torch.roll(nib, -2, dims=-1)
    state = nib | (s1 << 4) | ((s2 & 3) << 8)
    cb = codebook_bf16.to(torch.float32).to(codes.device)
    val = cb[state] * scale.to(torch.float32).unsqueeze(-1)
    return val + mu_hat.to(torch.float32)


def pack_mus(kmus: torch.Tensor, vmus: torch.Tensor) -> torch.Tensor:
    """(kmus bf16 [...], vmus bf16 [...]) -> int32 [...] word = kmus | vmus << 16."""
    k = kmus.view(torch.int16).to(torch.int32) & 0xFFFF
    v = vmus.view(torch.int16).to(torch.int32)
    return (k | (v << 16)).contiguous()


def unpack_mus(mus: torch.Tensor):
    k = (mus & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    v = (mus >> 16).to(torch.int16).view(torch.bfloat16)
    return k, v


def dequant_blocks(codes, scale, u, mus, codebook_bf16):
    """codes [...,16,16], scale [...,16], u [...,128], mus [...] -> x_hat [...,16,128] fp32."""
    mu_hat = mean_from_int4(u, mus)
    return dequant_tokens(codes, scale, mu_hat.unsqueeze(-2).expand(*codes.shape[:-1], D),
                          codebook_bf16)


# ----------------------------------------------------------------- mean records
REC_U32 = 36             # kernel mean record: kmu[16] vmu[16] mus[1] pad[3] (144 B)


def pack_mean_records(u_k: torch.Tensor, u_v: torch.Tensor, kmus: torch.Tensor,
                      vmus: torch.Tensor) -> torch.Tensor:
    """Per sealed block: INT4 K/V means u_k,u_v uint8 [..., 128] and their bf16
    scales [...] -> the kernel's int32 [..., 36] record (layout:
    words 0-15 kmu in K-mma order, 16-31 vmu in V-mma order, 32 kmus|vmus<<16,
    33-35 zero)."""
    kmu = pack_kmu(u_k)
    vmu = pack_vmu(u_v)
    ms = pack_mus(kmus, vmus).unsqueeze(-1)
    pad = torch.zeros(ms.shape[:-1] + (3,), dtype=torch.int32, device=ms.device)
    return torch.cat([kmu, vmu, ms, pad], dim=-1).contiguous()


def unpack_mean_records(rec: torch.Tensor):
    """Inverse of pack_mean_records -> (u_k, u_v, kmus, vmus)."""
    assert rec.shape[-1] == REC_U32
    u_k = unpack_kmu(rec[..., 0:16].contiguous())
    u_v = unpack_vmu(rec[..., 16:32].contiguous())
    kmus, vmus = unpack_mus(rec[..., 32].contiguous())
    return u_k, u_v, kmus, vmus
