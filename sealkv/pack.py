"""Nibble pack and unpack between the trellis encoder's uint8 symbols and the decode kernels'
int32 word layout.

  * A token's 128 dims are 128 4-bit symbols, packed little-endian into 16 uint32 words:
    symbol d is in word ``d // 8`` at bit ``(d % 8) * 4``.
  * The codebook index for dim d is a sliding window of 3 symbols wrapping mod 128:
    ``state[d] = symbol[d] | symbol[d+1] << 4 | (symbol[d+2] & 3) << 8``.

``pack_nibbles_to_int32`` converts ``[..., 128] uint8`` to ``[..., 16] int32``;
``unpack_int32_to_nibbles`` is its inverse.
"""
from __future__ import annotations

import torch

NIBBLES_PER_TOKEN = 128
WORDS_PER_TOKEN = 16        # NIBBLES_PER_TOKEN * 4 // 32
NIBBLES_PER_WORD = 8


def pack_nibbles_to_int32(nib: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 128] uint8`` low-nibble symbols to ``[..., 16] int32``.

    Only the low 4 bits of each input byte are used; the high nibble is masked off, so a
    caller may pass wider dtypes without pre-masking. The little-endian nibble order
    (``bit(4d) .. bit(4d+3) = symbol[d]``) is what the decode kernel loads via ``ldmatrix``.
    """
    assert nib.shape[-1] == NIBBLES_PER_TOKEN, (
        f"pack_nibbles_to_int32: expected last dim {NIBBLES_PER_TOKEN}, got {tuple(nib.shape)}")
    nib32 = nib.to(torch.int32) & 0xF
    nib32 = nib32.reshape(*nib.shape[:-1], WORDS_PER_TOKEN, NIBBLES_PER_WORD)
    shifts = torch.arange(NIBBLES_PER_WORD, device=nib.device, dtype=torch.int32) * 4
    packed = (nib32 << shifts).sum(dim=-1)
    packed = torch.where(packed >= (1 << 31), packed - (1 << 32), packed).to(torch.int32)
    return packed.contiguous()


def unpack_int32_to_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_nibbles_to_int32`. Returns ``[..., 128] uint8`` symbols in the
    same little-endian order. Sign-extends the int32 to int64 first so the top-bit nibble is
    preserved."""
    assert codes.shape[-1] == WORDS_PER_TOKEN, (
        f"unpack_int32_to_nibbles: expected last dim {WORDS_PER_TOKEN}, got {tuple(codes.shape)}")
    u = codes.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(NIBBLES_PER_WORD, device=codes.device, dtype=torch.int64) * 4
    nib = ((u.unsqueeze(-1) >> shifts) & 0xF).to(torch.uint8)
    return nib.reshape(*codes.shape[:-1], NIBBLES_PER_TOKEN).contiguous()
