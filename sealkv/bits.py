"""Bit and byte accounting for the sealed KV codec.

Each sealed block stores, per role (K or V) and token, a residual trellis code at ``b``
bits/value and a bf16 scale (16 bits) shared by the token's ``D`` channels. Once per 16-token
block, the INT4 channel means of both roles are stored as a "mean record": ``beta_mu``
bits/channel plus a per-block bf16 scale, amortized over the block's ``B`` tokens. The record
is padded to whole 32-bit words, which costs ``pi`` extra bits/channel/role.
"""
from __future__ import annotations

D = 128            # head dim
BLOCK = 16          # tokens per sealed block


def rate_bits(b: float, D: int = 128, B: int = 16, beta_mu: float = 4.0,
             pi: float = 0.375) -> float:
    """Bits/value for one role coded at ``b`` residual bits/value, with INT4 block means
    (``beta_mu`` bits/channel). Scales and mean records are amortized as described above.

    ``rate_bits(4) == 4.40625`` (K4/V4: 4 + 16/128 + (4 + 16/128 + 0.375)/16). ``b=3`` gives
    3.40625 and ``b=2`` gives 2.40625.
    """
    scale_bits_per_value = 16.0 / D
    code_rate = b + scale_bits_per_value
    mean_rate = beta_mu + scale_bits_per_value
    return code_rate + (mean_rate + pi) / B


# Bytes/token/head: K4V4 141, K4V2 and K3V3 109, K2V2 77.
SLOT_B = {(4, 4): 141, (4, 2): 109, (2, 2): 77}
BF16_BYTES = 512    # 2 roles * 2 bytes * D=128 dims: uncompressed BF16 KV, bytes/token/head


def bytes_per_token_head(kbits: int, vbits: int, D: int = 128, B: int = 16) -> int:
    """Stored bytes/token/head for a codec with ``kbits``/``vbits`` residual code bits/value:
    code bytes for both roles + 2 B bf16 scale/role + the block's mean record share
    (144 B / 16 tokens = 9 B/token)."""
    code_bytes = D * kbits // 8 + D * vbits // 8
    scale_bytes = 2 * 2                      # 2 roles, 2 bytes (bf16) each
    mean_share = 144 // B                    # 144 B mean record per block (kmu, vmu, mus, pad)
    return code_bytes + scale_bytes + mean_share


def ceil32(n: int) -> int:
    return 32 * -(-n // 32)


def per_slot_bytes(max_model_len: int, kbits: int, vbits: int, n_layers: int,
                   n_kv_heads: int, D: int = 128) -> int:
    """Bytes for one serving slot (one sequence's whole KV cache) across all layers and KV
    heads: ``SM`` live and ring rows of codes, scales and mean records, plus a fixed 384-token
    dense BF16 prefix and tail."""
    SM = max(32, ceil32(max_model_len - 384)) + 32
    kw, vw = D * kbits // 32, D * vbits // 32
    return n_layers * n_kv_heads * (
        SM * (kw + vw) * 4 + 2 * 2 * SM + (SM // 16) * 36 * 4 + 2 * 2 * 384 * D)
