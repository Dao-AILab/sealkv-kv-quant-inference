"""KV-cache spec for the paged middle pool (the quantized part of the cache).

Per (token, head) the sealed middle costs 141 B with K4V4 (against 512 B for bf16). The bf16
sink and ring are not in this pool; the backend keeps them in per-slot side buffers.

The class adds no dataclass field, so ``FullAttentionSpec.merge()`` keeps the subclass type
and ``spec_manager_map[type(spec)]`` resolves.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from vllm.v1.kv_cache_interface import FullAttentionSpec

from sealkv.bits import SLOT_B as _SLOT_B_TABLE

# SEALKV_VBITS=2 (K4V2) halves the V code stream: 109 B/token/head for K+V (4.70x vs bf16).
# SEALKV_KBITS=2 does the same to the K stream (K2V2): 77 B/token/head (6.65x vs bf16).
VBITS = int(os.environ.get("SEALKV_VBITS", "4"))
KBITS = int(os.environ.get("SEALKV_KBITS", "4"))
assert VBITS in (2, 4), f"SEALKV_VBITS must be 2 or 4, got {VBITS}"
assert KBITS in (2, 4), f"SEALKV_KBITS must be 2 or 4, got {KBITS}"
assert not (KBITS == 2 and VBITS == 4), "K2V4 has no fused kernel; use KBITS=2 VBITS=2"
SLOT_B = _SLOT_B_TABLE[(KBITS, VBITS)]     # 141 (K4V4) | 109 (K4V2) | 77 (K2V2)

# The backend stores the KV in its own per-slot buffers (forward() never reads kv_cache), so
# vLLM's paged pool is only bookkeeping. SEALKV_POOL_BYTES_PER_TOK shrinks the declared page
# so the scheduler still admits the requests without allocating a second copy. Leave unset
# (= SLOT_B, the real coded size) when measuring pool capacity.
_DECL = int(os.environ.get("SEALKV_POOL_BYTES_PER_TOK", "0"))


@dataclass(frozen=True, kw_only=True)
class SealKVFullAttentionSpec(FullAttentionSpec):
    @property
    def real_page_size_bytes(self) -> int:
        return self.block_size * self.num_kv_heads * (_DECL or SLOT_B)
