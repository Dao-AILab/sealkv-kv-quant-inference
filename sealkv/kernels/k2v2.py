"""K2V2 fused decode loader: a rotated-basis bf16 sink[128] + ring[256] + a sealed middle
whose K and V residuals are both 2-bit trellis codes (8 int32 words/token each) on the same
L=10 codebook, with the same INT4 per-channel block mean as K4V4. The mechanism is shared
with K4V4 (``sealkv/csrc/k4v4_decode.cu``); the code widths and storage layouts differ
(``sealkv/csrc/k2v2_decode.cu``).

Kernel storage contract (``SM_alloc`` = allocated middle tokens, a multiple of 32;
``NBLK = SM_alloc / 16``):

======  =============================  ======  ===========================================
name    shape                          dtype   content
======  =============================  ======  ===========================================
kc      [B, Hkv, SM_alloc, 8]          int32   K residual codes, 2 bits/value (``sealkv.codec3`` NATURAL order)
vc      [B, Hkv, SM_alloc, 8]          int32   V residual codes, 2 bits/value (``sealkv.codec2`` order)
ks, vs  [B, Hkv, SM_alloc]             bf16    per-token residual scales (as K4V4)
mean    [B, Hkv, NBLK, 36]             int32   INT4 K/V block means (as K4V4, unchanged)
======  =============================  ======  ===========================================

Bytes per token per head for K+V: 32 + 32 + 2 + 2 + 144/16 = 77 (bf16: 512, a 6.65x ratio).
"""
from __future__ import annotations

import torch

from . import _build, _env

HEAD_TOK = 128
TAIL_TOK = 256
BLOCK = 16
KWORD = 8
VWORD = 8
# 2176 B stage slot. The default fits in shared memory together with the 128 KB codebook.
DEFAULT_CFG = (32, 2, 12)

_mod = None
_base_checked = False
_num_sms = None


def module():
    if torch.version.hip:
        from . import radeon
        return radeon
    global _mod, _base_checked
    _env.check_reduce_wide()
    if _mod is None:
        _mod = _build.load_extension(
            name="sealkv_k2v2_decode",
            sources=[_build.csrc_path("k2v2_decode.cu")],
            defs_env="SEALKV_K2V2_DEFS",
        )
    if not _base_checked:
        base = _mod.sealkv_base_ok()
        assert base == 1024, f"dynamic shared window starts at {base}, not 1024"
        _base_checked = True
    return _mod


def num_sms(device=None) -> int:
    global _num_sms
    if _num_sms is None:
        _num_sms = torch.cuda.get_device_properties(
            device if device is not None else torch.cuda.current_device()
        ).multi_processor_count
    return _num_sms


def num_warps(cfg=None) -> int:
    cfg = cfg or DEFAULT_CFG
    return num_sms() * cfg[2]


def alloc_workspace(B, Hkv, R, cfg=None, device=None):
    if torch.version.hip:
        from . import radeon
        return radeon.alloc_workspace(B, Hkv, R, device)
    W = num_warps(cfg)
    dev = device if device is not None else torch.cuda.current_device()
    op = torch.empty((2 * W, R, 128), dtype=torch.float32, device=dev)
    lse = torch.empty((2 * W, R), dtype=torch.float32, device=dev)
    ptab = torch.empty((B * Hkv * 4,), dtype=torch.int32, device=dev)
    return op, lse, ptab


def pack_sealkv_middle_k2v2(k_mid, v_mid, codebook):
    """Seals an already-ROTATED middle ``k_mid``/``v_mid`` ``[B, Hkv, SM, 128]`` bf16 (``SM``
    a multiple of 16) into the K2V2 kernel's contract tensors. Returns
    ``dict(kc, ks, vc, vs, mean)``."""
    from sealkv import codec, codec2, codec3
    B, Hkv, SM, D = k_mid.shape
    assert SM % BLOCK == 0 and D == 128
    nb = SM // BLOCK
    sk = codec3.seal_blocks_k2(k_mid.reshape(B, Hkv, nb, BLOCK, D), codebook)
    sv = codec2.seal_blocks_v2(v_mid.reshape(B, Hkv, nb, BLOCK, D), codebook)
    return dict(
        kc=sk["codes"].reshape(B, Hkv, SM, KWORD).contiguous(),
        ks=sk["scale"].reshape(B, Hkv, SM).to(torch.bfloat16).contiguous(),
        vc=sv["codes"].reshape(B, Hkv, SM, VWORD).contiguous(),
        vs=sv["scale"].reshape(B, Hkv, SM).to(torch.bfloat16).contiguous(),
        mean=codec.pack_mean_records(sk["u"], sv["u"], sk["mus"], sv["mus"]),
    )


def sealkv_k2v2_decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook,
                       sm_scale=None, balanced=True, out=None, cfg=None,
                       seqlen=None, seq_lens=None, op=None, lse=None, ptab=None,
                       slot_map=None):
    """Same signature and semantics as ``sealkv.kernels.k4v4.sealkv_decode``; the only
    difference is that BOTH ``kc`` and ``vc`` are ``[B, Hkv, SM_alloc, 8]`` (2-bit codes)."""
    if torch.version.hip:
        from . import radeon
        return radeon.decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook,
                             sm_scale, balanced, out, seqlen, seq_lens, op, lse, slot_map)
    B, Hq, D = q.shape
    _, Hkv, SM_alloc, NW = kc.shape
    assert NW == KWORD, f"K codes must be {KWORD} words/token, got {NW}"
    assert vc.shape[-1] == VWORD, f"V codes must be {VWORD} words/token, got {vc.shape[-1]}"
    G = Hq // Hkv
    assert G * Hkv == Hq and G <= 8, "SealKV kernel: G * qlen <= 8"
    if sm_scale is None:
        sm_scale = D ** -0.5
    if out is None:
        out = torch.empty_like(q)
    cfg = cfg or DEFAULT_CFG
    block_n, nstage, nwarp = cfg
    if balanced:
        if op is None or lse is None or ptab is None:
            op, lse, ptab = alloc_workspace(B, Hkv, G, cfg, q.device)
    else:
        op = lse = ptab = None
    module().sealkv_decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook, out,
                           op, lse, ptab, float(sm_scale), bool(balanced), True,
                           int(block_n), int(nstage), int(nwarp),
                           int(seqlen) if seqlen is not None else -1, seq_lens, slot_map)
    return out


# The vLLM backend calls `<module>.sealkv_decode(...)` regardless of the code width, so this
# loader exposes the same public names as k4v4.py and k4v2.py.
sealkv_decode = sealkv_k2v2_decode
pack_sealkv_middle = pack_sealkv_middle_k2v2
