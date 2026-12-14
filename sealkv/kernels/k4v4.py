"""K4V4 fused decode loader: a rotated-basis bf16 head[128] + tail[256] + a sealed middle
whose K and V residuals are both 4-bit trellis codes on the shared L=10 codebook, with one
online softmax over all three segments in a single kernel launch
(``sealkv/csrc/k4v4_decode.cu``). See ``sealkv/csrc/README.md`` for the mechanism.

Kernel storage contract for the middle (``SM_alloc`` = allocated middle tokens, a multiple of
32; ``NBLK = SM_alloc / 16``):

======  =============================  ======  ===========================================
name    shape                          dtype   content
======  =============================  ======  ===========================================
kc, vc  [B, Hkv, SM_alloc, 16]         int32   residual trellis codes, 4 bits/value
ks, vs  [B, Hkv, SM_alloc]             bf16    residual per-token scale
mean    [B, Hkv, NBLK, 36]             int32   ``sealkv.codec.pack_mean_records``: INT4 K
                                               mean (K-mma order), INT4 V mean (V-mma order),
                                               ``kmus | vmus << 16``, 3 zero words
======  =============================  ======  ===========================================

Everything the kernel sees is in the ROTATED basis; the caller rotates ``q`` and un-rotates
the output (``sealkv.rotation``).
"""
from __future__ import annotations

import torch

from . import _build, _env

HEAD_TOK = 128
TAIL_TOK = 256
BLOCK = 16
# 4224 B stage slot. 12 warps x 2 stages plus the 128 KB codebook fill the 227 KB shared-memory cap.
DEFAULT_CFG = (32, 2, 12)

_mod = None
_base_checked = False
_num_sms = None


def module():
    """Builds (once per process) and returns the compiled extension. Also runs
    ``check_reduce_wide()``, since this is the first point every code path that will launch
    the kernel passes through."""
    if torch.version.hip:
        from . import radeon
        return radeon
    global _mod, _base_checked
    _env.check_reduce_wide()
    if _mod is None:
        _mod = _build.load_extension(
            name="sealkv_k4v4_decode",
            sources=[_build.csrc_path("k4v4_decode.cu")],
            defs_env="SEALKV_K4V4_DEFS",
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
    """Warps in the balanced grid: one block of ``cfg[2]`` warps per SM."""
    cfg = cfg or DEFAULT_CFG
    return num_sms() * cfg[2]


def alloc_workspace(B, Hkv, R, cfg=None, device=None):
    """Piece buffers for balanced mode: two slots per warp of ``[R, 128]`` fp32 partial
    outputs plus ``[R]`` log2-domain running max/sum, and the per-``(b, h)`` piece-count
    table the merge kernel reads. Reusable across calls of the same or a smaller shape (for
    example under CUDA-graph capture); contents need no initialisation."""
    if torch.version.hip:
        from . import radeon
        return radeon.alloc_workspace(B, Hkv, R, device)
    W = num_warps(cfg)
    dev = device if device is not None else torch.cuda.current_device()
    op = torch.empty((2 * W, R, 128), dtype=torch.float32, device=dev)
    lse = torch.empty((2 * W, R), dtype=torch.float32, device=dev)
    ptab = torch.empty((B * Hkv * 4,), dtype=torch.int32, device=dev)
    return op, lse, ptab


def pack_sealkv_middle(k_mid, v_mid, codebook):
    """Seals an already-ROTATED middle ``k_mid``/``v_mid`` ``[B, Hkv, SM, 128]`` bf16 (``SM``
    a multiple of 16) into the kernel's contract tensors -- for tests and for building a store
    offline. Returns ``dict(kc, ks, vc, vs, mean)``."""
    from sealkv import codec
    B, Hkv, SM, D = k_mid.shape
    assert SM % BLOCK == 0 and D == 128
    out, u, mus = {}, {}, {}
    for role, x in (("k", k_mid), ("v", v_mid)):
        s = codec.seal_blocks(x.reshape(B, Hkv, SM // BLOCK, BLOCK, D), codebook)
        out[role + "c"] = s["codes"].reshape(B, Hkv, SM, 16).contiguous()
        out[role + "s"] = s["scale"].reshape(B, Hkv, SM).to(torch.bfloat16).contiguous()
        u[role], mus[role] = s["u"], s["mus"]
    out["mean"] = codec.pack_mean_records(u["k"], u["v"], mus["k"], mus["v"])
    return out


def sealkv_decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook,
                  sm_scale=None, balanced=True, out=None, cfg=None,
                  seqlen=None, seq_lens=None, op=None, lse=None, ptab=None,
                  slot_map=None):
    """``q`` ``[B, Hq, 128]`` bf16 (ROTATED); ``kh``/``vh`` ``[B, Hkv, 128, 128]``; ``kt``/
    ``vt`` ``[B, Hkv, 256, 128]`` bf16 (rotated); the middle tensors per the module docstring;
    ``codebook`` ``[1024]`` bf16. The output is in the rotated basis too (the caller applies
    ``sealkv.rotation.unrotate``).

    ``seqlen`` (a Python int, same for every row) or ``seq_lens`` (a per-row device int32
    tensor) give the TRUE length ``L`` of each sequence: the kernel's frame is
    ``[sink | ceil32(L)-384 sealed rows | ring, circular rows (n-128) & 255]``, masked past
    ``L`` so no token is attended to twice; ``L < 384`` makes the whole frame dense. When
    ``slot_map`` (a device int32 tensor of length ``B``) is given, batch row ``i`` reads its
    store from slot ``slot_map[i]`` of every store tensor (whose leading dimension is then the
    slot count, not ``B``), and ``seq_lens`` is indexed the same way (per slot, not per row).

    ``balanced=True`` (the default) spreads the
    flattened ``(b, h, stage)`` work evenly over one thread block per SM and merges the
    partial outputs with a second kernel (``SEALKV_REDUCE_WIDE`` picks between
    two merge kernels inside the C++ launcher); ``balanced=False`` is the direct
    one-warp-per-``(b, h)`` kernel (no workspace, no merge). ``op``/``lse``/``ptab`` are
    ``alloc_workspace()`` buffers, allocated here on demand when not given (a captured CUDA
    graph should pass persistent ones instead, so the graph's buffer addresses stay fixed).
    """
    if torch.version.hip:
        from . import radeon
        return radeon.decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook,
                             sm_scale, balanced, out, seqlen, seq_lens, op, lse, slot_map)
    B, Hq, D = q.shape
    _, Hkv, SM_alloc, NW = kc.shape
    assert NW * 8 == D == 128
    G = Hq // Hkv
    assert G * Hkv == Hq
    assert G <= 8, "SealKV kernel: G * qlen <= 8"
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

    module().sealkv_decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean,
                           codebook, out, op, lse, ptab, float(sm_scale),
                           bool(balanced), True, int(block_n), int(nstage),
                           int(nwarp), int(seqlen) if seqlen is not None else -1,
                           seq_lens, slot_map)
    return out
