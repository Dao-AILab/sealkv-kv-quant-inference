"""Fused per-step block-mean seal for the serving plugin (one Triton launch per step).

One program per (layer, sequence, kv-head). It reads the 16 ring rows of the block being
sealed for K and for V, computes the INT4 block means, writes the packed 36-word mean record
into ``mid_mean``, and emits the fp32 residual of the one token being sealed for K and V.

The results match ``sealkv.codec.int4_block_mean`` bit for bit: prefill seals whole blocks
through the torch path, and the decode sealer rewrites some of those rows.
"""
from __future__ import annotations

import torch
from sealkv.kernels import native_hip
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sealkv import codec

D = 128
TAIL = 256
BLOCK = 16
HEAD = 128
REC = codec.REC_U32          # 36 int32 words per (block, head)
# fl32(1/7) exactly as torch's div-by-scalar kernel forms it (opmath 1.0f / 7.0f); the
# Python float below is that fp32 value, so the launcher's double->fp32 cast is exact
INV_LEVELS = float(torch.tensor(1.0, dtype=torch.float32) / codec.MEAN_LEVELS)


@triton.jit
def _block_mean(ptr, rowbase, blk0, d, D: tl.constexpr, TAIL: tl.constexpr):
    """fp32 mean of ring rows blk0..blk0+15 (mod TAIL), fixed pairwise tree
    ((0+1)+(2+3))+... = codec.block_mean_f32, x 1/16 (exact)."""
    r0 = tl.load(ptr + (rowbase + (blk0 + 0) % TAIL) * D + d).to(tl.float32)
    r1 = tl.load(ptr + (rowbase + (blk0 + 1) % TAIL) * D + d).to(tl.float32)
    r2 = tl.load(ptr + (rowbase + (blk0 + 2) % TAIL) * D + d).to(tl.float32)
    r3 = tl.load(ptr + (rowbase + (blk0 + 3) % TAIL) * D + d).to(tl.float32)
    r4 = tl.load(ptr + (rowbase + (blk0 + 4) % TAIL) * D + d).to(tl.float32)
    r5 = tl.load(ptr + (rowbase + (blk0 + 5) % TAIL) * D + d).to(tl.float32)
    r6 = tl.load(ptr + (rowbase + (blk0 + 6) % TAIL) * D + d).to(tl.float32)
    r7 = tl.load(ptr + (rowbase + (blk0 + 7) % TAIL) * D + d).to(tl.float32)
    r8 = tl.load(ptr + (rowbase + (blk0 + 8) % TAIL) * D + d).to(tl.float32)
    r9 = tl.load(ptr + (rowbase + (blk0 + 9) % TAIL) * D + d).to(tl.float32)
    r10 = tl.load(ptr + (rowbase + (blk0 + 10) % TAIL) * D + d).to(tl.float32)
    r11 = tl.load(ptr + (rowbase + (blk0 + 11) % TAIL) * D + d).to(tl.float32)
    r12 = tl.load(ptr + (rowbase + (blk0 + 12) % TAIL) * D + d).to(tl.float32)
    r13 = tl.load(ptr + (rowbase + (blk0 + 13) % TAIL) * D + d).to(tl.float32)
    r14 = tl.load(ptr + (rowbase + (blk0 + 14) % TAIL) * D + d).to(tl.float32)
    r15 = tl.load(ptr + (rowbase + (blk0 + 15) % TAIL) * D + d).to(tl.float32)
    a0 = r0 + r1
    a1 = r2 + r3
    a2 = r4 + r5
    a3 = r6 + r7
    a4 = r8 + r9
    a5 = r10 + r11
    a6 = r12 + r13
    a7 = r14 + r15
    b0 = a0 + a1
    b1 = a2 + a3
    b2 = a4 + a5
    b3 = a6 + a7
    c0 = b0 + b1
    c1 = b2 + b3
    return (c0 + c1) * 0.0625


@triton.jit
def _int4_mean(mu, inv_levels):
    """codec.int4_block_mean on one fp32 mean vector -> (u int32 [D], mus bf16 scalar,
    mu_hat fp32 [D]).  torch's tensor/PYTHON-scalar division is a reciprocal multiply
    (a * fl32(1/b)), its tensor/tensor division is IEEE (div_rn); rint == torch.round."""
    amax = tl.max(tl.abs(mu), axis=0)
    mus = (amax * inv_levels).to(tl.bfloat16)
    musf = mus.to(tl.float32)
    q = tl.div_rn(mu, tl.maximum(musf, 1e-30))
    u = tl.minimum(tl.maximum(libdevice.rint(q) + 8.0, 0.0), 15.0).to(tl.int32)
    mu_hat = musf * (u.to(tl.float32) - 8.0)
    return u, mus, mu_hat


@triton.jit
def _pack16(u, invpos, w, NW: tl.constexpr):
    """u int32 [D] nibbles -> [NW] int32 words; nibble of dim d goes to word invpos[d]//8,
    bits 4*(invpos[d]%8)  (== hybrid.pack.pack_nibbles_to_int32(u[perm]))."""
    sh = (u << (4 * (invpos % 8)))                                # [D]
    hit = (invpos // 8)[None, :] == w[:, None]                    # [NW, D]
    return tl.sum(tl.where(hit, sh[None, :], 0), axis=1)          # [NW]


@triton.jit(do_not_specialize=["N", "NKH", "MAXN", "NBLK", "NL", "SM"],
            do_not_specialize_on_alignment=["slot_ptr"])
def _seal_mean(rk_ptr, rv_ptr, L_ptr, slot_ptr, rec_ptr, res_ptr, kinv_ptr, vinv_ptr,
               N, NKH, MAXN, NBLK, NL, SM, inv_levels,
               D: tl.constexpr, TAIL: tl.constexpr, BLOCK: tl.constexpr,
               REC: tl.constexpr, HEAD: tl.constexpr):
    """One program per (layer li, batch row n, head h). The row to seal is r = L[slot] - 354,
    which is 31 tokens ahead of the ring's trailing edge, so its whole block is still in the
    ring. If r < 0 or r >= SM, the work still runs (it must be capture-safe) but writes to the
    trash row SM-1 / trash block NBLK-1, which is never read back."""
    pid = tl.program_id(0)                    # (li, n, h) flattened
    h = pid % NKH
    t = pid // NKH
    n = t % N
    li = (t // N).to(tl.int64)               # int64: [nL, slots, ...] offsets pass 2**31
    slot = tl.load(slot_ptr + n)
    Lv = tl.load(L_ptr + slot)
    r = Lv - (HEAD + TAIL - 31 + 1) + 0        # L - 354
    trash = (r < 0) | (r >= SM)
    rc = tl.where(trash, SM - 1, r)            # clamped row for the residual/codes
    rb = tl.where(trash, NBLK - 1, r // BLOCK) # clamped block for the record
    r0 = tl.maximum(r, 0)
    tok = r0 & (BLOCK - 1)
    blk0 = r0 - tok                            # first middle row of the block; token 128 + blk0
    d = tl.arange(0, D)
    w = tl.arange(0, 16)
    rowbase = ((li * MAXN + slot) * NKH + h) * TAIL
    # ring row of middle row m (token 128 + m) = (128 + m - 128) & 255 = m & 255
    kinv = tl.load(kinv_ptr + d)
    vinv = tl.load(vinv_ptr + d)
    rec = rec_ptr + (((li * MAXN + slot) * NKH + h) * NBLK + rb) * REC
    resk = res_ptr + (((0 * NL + li) * N + n) * NKH + h) * D
    resv = res_ptr + (((1 * NL + li) * N + n) * NKH + h) * D
    # ---- K
    mu = _block_mean(rk_ptr, rowbase, blk0, d, D, TAIL)
    u, mus_k, mu_hat = _int4_mean(mu, inv_levels)
    x = tl.load(rk_ptr + (rowbase + ((blk0 + tok) % TAIL)) * D + d).to(tl.float32)
    tl.store(resk + d, x - mu_hat)
    tl.store(rec + w, _pack16(u, kinv, w, 16))
    # ---- V
    mu = _block_mean(rv_ptr, rowbase, blk0, d, D, TAIL)
    u, mus_v, mu_hat = _int4_mean(mu, inv_levels)
    x = tl.load(rv_ptr + (rowbase + ((blk0 + tok) % TAIL)) * D + d).to(tl.float32)
    tl.store(resv + d, x - mu_hat)
    tl.store(rec + 16 + w, _pack16(u, vinv, w, 16))
    # ---- scales word + zero pad
    mk = mus_k.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    mv = mus_v.to(tl.int16, bitcast=True).to(tl.int32)
    tl.store(rec + 32, mk | (mv << 16))
    tl.store(rec + 33 + tl.arange(0, 4), tl.zeros([4], tl.int32), mask=tl.arange(0, 4) < 3)


_INV = {}


def inverse_perms(dev):
    """invpos[d] = nibble position of dim d in the K-mma / V-mma record orders (int32,
    cached per device; the plugin runs this under CUDA-graph capture)."""
    key = str(dev)
    if key not in _INV:
        kp, vp = codec.kmu_perm(), codec.vmu_perm()
        kinv = torch.empty(D, dtype=torch.int64); kinv[kp] = torch.arange(D)
        vinv = torch.empty(D, dtype=torch.int64); vinv[vp] = torch.arange(D)
        _INV[key] = (kinv.to(torch.int32).to(dev), vinv.to(torch.int32).to(dev))
    return _INV[key]


def seal_rows(L, slots, N, SM):
    """Middle row each batch row seals into this step: L[slot]-354, or the trash row SM-1
    when that is out of range. Returns int64 [N]."""
    r = L[slots[:N]].long() - (HEAD + TAIL - 31 + 1)
    return torch.where((r < 0) | (r >= SM), torch.full_like(r, SM - 1), r)


def seal_mean(ring_k, ring_v, L, mid_mean, res, slots, N):
    """ring_k/ring_v [nL, nslot, nkh, 256, D] bf16 (rotated, token pos at row (pos-128)%256),
    L [nslot] int32 (true lengths, already bumped for this step), slots [>=N] int32 (batch
    row -> slot), mid_mean [nL, nslot, nkh, NBLK, 36] int32 (records written in place),
    res [2, nL, N, nkh, D] fp32 (out: K and V token residuals). Returns res."""
    nL, nslot, nkh, tail, d = ring_k.shape
    assert tail == TAIL and d == D and ring_k.is_contiguous() and ring_v.is_contiguous()
    assert mid_mean.shape[:3] == (nL, nslot, nkh) and mid_mean.shape[-1] == REC
    assert mid_mean.is_contiguous() and L.dtype == torch.int32 and L.is_contiguous()
    assert slots.dtype == torch.int32 and slots.numel() >= N
    assert res.shape == (2, nL, N, nkh, D) and res.dtype == torch.float32 and res.is_contiguous()
    if N == 0:
        return res
    NBLK = mid_mean.shape[3]
    if native_hip.enabled():
        native_hip.launch("seal", [ring_k, ring_v, L, slots, mid_mean, res, None, None, None],
                          [N, nkh, nslot, NBLK, 1, 0, nL, TAIL * D, TAIL * D])
        return res
    kinv, vinv = inverse_perms(ring_k.device)
    _seal_mean[(nL * N * nkh,)](
        ring_k, ring_v, L, slots, mid_mean, res, kinv, vinv,
        N, nkh, nslot, NBLK, nL, NBLK * BLOCK, INV_LEVELS,
        D=D, TAIL=TAIL, BLOCK=BLOCK, REC=REC, HEAD=128, num_warps=1)
    return res
