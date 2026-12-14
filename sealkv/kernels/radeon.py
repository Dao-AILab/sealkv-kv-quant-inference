"""gfx1201 split-sequence decode over SealKV's packed store."""
import torch
import triton
import triton.language as tl


SPLITS = 16


def alloc_workspace(batch, kv_heads, group, device):
    device = torch.cuda.current_device() if device is None else device
    heads = kv_heads * group
    from . import native_hip
    splits = (256 if batch == 1 else 128) if native_hip.enabled() else SPLITS
    partial = torch.empty((batch, heads, splits, 128), dtype=torch.float32, device=device)
    lse = torch.empty((batch, heads, splits), dtype=torch.float32, device=device)
    return partial, lse, None


@triton.jit
def _byte_position(byte, PERMUTED: tl.constexpr):
    if PERMUTED:
        return (byte & 16) + 2 * (byte & 7) + ((byte >> 3) & 1)
    return byte


@triton.jit
def _dequant(codes, scales, mean, cb, row, d, BITS: tl.constexpr, VALUE: tl.constexpr):
    # Every window fits two adjacent logical bytes for both supported widths.
    bit = d * BITS
    byte = bit // 8
    b0 = _byte_position(byte, VALUE and BITS == 2)
    b1 = _byte_position((byte + 1) % (16 * BITS), VALUE and BITS == 2)
    word = codes + row[:, None] * (4 * BITS)
    lo = (tl.load(word + b0[None, :] // 4).to(tl.uint32) >> ((b0 % 4) * 8)[None, :]) & 255
    hi = (tl.load(word + b1[None, :] // 4).to(tl.uint32) >> ((b1 % 4) * 8)[None, :]) & 255
    idx = ((lo | (hi << 8)) >> (bit % 8)[None, :]) & 1023
    residual = tl.load(cb + idx).to(tl.float32) * tl.load(scales + row)[:, None]
    # Inverse nibble orders from codec.kmu_perm() and codec.vmu_perm().
    if VALUE:
        pos = (d % 32 // 4) * 16 + (d // 32) * 4 + d % 4
        start = 16
    else:
        pos = (d & ~15) + ((d & 4) << 1) + ((d & 8) >> 1) + (d & 3)
        start = 0
    record = mean + (row // 16) * 36
    packed = tl.load(record[:, None] + start + pos[None, :] // 8).to(tl.uint32)
    u = ((packed >> ((pos % 8) * 4)[None, :]) & 15).to(tl.int32)
    mus = tl.load(record + 32).to(tl.uint32)
    if VALUE:
        mus = mus >> 16
    scale = mus.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return residual + (u - 8) * scale[:, None]


@triton.jit
def _attention(Q, KH, VH, KC, KS, VC, VS, KT, VT, Mean, CB, Length, Slots,
               Partial, LSE, Out, factor, default_length,
               HQ: tl.constexpr, HK: tl.constexpr, SM: tl.constexpr,
               KB: tl.constexpr, VB: tl.constexpr, SPLIT: tl.constexpr,
               HAS_LENGTH: tl.constexpr, HAS_SLOTS: tl.constexpr, TILE: tl.constexpr):
    b, h, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(Slots + b) if HAS_SLOTS else b
    length = tl.load(Length + slot) if HAS_LENGTH else default_length
    head = slot.to(tl.int64) * HK + h // (HQ // HK)
    middle_end = tl.maximum(128, tl.cdiv(length, 32) * 32 - 256)
    tiles = tl.cdiv(length, TILE)
    first = tiles * part // SPLIT
    last = tiles * (part + 1) // SPLIT
    d = tl.arange(0, 128)
    q = tl.load(Q + (b * HQ + h) * 128 + d).to(tl.float32)
    maximum = -float("inf")
    total = 0.
    accum = tl.full((128,), 0, tl.float32)
    for tile in range(first, last):
        start = tile * TILE
        t = start + tl.arange(0, TILE)
        # Padding may contain NaN or Inf even when its softmax weight is zero.
        valid = t < length
        if start < 128:
            addr = ((head * 128 + t[:, None]) * 128 + d[None, :])
            k = tl.load(KH + addr, mask=valid[:, None], other=0.).to(tl.float32)
            v = tl.load(VH + addr, mask=valid[:, None], other=0.).to(tl.float32)
        elif start < middle_end:
            row = head * SM + t - 128
            k = _dequant(KC, KS, Mean, CB, row, d, KB, False)
            v = _dequant(VC, VS, Mean, CB, row, d, VB, True)
        else:
            addr = ((head * 256 + ((t - 128) % 256)[:, None]) * 128 + d[None, :])
            k = tl.load(KT + addr, mask=valid[:, None], other=0.).to(tl.float32)
            v = tl.load(VT + addr, mask=valid[:, None], other=0.).to(tl.float32)
        scores = tl.where(valid, tl.sum(k * q[None, :], 1) * factor, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 0))
        alpha = tl.exp(maximum - new_max)
        weights = tl.exp(scores - new_max)
        accum = accum * alpha + tl.sum(v * weights[:, None], 0)
        total = total * alpha + tl.sum(weights, 0)
        maximum = new_max
    result = accum / tl.where(total > 0, total, 1.)
    if SPLIT == 1:
        tl.store(Out + (b * HQ + h) * 128 + d, result)
    else:
        offset = (b * HQ + h) * SPLIT + part
        tl.store(Partial + offset * 128 + d, result)
        tl.store(LSE + offset, maximum + tl.log(total))


@triton.jit
def _merge(Partial, LSE, Out, SPLIT: tl.constexpr):
    h = tl.program_id(0)
    s = tl.arange(0, SPLIT)
    d = tl.arange(0, 128)
    logs = tl.load(LSE + h * SPLIT + s)
    top = tl.max(logs, 0)
    weights = tl.exp(logs - tl.where(top == -float("inf"), 0., top))
    partial = tl.load(Partial + (h * SPLIT + s[:, None]) * 128 + d[None, :])
    denom = tl.sum(weights, 0)
    tl.store(Out + h * 128 + d, tl.sum(partial * weights[:, None], 0) / tl.where(denom > 0, denom, 1.))


def decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook, sm_scale, balanced,
           out, seqlen, seq_lens, op, lse, slot_map, merge=True):
    if not torch.version.hip or not q.is_cuda:
        raise ValueError("Radeon SealKV decode requires a ROCm tensor")
    if torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("Radeon SealKV decode requires a gfx1201 device")
    batch, heads, dim = q.shape
    slots, hk, sm, kw = kc.shape
    vw = vc.shape[-1]
    if dim != 128 or hk < 1 or heads % hk or not 1 <= heads // hk <= 8 or (kw, vw) not in {(16, 16), (16, 8), (8, 8)}:
        raise ValueError("Unsupported Radeon SealKV head shape or width")
    if out is None:
        out = torch.empty_like(q)

    def check(t, shape, dtype):
        if t.shape != shape or t.dtype != dtype or t.device != q.device or not t.is_contiguous():
            raise ValueError(f"Expected contiguous {dtype} {shape} on {q.device}, got {t.shape} {t.dtype}")

    for t in (q, out):
        check(t, (batch, heads, 128), torch.bfloat16)
    for t in (kh, vh):
        check(t, (slots, hk, 128, 128), torch.bfloat16)
    for t in (kt, vt):
        check(t, (slots, hk, 256, 128), torch.bfloat16)
    for t in (ks, vs):
        check(t, (slots, hk, sm), torch.bfloat16)
    check(kc, (slots, hk, sm, kw), torch.int32)
    check(vc, (slots, hk, sm, vw), torch.int32)
    check(mean, (slots, hk, sm // 16, 36), torch.int32)
    check(codebook, (1024,), torch.bfloat16)
    length = sm + 384 if seqlen is None else seqlen
    if sm % 32 or not 0 <= length <= sm + 384 or (slot_map is None and slots < batch):
        raise ValueError("Invalid SealKV frame capacity")
    if seq_lens is not None:
        check(seq_lens[:slots], (slots,), torch.int32)
    if slot_map is not None:
        check(slot_map[:batch], (batch,), torch.int32)
        if seq_lens is None:
            raise ValueError("slot_map requires per-slot lengths")
    from . import native_hip
    split = SPLITS if balanced else 1
    if balanced:
        if op is None or lse is None:
            op, lse, _ = alloc_workspace(batch, hk, heads // hk, q.device)
        if native_hip.enabled():
            split = op.shape[2]
            if split not in (2, 4, 8, 16, 32, 64, 128, 256):
                raise ValueError("Unsupported native decode split count")
        check(op[:batch], (batch, heads, split, 128), torch.float32)
        check(lse[:batch], (batch, heads, split), torch.float32)
    if native_hip.enabled():
        native_hip.launch("decode", [q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook,
                                     seq_lens, slot_map, op, lse, out],
                          [batch, heads, hk, sm, length, split, kw // 4, vw // 4, merge,
                           native_hip.backend() == "hip-direct" or heads // hk != 4],
                          dim ** -.5 if sm_scale is None else sm_scale)
        return out
    with torch.cuda.device(q.device):
        _attention[(batch, heads, split)](
            q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook, seq_lens, slot_map,
            op, lse, out, dim ** -.5 if sm_scale is None else sm_scale, length, heads, hk,
            sm, kw // 4, vw // 4, split, seq_lens is not None, slot_map is not None, 16)
        if balanced and merge:
            _merge[(batch * heads,)](op, lse, out, split)
    return out


def sealkv_decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook, out, op, lse,
                  ptab, sm_scale, balanced, reduce, block_n, nstage, nwarp, seqlen,
                  seq_lens, slot_map):
    """Launch ABI shared by the low-level kernel benchmark drivers."""
    return decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, codebook, sm_scale,
                  balanced, out, None if seqlen < 0 else seqlen, seq_lens, op, lse,
                  slot_map, merge=reduce)
