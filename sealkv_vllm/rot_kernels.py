"""Fused RHT rotation kernels for the SealKV serving plugin (Triton).

The rotation is x @ H with H = Hadamard(128) . diag(signs) / sqrt(128) (sealkv.rotation).
Every entry of sqrt(128) H is exactly +-1, so the product is computed on tensor cores as
    y = (x_bf16 @ sign(H)_bf16) * fl32(1/sqrt(128))
with fp32 accumulation: every product x_d * (+-1) is exact, the only rounding is the fp32
accumulation and the final scale. That is a DIFFERENT fp32 summation order from cuBLAS's
`x.float() @ H` reference, so bf16 outputs are not bitwise identical to it (about 1.5e-4 of
the elements differ by one bf16 ulp). The kernel is closer to the exact rotation (fp32
relative error 2.6e-8 vs 2.0e-7). The plugin uses this one kernel for every rotation, so
its stores are self-consistent.

`rot_qkv` rotates q, and rotates k and v into the ring and sink buffers, in one launch.
`rot_rows` un-rotates straight into vLLM's output tensor.
"""
import math

import torch
from sealkv.kernels import native_hip
import triton
import triton.language as tl

D = 128
M = 16                       # rows per program: one mma tile height, 16 x 128 bf16 = 4 KB
TAIL = 256
HEAD = 128
SCALE = 1.0 / math.sqrt(D)   # fp32-rounded at launch (Python float -> fp32 arg)


@triton.jit(do_not_specialize=["R", "HH", "sx0", "sx1", "sy0", "sy1"])
def _rot_rows(x_ptr, sx0, sx1, y_ptr, sy0, sy1, h_ptr, scale, R, HH,
              M: tl.constexpr, D: tl.constexpr):
    """y[n, h, :] = (x[n, h, :] @ Hs) * scale for rows r = n*HH + h < R (bf16 in/out).
    x/y are addressed n*s0 + h*s1 + d, so [N, HH, D] views with any leading strides."""
    pid = tl.program_id(0)
    r = pid * M + tl.arange(0, M)
    rm = r < R
    n = r // HH
    h = r - n * HH
    d = tl.arange(0, D)
    xo = (n * sx0 + h * sx1)[:, None] + d[None, :]
    x = tl.load(x_ptr + xo, mask=rm[:, None], other=0.0)
    hs = tl.load(h_ptr + d[:, None] * D + d[None, :])
    y = tl.dot(x, hs) * scale
    yo = (n * sy0 + h * sy1)[:, None] + d[None, :]
    tl.store(y_ptr + yo, y.to(tl.bfloat16), mask=rm[:, None])


@triton.jit(do_not_specialize=["RQ", "RKV", "HQ", "NKH", "sq0", "sq1", "sk0", "sk1",
                               "sv0", "sv1", "NQP"],
            # L / slots are sliced or gathered per step (4 B granularity): without this an
            # unaligned view would JIT a second alignment variant mid-serving
            do_not_specialize_on_alignment=["L_ptr", "slot_ptr"])
def _rot_qkv(q_ptr, sq0, sq1, qr_ptr, k_ptr, sk0, sk1, v_ptr, sv0, sv1, rk_ptr, rv_ptr,
             hk_ptr, hv_ptr, L_ptr, slot_ptr, h_ptr, scale, RQ, RKV, HQ, NKH, NQP,
             M: tl.constexpr, D: tl.constexpr, TAIL: tl.constexpr, HEAD: tl.constexpr):
    """Programs [0, NQP): rows of q -> qr (contiguous [RQ, D]). Programs >= NQP: rows of k
    then v (RKV rows each, row r = n*NKH + h) -> rotated into STORE slot slot_ptr[n]:
    the new token has position p = L[slot]-1; it goes to ring row (p-128) & 255 (the
    circular ring: token pos lives at row (pos-128) % 256) and, while p < 128, ALSO to
    sink row p (the sink holds tokens [0,128); short prompts fill it during decode).
    rk/rv: [nslot, NKH, TAIL, D]; hk/hv: [nslot, NKH, HEAD, D]; L: [nslot]."""
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    hs = tl.load(h_ptr + d[:, None] * D + d[None, :])          # sign(H) bf16, exact +-1
    if pid < NQP:
        r = pid * M + tl.arange(0, M)
        rm = r < RQ
        n = r // HQ
        h = r - n * HQ
        x = tl.load(q_ptr + (n * sq0 + h * sq1)[:, None] + d[None, :], mask=rm[:, None], other=0.0)
        y = (tl.dot(x, hs) * scale).to(tl.bfloat16)
        tl.store(qr_ptr + r[:, None] * D + d[None, :], y, mask=rm[:, None])
    else:
        p2 = pid - NQP
        nprog = tl.cdiv(RKV, M)
        is_v = p2 >= nprog
        p = p2 - nprog * is_v.to(tl.int32)
        r = p * M + tl.arange(0, M)
        rm = r < RKV
        n = r // NKH
        h = r - n * NKH
        slot = tl.load(slot_ptr + n, mask=rm, other=0)
        Ln = tl.load(L_ptr + slot, mask=rm, other=1)
        pos = Ln - 1
        ring_row = (pos - HEAD) & (TAIL - 1)     # two's complement & == mod, also for pos < 128
        dst = ((slot * NKH + h) * TAIL + ring_row) * D
        hdst = ((slot * NKH + h) * HEAD + pos) * D
        in_sink = rm & (pos < HEAD) & (pos >= 0)
        if is_v:
            x = tl.load(v_ptr + (n * sv0 + h * sv1)[:, None] + d[None, :], mask=rm[:, None], other=0.0)
            y = (tl.dot(x, hs) * scale).to(tl.bfloat16)
            tl.store(rv_ptr + dst[:, None] + d[None, :], y, mask=rm[:, None])
            tl.store(hv_ptr + hdst[:, None] + d[None, :], y, mask=in_sink[:, None])
        else:
            x = tl.load(k_ptr + (n * sk0 + h * sk1)[:, None] + d[None, :], mask=rm[:, None], other=0.0)
            y = (tl.dot(x, hs) * scale).to(tl.bfloat16)
            tl.store(rk_ptr + dst[:, None] + d[None, :], y, mask=rm[:, None])
            tl.store(hk_ptr + hdst[:, None] + d[None, :], y, mask=in_sink[:, None])


@triton.jit(do_not_specialize=["N", "DUMMY"], do_not_specialize_on_alignment=["slot_ptr"])
def _bump_L(L_ptr, slot_ptr, N, DUMMY, B: tl.constexpr):
    """L[slot[n]] += 1 for the N rows of a decode batch (slots are unique except the
    DUMMY slot of padded rows, which is reset to 0 so the kernel skips it)."""
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < N
    slot = tl.load(slot_ptr + i, mask=m, other=0)
    live = m & (slot != DUMMY)
    Ln = tl.load(L_ptr + slot, mask=live, other=0)
    tl.store(L_ptr + slot, Ln + 1, mask=live)
    tl.store(L_ptr + slot, tl.zeros([B], tl.int32), mask=m & (slot == DUMMY))


_SIGNS = {}


def sign_matrices(dev):
    """(sign(H), sign(H_inv)) bf16 [128,128] on dev, from sealkv.rotation.matrices."""
    key = str(dev)
    s = _SIGNS.get(key)
    if s is None:
        from sealkv import rotation
        H, Hi = rotation.matrices(dev)
        for Mx in (H, Hi):
            assert ((Mx.abs() * math.sqrt(D)) - 1).abs().max().item() < 1e-5, \
                "rotation matrix is not +-1/sqrt(128): the sign trick does not apply"
        s = (torch.sign(H).to(torch.bfloat16).contiguous(),
             torch.sign(Hi).to(torch.bfloat16).contiguous())
        _SIGNS[key] = s
    return s


def _rows3(x):
    """[N, HH, D] bf16 view (last dim contiguous) -> (N, HH, s0, s1)."""
    assert x.dim() == 3 and x.shape[-1] == D and x.stride(-1) == 1 and \
        x.dtype == torch.bfloat16, (tuple(x.shape), x.stride(), x.dtype)
    return x.shape[0], x.shape[1], x.stride(0), x.stride(1)


def rot_rows(x, y, inverse=False):
    """y = rotate(x) (or un-rotate), x/y bf16 [N, HH, 128] views, last dim contiguous."""
    N, HH, sx0, sx1 = _rows3(x)
    Ny, HHy, sy0, sy1 = _rows3(y)
    assert (N, HH) == (Ny, HHy)
    R = N * HH
    if R == 0:
        return y
    hs = sign_matrices(x.device)[1 if inverse else 0]
    if native_hip.enabled():
        native_hip.launch("rotation", [x, None, None, hs, y, None, None, None, None, None, None],
                          [N, HH, 0, sx0, sx1, 0, 0, 0, 0, sy0, sy1])
        return y
    _rot_rows[(triton.cdiv(R, M),)](x, sx0, sx1, y, sy0, sy1, hs, SCALE, R, HH,
                                    M=M, D=D, num_warps=4)
    return y


def rot_qkv(q, k, v, qr, ring_k, ring_v, sink_k, sink_v, L, slots):
    """Fused decode-step rotation: q [N, Hq, D] -> qr (contiguous [N, Hq, D]); k, v
    [N, nkh, D] -> rotated into STORE slot slots[n] of ring_k/ring_v [nslot, nkh, 256, D]
    at ring row (L[slot]-1-128) % 256 and, for positions < 128, sink_k/sink_v
    [nslot, nkh, 128, D] row L[slot]-1. L [nslot] int32 (already bumped for this token).
    One launch; capture-safe (device slots / L, fixed shapes)."""
    N, HH, sq0, sq1 = _rows3(q)
    NKH = k.shape[1]
    _, _, sk0, sk1 = _rows3(k)
    _, _, sv0, sv1 = _rows3(v)
    assert qr.is_contiguous() and qr.shape == q.shape and qr.dtype == torch.bfloat16
    for t in (ring_k, ring_v, sink_k, sink_v):
        assert t.is_contiguous() and t.dtype == torch.bfloat16
    assert ring_k.shape[1:] == (NKH, TAIL, D) and sink_k.shape[1:] == (NKH, HEAD, D)
    assert L.dtype == torch.int32 and L.is_contiguous() and L.numel() == ring_k.shape[0]
    assert slots.dtype == torch.int32 and slots.numel() >= N
    RQ, RKV = N * HH, N * NKH
    NQP = triton.cdiv(RQ, M)
    hs, _ = sign_matrices(q.device)
    grid = (NQP + 2 * triton.cdiv(RKV, M),)
    if native_hip.enabled():
        native_hip.launch("rotation", [q, k, v, hs, qr, ring_k, ring_v, sink_k, sink_v, L, slots],
                          [N, HH, NKH, sq0, sq1, sk0, sk1, sv0, sv1, qr.stride(0), qr.stride(1)])
        return qr
    _rot_qkv[grid](q, sq0, sq1, qr, k, sk0, sk1, v, sv0, sv1, ring_k, ring_v, sink_k, sink_v,
                   L, slots, hs, SCALE, RQ, RKV, HH, NKH, NQP, M=M, D=D, TAIL=TAIL, HEAD=HEAD,
                   num_warps=4)
    return qr


def bump_L(L, slots, N, dummy):
    """L[slots[:N]] += 1 in one launch; the DUMMY slot is reset to 0 instead."""
    if native_hip.enabled():
        native_hip.launch("bump", [L, slots], [N, dummy])
        return
    _bump_L[(triton.cdiv(N, 64),)](L, slots, N, dummy, B=64, num_warps=2)

