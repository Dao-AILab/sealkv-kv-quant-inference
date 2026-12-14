"""Compare one versus four query heads per packed KV tile on a real gfx1201 store.

This is a one-layer diagnostic. All arms read the same pool, use 16 sequence
splits and use the production merge. The matrix variant casts its dot operands to BF16.
"""
import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

from sealkv.kernels import radeon


@triton.jit
def _grouped(Q, KH, VH, KC, KS, VC, VS, KT, VT, Mean, CB, Length, Slots,
             Partial, LSE, SM: tl.constexpr, BITS: tl.constexpr, GROUP: tl.constexpr, MATRIX: tl.constexpr, V_BITS: tl.constexpr = 0):
    b, group, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(Slots + b)
    length = tl.load(Length + slot)
    ROWS: tl.constexpr = 16 if MATRIX else GROUP
    g = tl.arange(0, ROWS)
    h = group * GROUP + g
    head = slot.to(tl.int64) * 8 + group // (4 // GROUP)
    d = tl.arange(0, 128)
    q = tl.load(Q + (b * 32 + h[:, None]) * 128 + d[None, :], g[:, None] < GROUP, 0.).to(tl.float32)
    mid_end = tl.maximum(128, tl.cdiv(length, 32) * 32 - 256)
    tiles = tl.cdiv(length, 16)
    maximum = tl.full((ROWS,), -float("inf"), tl.float32)
    total = tl.full((ROWS,), 0., tl.float32)
    accum = tl.full((ROWS, 128), 0., tl.float32)
    for tile in range(tiles * part // 16, tiles * (part + 1) // 16):
        start = tile * 16
        t = start + tl.arange(0, 16)
        if start < 128:
            addr = (head * 128 + t[:, None]) * 128 + d[None, :]
            k = tl.load(KH + addr).to(tl.float32)
            v = tl.load(VH + addr).to(tl.float32)
        elif start < mid_end:
            row = head * SM + t - 128
            k = radeon._dequant(KC, KS, Mean, CB, row, d, BITS, False)
            v = radeon._dequant(VC, VS, Mean, CB, row, d, V_BITS if V_BITS else BITS, True)
        else:
            addr = (head * 256 + ((t - 128) % 256)[:, None]) * 128 + d[None, :]
            k = tl.load(KT + addr).to(tl.float32)
            v = tl.load(VT + addr).to(tl.float32)
        if MATRIX:
            score = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * (128 ** -.5)
        else:
            score = tl.sum(q[:, None, :] * k[None, :, :], 2) * (128 ** -.5)
        score = tl.where(t[None, :] < length, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp(maximum - new_max)
        w = tl.exp(score - new_max[:, None])
        if MATRIX:
            contribution = tl.dot(w.to(tl.bfloat16), v.to(tl.bfloat16))
        else:
            contribution = tl.sum(v[None, :, :] * w[:, :, None], 1)
        accum = accum * alpha[:, None] + contribution
        total = total * alpha + tl.sum(w, 1)
        maximum = new_max
    off = (b * 32 + h) * 16 + part
    tl.store(Partial + off[:, None] * 128 + d[None, :], accum / tl.where(total > 0, total, 1.)[:, None], g[:, None] < GROUP)
    tl.store(LSE + off, maximum + tl.log(total), g < GROUP)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["k4v4", "k4v2", "k2v2"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    # The deployed Triton control uses its original 16-split workspace.
    os.environ["SEALKV_RADEON_BACKEND"] = "reference"
    os.environ.update(SEALKV_KBITS=args.arm[1], SEALKV_VBITS=args.arm[3])
    from sealkv_vllm import backend as b

    torch.manual_seed(17)
    device = torch.device("cuda")
    batch, length = 4, 16384
    pool = b.SealKVPool(1, batch, length + 64, 8, 128, 32, device)
    cb = b._codebook(device)
    for slot in range(batch):
        k, v = [torch.randn(8, length, 128, device=device, dtype=torch.bfloat16) for _ in range(2)]
        pool.prefill_store(0, slot, k, v, cb)
    slots = pool.ident[:batch]
    q = torch.randn(batch, 32, 128, device=device, dtype=torch.bfloat16)
    op, lse, _ = radeon.alloc_workspace(batch, 8, 4, device)
    out = torch.empty_like(q)
    store = pool.b
    buffers = [store[key][0] for key in ("sink_k", "sink_v", "mid_kc", "mid_ks", "mid_vc", "mid_vs",
                                        "ring_k", "ring_v", "mid_mean")]
    variants = {
        "deployed": None,
        "scalar_one_head": (1, False),
        "scalar_four_heads": (4, False),
        "matrix_four_heads": (4, True),
    }

    if args.native:
        from sealkv.kernels import native_hip
        variants["hip_wmma"] = None
        variants["hip_direct"] = None
        variants["hip_tuned"] = None
        wide_op = torch.empty((batch, 32, 128, 128), device=device)
        wide_lse = torch.empty((batch, 32, 128), device=device)
        native_hip.module()

    def run(name):
        if name.startswith("hip_"):
            p, l = (wide_op, wide_lse) if name == "hip_tuned" else (op, lse)
            native_hip.launch("decode", [q, *buffers, cb, store["L"], slots, p, l, out],
                              [batch, 32, 8, pool.SM, length, p.shape[2], int(args.arm[1]), int(args.arm[3]),
                               True, name == "hip_direct"], 128 ** -.5)
            return
        config = variants[name]
        if config is None:
            radeon._attention[(batch, 32, 16)](
                q, *buffers, cb, store["L"], slots, op, lse, out, 128 ** -.5, length, 32, 8, pool.SM,
                int(args.arm[1]), int(args.arm[3]), 16, True, True, 16)
        else:
            active_heads, matrix = config
            _grouped[(batch, 32 // active_heads, 16)](
                q, *buffers, cb, store["L"], slots, op, lse, pool.SM, int(args.arm[1]), active_heads, matrix, int(args.arm[3]))
        radeon._merge[(batch * 32,)](op, lse, out, 16)

    names = list(variants)
    run("deployed")
    ref = out.float().clone()
    errors = {}
    samples = {name: [] for name in names}
    for name in names:
        for _ in range(3):
            run(name)
        err = (out.float() - ref).norm() / ref.norm()
        errors[name] = err.item()
        assert errors[name] < .005
    for repeat in range(24):
        for i in range(len(names)):
            name = names[(repeat + i) % len(names)]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            run(name)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    result = dict(arm=args.arm, batch=batch, length=length, layers=1, q_heads=32, kv_heads=8,
                  relative_l2=errors, samples_ms=samples, median_ms={g: statistics.median(v) for g, v in samples.items()},
                  image=os.environ.get("DEEPINFER_IMAGE_ID"), visible=os.environ.get("HIP_VISIBLE_DEVICES"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["median_ms"])


if __name__ == "__main__":
    main()
