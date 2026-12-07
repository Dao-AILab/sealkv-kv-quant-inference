#!/usr/bin/env python3
"""Residual reconstruction quality of the one-pass prefill encoder, relative to the exact two-pass
encoder (``ctx=64``), on real GPU kernels (``sealkv.kernels.encoders``). Encodes the same rows with
each one-pass ``ctx`` variant, reconstructs the normalised residual from the codes via the codebook,
and reports the per-row MSE and its percentage change against the exact encoder.

K=4 reconstruction uses the trellis state of the codebook (state = symbol | next<<4 | (next-next & 3)<<8,
L=10). K=2 reconstruction uses 5 consecutive 2-bit symbols. Both helpers are local to this script,
because ``sealkv.kernels.encoders`` returns only raw symbols.

usage: python -m efficiency.prefill.onepass_mse --gpu 0 [--rows FILE.pt] [--bits 4,2]
"""
from __future__ import annotations

import argparse
import json
import os


def _recon_k4(codes, cb16):
    """codes [R,128] int64 in [0,16), state = code | next<<4 | (next2 & 3)<<8 -> values [R,128]."""
    import torch
    nib = codes.to(torch.int64)
    s1 = torch.roll(nib, -1, dims=-1)
    s2 = torch.roll(nib, -2, dims=-1)
    state = nib | (s1 << 4) | ((s2 & 3) << 8)
    return cb16.to(torch.float32)[state]


def _recon_k2(codes, cb16):
    """codes [R,128] in [0,4) (``viterbi2_encode`` returns uint8), state = 5 consecutive 2-bit
    symbols -> values [R,128]."""
    import torch
    codes = codes.to(torch.int64)  # a uint8 state would overflow its 10 bits and index as a mask
    st = torch.zeros_like(codes)
    for i in range(5):
        st |= (torch.roll(codes, -i, dims=-1) & 3) << (2 * i)
    return cb16.to(torch.float32)[st & 0x3FF]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--rows", default="random", help="'random' (N(0,2^2), --rows-count rows) or a .pt "
                    "file of real rows (dump_layer_rows.py)")
    ap.add_argument("--rows-count", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", default="4,2", help="which trellis widths to evaluate (default both)")
    ap.add_argument("--es", default="32,48", help="one-pass warm-up lengths E to evaluate (default 32,48)")
    ap.add_argument("--out", default=None, help="write the measured table as CSV to this path")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    bits = [int(b) for b in args.bits.split(",")]
    es = [int(e) for e in args.es.split(",")]

    if args.dry_run:
        print(f"[dry-run] would measure one-pass MSE for bits={bits}, E={es}, rows={args.rows} on GPU {args.gpu}")
        return

    import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", str(args.gpu))
    device = torch.device("cuda:0")

    from sealkv.codebook import load_codebook
    from sealkv.kernels import encoders as E

    cb = load_codebook().to(device)
    cb16 = cb.to(torch.float16).contiguous()

    if args.rows == "random":
        g = torch.Generator(device="cpu").manual_seed(args.seed)
        W = (torch.randn(args.rows_count, 128, generator=g) * 2).half().to(device)
        sets = {"random": W}
    else:
        obj = torch.load(args.rows, map_location="cpu")
        if isinstance(obj, dict):
            sets = {n: t.to(device).to(torch.float16)[: args.rows_count] for n, t in obj.items()}
        else:
            sets = {os.path.basename(args.rows): obj.to(device).to(torch.float16)[: args.rows_count]}

    rows_out = []
    for name, W16 in sets.items():
        for K in bits:
            encode = E.viterbi_encode if K == 4 else E.viterbi2_encode
            recon = _recon_k4 if K == 4 else _recon_k2
            exact = encode(W16, cb, ctx=64)
            ex_mse = ((recon(exact, cb16) - W16.float()) ** 2).mean().item()
            print(f"[{name}] K={K} exact (ctx=64) MSE {ex_mse:.6f}")
            for E_ in es:
                q = encode(W16, cb, ctx=-E_)
                mse = ((recon(q, cb16) - W16.float()) ** 2).mean().item()
                pct = 100.0 * (mse / ex_mse - 1.0)
                same = (q.to(torch.int64) == exact.to(torch.int64)).all(dim=-1).float().mean().item() * 100.0
                print(f"  one-pass E={E_:2d}: MSE {mse:.6f} ({pct:+.3f}% vs exact) | identical codes {same:6.2f}%")
                rows_out.append(dict(rows=name, bits=K, warmup_E=E_, mse=mse, mse_change_vs_exact_pct=pct,
                                     identical_code_pct=same))

    if args.out:
        with open(args.out, "w") as f:
            f.write("rows,bits,warmup_E,mse,mse_change_vs_exact_pct,identical_code_pct\n")
            for r in rows_out:
                f.write(f"{r['rows']},{r['bits']},{r['warmup_E']},{r['mse']:.8f},"
                        f"{r['mse_change_vs_exact_pct']:.4f},{r['identical_code_pct']:.4f}\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
