#!/usr/bin/env python3
"""Encoder throughput benchmark. Times the CUDA encoders against each other and, when the optional
vendored CPTC Triton encoder is importable, against it. Prints each encoder's time, its ratio to the
base encoder, and the SM clock.

Every encoder times the same input tensor:

* CUDA exact (``ctx=64``): bit-exact with the CPTC Triton encoder's ``quantize`` (K=4, T=128).
* CUDA one-pass (``ctx=-32``, ``ctx=-48``): a faster tail-biting search. It is not bit-exact with the
  two-pass search; ``onepass_mse.py`` measures the residual-quality cost.
* Triton whole-layer and Triton in 2,048-row chunks: only run when ``sealkv._vendor.cptc_trellis`` is
  importable. Otherwise only the CUDA variants run, plus the pure PyTorch reference with
  ``--reference`` (slow; a correctness floor, not a speed comparison).

Input rows: ``--rows random`` (default) draws N(0, 2^2) rows with a fixed seed. ``--rows FILE.pt``
reads a saved tensor of real rows (see ``dump_layer_rows.py``). The median of ``--reps`` timed runs
is reported for each encoder.

usage: python -m efficiency.prefill.encoder_bench --gpu 0 [--rows FILE.pt] [--rows-count N]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time


def _load_codebook(device):
    from sealkv.codebook import load_codebook
    return load_codebook().to(device)


def _rows(args, device):
    import torch
    if args.rows == "random":
        g = torch.Generator(device="cpu").manual_seed(args.seed)
        x = (torch.randn(args.rows_count, 128, generator=g) * 2).half()
        return {"random N(0,2^2)": x.to(device)}
    obj = torch.load(args.rows, map_location="cpu")
    if isinstance(obj, dict):
        return {name: t.to(device).to(torch.float16)[: args.rows_count] for name, t in obj.items()}
    return {os.path.basename(args.rows): obj.to(device).to(torch.float16)[: args.rows_count]}


def _timed(fn, reps=7):
    import torch
    fn(); torch.cuda.synchronize()
    ts = []
    for rep in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0,
                    help="CUDA device index (default 0). Make sure no other job is using the GPU.")
    ap.add_argument("--rows", default="random", help="'random' (default, N(0,2^2), --rows-count rows) or a "
                    "path to a .pt file of real rows (dump_layer_rows.py); a dict of {name: tensor} times "
                    "each named set separately")
    ap.add_argument("--rows-count", type=int, default=8192, help="rows per set (default 8192)")
    ap.add_argument("--seed", type=int, default=0, help="CPU RNG seed for --rows random (default 0)")
    ap.add_argument("--reference", action="store_true",
                    help="also time the pure PyTorch reference Viterbi (tests.reference.viterbi_ref); "
                    "slow, a correctness floor rather than a speed comparison")
    ap.add_argument("--reps", type=int, default=7, help="timed repeats, median (default 7)")
    ap.add_argument("--out", default=None, help="also write the measured ratios as JSON to this path")
    ap.add_argument("--dry-run", action="store_true", help="print what would run and exit 0 (no CUDA needed)")
    args = ap.parse_args()

    if args.dry_run:
        print(f"[dry-run] would time CUDA exact (ctx=64), one-pass (ctx=-48, ctx=-32)"
              + (", the clean-room reference" if args.reference else "")
              + f" on GPU {args.gpu}, rows={args.rows}, reps={args.reps}")
        return

    import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", str(args.gpu))
    device = torch.device("cuda:0")

    from sealkv.kernels import encoders as E

    cb = _load_codebook(device)
    sets = _rows(args, device)

    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        clk = lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
    except Exception:  # noqa: BLE001 - pynvml is optional
        clk = lambda: None

    vendored = None
    try:
        from sealkv._vendor.cptc_trellis import quantize as vendored  # type: ignore
    except Exception:  # noqa: BLE001
        vendored = None

    results = {}
    for name, W in sets.items():
        arms = {
            "cuda_exact_ctx64": lambda W=W: E.viterbi_encode(W, cb, ctx=64),
            "cuda_onepass_ctx-48": lambda W=W: E.viterbi_encode(W, cb, ctx=-48),
            "cuda_onepass_ctx-32": lambda W=W: E.viterbi_encode(W, cb, ctx=-32),
        }
        if args.reference:
            from tests.reference.viterbi_ref import quantize_ref
            cb16 = cb.to(torch.float16).contiguous()
            arms["reference_two_pass"] = lambda W=W: quantize_ref(W, cb16, True)
        if vendored is not None:
            arms["vendored_triton_whole_layer"] = lambda W=W: vendored(W, cb.to(torch.float16), K=4, T=128)
            arms["vendored_triton_2048row_chunks"] = lambda W=W: torch.cat(
                [vendored(W[r:r + 2048], cb.to(torch.float16), K=4, T=128) for r in range(0, W.shape[0], 2048)])
            same = (E.viterbi_encode(W, cb, ctx=64).to(torch.int64) == vendored(W, cb.to(torch.float16), K=4, T=128).to(torch.int64)).all(dim=1).float().mean().item()
            print(f"[{name}] {W.shape[0]} rows x 128 values | CUDA(ctx=64) vs vendored Triton identical rows: {100*same:.4f}%")

        ts = {}
        for k, fn in arms.items():
            ts[k] = _timed(fn, reps=args.reps)
        base_key = "vendored_triton_whole_layer" if vendored is not None else "cuda_exact_ctx64"
        base = ts[base_key]
        clock = clk()
        row = {}
        for k, ms in ts.items():
            gvs = W.shape[0] * 128 / ms / 1e6
            print(f"   {k:28s} {ms:8.3f} ms  {gvs:6.2f} G values/s  {base/ms:5.2f}x vs {base_key}", flush=True)
            row[k] = dict(ms=ms, g_values_per_s=gvs, ratio_vs_base=base / ms)
        if clock:
            print(f"   (SM clock after the loop: {clock} MHz)")
        if vendored is not None:
            ratio = ts[base_key] / ts["cuda_exact_ctx64"]
            print(f"   cuda_exact / vendored_triton ratio (unrounded): {ratio:.6f}")
            row["cuda_exact_vs_vendored_triton_ratio"] = ratio
        results[name] = dict(rows=row, sm_clock_mhz=clock, base=base_key)

    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
