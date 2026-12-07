"""Random in-layout K2V2 stores, byte accounting, and a small timing/autotune CLI for the
fused decode kernel at Qwen3-8B's shape (``Hq=32``, ``Hkv=8``, head dim 128, ``qlen=1``).
See ``sealkv/bench/k4v4.py`` for the shared design; only the K-code word count (8 instead of
16) and the per-token byte total (68 B/token instead of 132) differ.
"""
from __future__ import annotations

import argparse

import torch

from sealkv.kernels import k2v2

HQ, HKV, HDIM, HEAD, TAIL, KWORD, VWORD = 32, 8, 128, 128, 256, 8, 8

CFGS = [(32, 2, 12), (32, 3, 12), (16, 2, 16), (16, 3, 16), (16, 4, 16),
        (32, 3, 10), (32, 4, 10), (32, 2, 11), (32, 3, 8), (32, 4, 8), (32, 2, 8),
        (32, 5, 6), (32, 3, 6), (32, 2, 6), (32, 2, 4), (32, 4, 4),
        (16, 2, 12), (16, 3, 12), (16, 4, 12), (16, 6, 12), (16, 4, 10),
        (16, 2, 8), (16, 3, 8), (16, 4, 8)]


def make_args(B: int, S: int, seed: int = 11) -> dict:
    SM = S - HEAD - TAIL
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *sh, sc=1.0: torch.randn(*sh, device="cuda", generator=g) * sc
    q = r(B, HQ, HDIM, sc=0.3).to(torch.bfloat16)
    kh, vh = r(B, HKV, HEAD, HDIM).to(torch.bfloat16), r(B, HKV, HEAD, HDIM).to(torch.bfloat16)
    kt, vt = r(B, HKV, TAIL, HDIM).to(torch.bfloat16), r(B, HKV, TAIL, HDIM).to(torch.bfloat16)
    ri = lambda *sh: torch.randint(-2**31, 2**31 - 1, sh, device="cuda", dtype=torch.int32,
                                   generator=g)
    kc, vc = ri(B, HKV, SM, KWORD), ri(B, HKV, SM, VWORD)
    ks = (r(B, HKV, SM).abs() * 0.1 + 0.05).to(torch.bfloat16)
    vs = (r(B, HKV, SM).abs() * 0.1 + 0.05).to(torch.bfloat16)
    nblk = SM // 16
    mean = ri(B, HKV, nblk, 36)
    ms = (r(B, HKV, nblk).abs() * 0.05 + 0.01).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    mean[..., 32] = ms | (ms << 16)
    mean[..., 33:] = 0
    return dict(q=q, kh=kh, vh=vh, kc=kc, ks=ks, vc=vc, vs=vs, kt=kt, vt=vt, mean=mean)


def gbytes(B: int, S: int) -> float:
    """Bytes the kernel reads: dense head+tail plus the sealed middle at 68 B/token/head for
    K+V (32 B K-codes + 32 B V-codes + 2 + 2 B scale) plus 144 B/16-token mean record."""
    SM = S - HEAD - TAIL
    return (B * HKV * (HEAD + TAIL) * HDIM * 2 * 2 + B * HKV * (SM * 68 + SM // 16 * 144)) / 1e9


def _time_fn(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--S", type=int, default=16384)
    ap.add_argument("--cfg", default="32,2,12")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--autotune", action="store_true")
    ap.add_argument("--kernel-only", action="store_true")
    a = ap.parse_args(argv)
    from sealkv.codebook import load_codebook
    B, S = a.B, a.S
    cb = load_codebook().to("cuda").contiguous()
    args = make_args(B, S)
    out = torch.empty_like(args["q"])
    gb = gbytes(B, S)

    def mk(cfg, balanced):
        op, lse, ptab = k2v2.alloc_workspace(B, HKV, HQ // HKV, cfg) if balanced else (None, None, None)
        m = k2v2.module()
        return lambda: m.sealkv_decode(args["q"], args["kh"], args["vh"], args["kc"], args["ks"],
                                       args["vc"], args["vs"], args["kt"], args["vt"], args["mean"],
                                       cb, out, op, lse, ptab, HDIM ** -0.5, balanced,
                                       not a.kernel_only, *cfg, -1, None, None)

    if a.autotune:
        res = []
        for cfg in CFGS:
            try:
                ms, mn = _time_fn(mk(cfg, True), max(10, a.iters // 3))
            except Exception as ex:  # noqa: BLE001
                print(f"cfg={cfg}: FAILED {str(ex)[:90]}")
                continue
            res.append((ms, cfg))
            print(f"cfg={str(cfg):12s}: {ms * 1000:8.1f} us  {gb / ms:.3f} TB/s", flush=True)
        res.sort()
        print("\nbest:")
        for ms, cfg in res[:6]:
            print(f"  cfg={str(cfg):12s}: {ms * 1000:8.1f} us  {gb / ms:.3f} TB/s")
        return

    cfg = tuple(int(x) for x in a.cfg.split(","))
    fn = mk(cfg, not a.direct)
    ms, mn = _time_fn(fn, a.iters)
    print(f"SealKV K2V2 cfg={cfg} B={B} S={S}: median {ms * 1000:.1f} us (min {mn * 1000:.1f})  "
          f"{gb / ms:.3f} TB/s ({gb:.3f} GB)")


if __name__ == "__main__":
    main()
