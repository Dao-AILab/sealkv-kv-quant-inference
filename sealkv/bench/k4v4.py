"""Random in-layout K4V4 stores, byte accounting, and a small timing/autotune CLI for the
fused decode kernel at Qwen3-8B's shape (``Hq=32``, ``Hkv=8``, head dim 128, ``qlen=1``).

``make_args(B, S)`` returns tensors with the exact shapes, dtypes and layout the kernel (and
the vLLM plugin's KV pool) use; their VALUES are random and irrelevant to timing, only kept
in a safe range so the kernel never takes a NaN/inf path. ``gbytes(B, S)`` is the number of
bytes the kernel reads for that shape, used to report TB/s; ``gbytes(64, 32768) ==
2.438529024`` GB (checked by ``tests/test_bench_layout.py``).

Run directly (``python -m sealkv.bench.k4v4 --B 64 --S 32768``) to time one configuration, or
``--autotune`` to sweep the configurations in ``CFGS``.
"""
from __future__ import annotations

import argparse

import torch

from sealkv.kernels import k4v4

HQ, HKV, HDIM, HEAD, TAIL = 32, 8, 128, 128, 256

# The 15 template instantiations the kernel ships (default first).
CFGS = [(32, 2, 12), (32, 3, 8), (32, 2, 11), (32, 3, 7), (32, 2, 8), (32, 3, 6), (32, 2, 6),
        (32, 2, 4), (32, 4, 4), (16, 2, 12), (16, 3, 12), (16, 4, 10),
        (16, 2, 8), (16, 3, 8), (16, 4, 8)]


def make_args(B: int, S: int, seed: int = 11) -> dict:
    """Random codes/scales/means in the K4V4 kernel's layout, on the current CUDA device."""
    SM = S - HEAD - TAIL
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *sh, sc=1.0: torch.randn(*sh, device="cuda", generator=g) * sc
    q = r(B, HQ, HDIM, sc=0.3).to(torch.bfloat16)
    kh, vh = r(B, HKV, HEAD, HDIM).to(torch.bfloat16), r(B, HKV, HEAD, HDIM).to(torch.bfloat16)
    kt, vt = r(B, HKV, TAIL, HDIM).to(torch.bfloat16), r(B, HKV, TAIL, HDIM).to(torch.bfloat16)
    ri = lambda *sh: torch.randint(-2**31, 2**31 - 1, sh, device="cuda", dtype=torch.int32,
                                   generator=g)
    kc, vc = ri(B, HKV, SM, 16), ri(B, HKV, SM, 16)
    ks = (r(B, HKV, SM).abs() * 0.1 + 0.05).to(torch.bfloat16)
    vs = (r(B, HKV, SM).abs() * 0.1 + 0.05).to(torch.bfloat16)
    nblk = SM // 16
    mean = ri(B, HKV, nblk, 36)
    # word 32 = kmus | vmus << 16 as packed bf16 halves; keep them small and positive so the
    # mean terms stay well-scaled.
    ms = (r(B, HKV, nblk).abs() * 0.05 + 0.01).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    mean[..., 32] = ms | (ms << 16)
    mean[..., 33:] = 0
    return dict(q=q, kh=kh, vh=vh, kc=kc, ks=ks, vc=vc, vs=vs, kt=kt, vt=vt, mean=mean)


def gbytes(B: int, S: int) -> float:
    """Bytes the kernel reads for shape (B, S): the dense head and tail, plus the sealed middle
    (66 B per role per token: 64 B of codes and a 2 B scale, so 132 B for K+V), plus the
    144 B mean record per 16 tokens."""
    SM = S - HEAD - TAIL
    return (B * HKV * (HEAD + TAIL) * HDIM * 2 * 2 + B * HKV * (SM * 66 * 2 + SM // 16 * 144)) / 1e9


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
    ap.add_argument("--B", type=int, default=64, help="batch size")
    ap.add_argument("--S", type=int, default=32768, help="context length (tokens)")
    ap.add_argument("--cfg", default="32,2,12", help="block_n,nstage,nwarp")
    ap.add_argument("--direct", action="store_true",
                    help="one warp per (b, h), no balanced schedule / no merge")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--autotune", action="store_true", help="sweep every config in CFGS")
    ap.add_argument("--kernel-only", action="store_true",
                    help="time only the fused kernel, not the piece-merge pass")
    a = ap.parse_args(argv)
    from sealkv.codebook import load_codebook
    B, S = a.B, a.S
    cb = load_codebook().to("cuda").contiguous()
    args = make_args(B, S)
    out = torch.empty_like(args["q"])
    gb = gbytes(B, S)

    def mk(cfg, balanced):
        op, lse, ptab = k4v4.alloc_workspace(B, HKV, HQ // HKV, cfg) if balanced else (None, None, None)
        m = k4v4.module()
        return lambda: m.sealkv_decode(args["q"], args["kh"], args["vh"], args["kc"], args["ks"],
                                       args["vc"], args["vs"], args["kt"], args["vt"], args["mean"],
                                       cb, out, op, lse, ptab, HDIM ** -0.5, balanced,
                                       not a.kernel_only, *cfg, -1, None, None)

    if a.autotune:
        res = []
        for cfg in CFGS:
            for bal in (True, False):
                try:
                    ms, mn = _time_fn(mk(cfg, bal), max(10, a.iters // 3))
                except Exception as ex:  # noqa: BLE001 - report and keep sweeping
                    print(f"cfg={cfg} balanced={bal}: FAILED {ex}")
                    continue
                res.append((ms, cfg, bal))
                print(f"cfg={cfg} balanced={bal!s:5}: {ms * 1000:8.1f} us  {gb / ms:.3f} TB/s", flush=True)
        res.sort()
        print("\nbest:")
        for ms, cfg, bal in res[:8]:
            print(f"  cfg={cfg} balanced={bal!s:5}: {ms * 1000:8.1f} us  {gb / ms:.3f} TB/s")
        return

    cfg = tuple(int(x) for x in a.cfg.split(","))
    fn = mk(cfg, not a.direct)
    ms, mn = _time_fn(fn, a.iters)
    print(f"SealKV K4V4 cfg={cfg} balanced={not a.direct} B={B} S={S}: median {ms * 1000:.1f} us "
          f"(min {mn * 1000:.1f})  {gb / ms:.3f} TB/s ({gb:.3f} GB)")


if __name__ == "__main__":
    main()
