#!/usr/bin/env python3
"""Decode-attention kernel benchmark.

Shape: Qwen3-8B decode (query length 1, 32 query heads, 8 key/value heads, head dimension 128). At every
(context length S, batch size B) the kernels run back to back on the same GPU (``--kernel paired``, the
default): BF16 FlashAttention-3 (vLLM's Hopper build), then the SealKV kernels K4V4, K4V2 and K2V2. On
Blackwell, where FA3 does not exist, ``--kernel paired_b300`` uses FlashInfer's TRT-LLM decode kernel as
the BF16 reference. ``--kernels a,b,c`` runs an explicit list.

Timing (``--timing graph``, the default): each launch is captured into a CUDA graph ``--reps`` times and
the graph is replayed; time = event interval / reps, median over ``--iters`` replays. This is GPU time
the way vLLM's CUDA-graph decode runs it. ``--burst`` idles ``--pause`` seconds before every timed loop
and samples the SM clock and power while it runs.

``--wide`` / ``--no-wide`` set ``SEALKV_REDUCE_WIDE`` (the wide small-batch merge, on by default).

``--check`` validates instead of timing: FA3 against FP32 attention; each SealKV kernel on real sealed
codes against FP32 attention over the dequantized cache; and the SealKV kernel's speed on real codes
against the random codes the benchmark uses (the ratio should be close to 1).

Each result is one JSON line appended to ``--out``; an existing file is resumed by skipping shapes it
already holds.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

HQ, HKV, D, HEAD, TAIL = 32, 8, 128, 128, 256


def dense_gb(B, S):
    return 2 * B * S * HKV * D * 2 / 1e9


def sm_clock():
    try:
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        out = subprocess.run(
            ["nvidia-smi", "-i", dev, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        return int(out.stdout.split()[0])
    except Exception:  # noqa: BLE001 - clock sampling is best-effort
        return -1


class ClockSampler(threading.Thread):
    """Samples SM clock and power draw every 50 ms while the timed loop runs (``--burst``)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.go = True
        self.clk = []
        self.pw = []
        self.dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]

    def run(self):
        while self.go:
            out = subprocess.run(
                ["nvidia-smi", "-i", self.dev, "--query-gpu=clocks.sm,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            ).stdout.split(",")
            try:
                self.clk.append(int(out[0]))
                self.pw.append(float(out[1]))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.05)

    def stop(self):
        self.go = False
        self.join()
        c = sorted(self.clk)
        return dict(
            clk_min=c[0] if c else -1,
            clk_med=c[len(c) // 2] if c else -1,
            pw_max=max(self.pw) if self.pw else -1,
        )


def time_event(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[min(len(ts) - 1, int(.9 * len(ts)))]


def time_graph(fn, iters, reps=10):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / reps)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[min(len(ts) - 1, int(.9 * len(ts)))]


# ------------------------------------------------------------------------------------ SealKV
# Kernel configurations the vLLM plugin tries at start-up. Copied here by hand, not imported.
TUNE_CFGS = ((32, 2, 12), (32, 2, 11), (32, 3, 8), (32, 2, 8), (16, 3, 12), (16, 2, 12))


def sealkv_autotune(kind, B, S, iters=4):
    """Times every configuration in ``TUNE_CFGS`` and keeps the fastest, the way the serving
    plugin autotunes each shape at start-up."""
    best, best_ms = None, float("inf")
    for cfg in TUNE_CFGS:
        try:
            fn, out, args, gb, cb = sealkv_setup(kind, B, S, cfg=cfg)
            ms = time_graph(fn, iters, 3)[0]
            del fn, out, args
        except Exception:  # noqa: BLE001 - an unsupported config is skipped, not fatal
            torch.cuda.empty_cache()
            continue
        if ms < best_ms:
            best, best_ms = cfg, ms
    torch.cuda.empty_cache()
    return best or (32, 2, 12)


def sealkv_setup(kind, B, S, cfg=(32, 2, 12), real=None):
    bm = importlib.import_module(f"sealkv.bench.{kind}")
    km = importlib.import_module(f"sealkv.kernels.{kind}")
    from sealkv.codebook import load_codebook
    cb = load_codebook().to("cuda").contiguous()
    args = real if real is not None else bm.make_args(B, S)
    out = torch.empty_like(args["q"])
    op, lse, ptab = km.alloc_workspace(B, HKV, HQ // HKV, cfg)
    m = km.module()
    fn = lambda: m.sealkv_decode(args["q"], args["kh"], args["vh"], args["kc"], args["ks"],
                                 args["vc"], args["vs"], args["kt"], args["vt"], args["mean"],
                                 cb, out, op, lse, ptab, D ** -0.5, True,
                                 True, *cfg, -1, None, None)
    return fn, out, args, bm.gbytes(B, S), cb


# --------------------------------------------------------------------------------------- FA3
def fa3_setup(B, S):
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
    dev = "cuda"
    q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16) * 0.3
    k = torch.randn(B * S, HKV, D, device=dev, dtype=torch.bfloat16) * 0.4
    v = torch.randn(B * S, HKV, D, device=dev, dtype=torch.bfloat16) * 0.4
    cu_q = torch.arange(B + 1, device=dev, dtype=torch.int32)
    cu_k = torch.arange(B + 1, device=dev, dtype=torch.int32) * S
    out = torch.empty_like(q)
    fn = lambda: flash_attn_varlen_func(q, k, v, max_seqlen_q=1, cu_seqlens_q=cu_q, max_seqlen_k=S,
                                        cu_seqlens_k=cu_k, causal=True, out=out, fa_version=3)
    return fn, out, dict(q=q, k=k, v=v), dense_gb(B, S)


# ------------------------------------------------------------------- BF16 on Blackwell (B300)
# FA3 is Hopper-only. On B300, vLLM's default decode backend is FlashInfer's TRT-LLM-gen kernel
# (paged K/V, HND layout). The setups below time it and two other BF16 backends with the same protocol.
FI_PAGE = 16
_FI_WS = None


def fi_setup(B, S, backend="trtllm-gen", layout="HND"):
    import flashinfer
    global _FI_WS
    dev = "cuda"
    if _FI_WS is None:
        _FI_WS = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    npg = (S + FI_PAGE - 1) // FI_PAGE
    pages = B * npg
    shape = (pages, 2, HKV, FI_PAGE, D) if layout == "HND" else (pages, 2, FI_PAGE, HKV, D)
    kv = torch.empty(shape, device=dev, dtype=torch.bfloat16)
    kv.view(-1)[: kv.numel()].normal_(0, 0.4)
    q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16) * 0.3
    indptr = torch.arange(B + 1, device=dev, dtype=torch.int32) * npg
    indices = torch.arange(pages, device=dev, dtype=torch.int32)
    last = torch.full((B,), S - (npg - 1) * FI_PAGE, device=dev, dtype=torch.int32)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(_FI_WS, layout, backend=backend)
    w.plan(indptr, indices, last, HQ, HKV, D, FI_PAGE, q_data_type=torch.bfloat16,
           kv_data_type=torch.bfloat16, sm_scale=D ** -0.5)
    out = torch.empty_like(q)
    fn = lambda: w.run(q, kv, out=out)
    return fn, out, dict(q=q, kv=kv, w=w), dense_gb(B, S)


def fa2_setup(B, S):
    """vLLM's FLASH_ATTN backend on Blackwell: vllm_flash_attn with fa_version=2."""
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
    dev = "cuda"
    q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16) * 0.3
    k = torch.randn(B * S, HKV, D, device=dev, dtype=torch.bfloat16) * 0.4
    v = torch.randn(B * S, HKV, D, device=dev, dtype=torch.bfloat16) * 0.4
    cu_q = torch.arange(B + 1, device=dev, dtype=torch.int32)
    cu_k = torch.arange(B + 1, device=dev, dtype=torch.int32) * S
    out = torch.empty_like(q)
    fn = lambda: flash_attn_varlen_func(q, k, v, max_seqlen_q=1, cu_seqlens_q=cu_q, max_seqlen_k=S,
                                        cu_seqlens_k=cu_k, causal=True, out=out, fa_version=2)
    return fn, out, dict(q=q, k=k, v=v), dense_gb(B, S)


DENSE_KERNELS = {"fa3", "fa2", "fi_trtllm", "fi_fa2"}


def predicted_bytes(kind, B, S):
    if kind in DENSE_KERNELS:
        return dense_gb(B, S) * 1e9
    return B * S * HKV * {"k4v4": 141, "k4v2": 109, "k2v2": 77}[kind] + B * HKV * (HEAD + TAIL) * D * 4


# ---------------------------------------------------------------------------------- validation
def ref_attention(q, K, V):
    """fp32 GQA attention; ``q`` ``[B, Hq, D]``, ``K``/``V`` ``[B, Hkv, S, D]`` (any float dtype)."""
    G = HQ // HKV
    Kf = K.float().repeat_interleave(G, 1)
    Vf = V.float().repeat_interleave(G, 1)
    sc = torch.einsum("bhd,bhtd->bht", q.float(), Kf) * D ** -0.5
    return torch.einsum("bht,bhtd->bhd", torch.softmax(sc, -1), Vf)


def relerr(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def run_checks(out_path, iters):
    from sealkv import codec
    from sealkv.codebook import load_codebook

    res = []

    def say(**kw):
        res.append(kw)
        print(json.dumps(kw), flush=True)
        open(out_path, "a").write(json.dumps(kw) + "\n")

    # 1. Dense BF16 numerics: FA3 on Hopper; on Blackwell, the FlashInfer TRT-LLM-gen kernel,
    # checked against a reference read back from its paged HND cache.
    if torch.cuda.get_device_capability()[0] != 9:
        for B, S in ((1, 4096), (4, 32768), (2, 131072)):
            fn, out, t, _ = fi_setup(B, S, "trtllm-gen", "HND")
            fn()
            torch.cuda.synchronize()
            npg = (S + FI_PAGE - 1) // FI_PAGE
            kv = t["kv"].view(B, npg, 2, HKV, FI_PAGE, D)
            K = kv[:, :, 0].permute(0, 2, 1, 3, 4).reshape(B, HKV, npg * FI_PAGE, D)[:, :, :S]
            V = kv[:, :, 1].permute(0, 2, 1, 3, 4).reshape(B, HKV, npg * FI_PAGE, D)[:, :, :S]
            ref = ref_attention(t["q"], K, V)
            say(check="fi_trtllm_numerics", B=B, S=S, rel_err=relerr(out, ref),
                note="FlashInfer trtllm-gen decode (paged HND, page 16) vs fp32 torch attention")
            del fn, out, t, K, V, ref, kv
            torch.cuda.empty_cache()
    for B, S in (((1, 4096), (4, 32768), (2, 131072)) if torch.cuda.get_device_capability()[0] == 9 else ()):
        fn, out, t, _ = fa3_setup(B, S)
        fn()
        torch.cuda.synchronize()
        K = t["k"].view(B, S, HKV, D).permute(0, 2, 1, 3)
        V = t["v"].view(B, S, HKV, D).permute(0, 2, 1, 3)
        ref = ref_attention(t["q"], K, V)
        say(check="fa3_numerics", B=B, S=S, rel_err=relerr(out, ref),
            note="FA3 (vLLM Hopper build, varlen, qlen 1) vs fp32 torch attention over all S keys")
        del fn, out, t, K, V, ref
        torch.cuda.empty_cache()

    # 2 + 3. SealKV on REAL codes: numerics and timing invariance vs. random codes
    cb = load_codebook().to("cuda").contiguous()
    for kind in ("k4v4", "k4v2", "k2v2"):
        km = importlib.import_module(f"sealkv.kernels.{kind}")
        for B, S in ((1, 4096), (2, 16384), (4, 8192)):
            SM = S - HEAD - TAIL
            g = torch.Generator(device="cuda").manual_seed(3)
            off = (torch.randn(1, HKV, 1, D, device="cuda", generator=g) * 2).to(torch.bfloat16)
            kr = (torch.randn(B, HKV, S, D, device="cuda", generator=g) * 0.7).to(torch.bfloat16) + off
            vr = (torch.randn(B, HKV, S, D, device="cuda", generator=g) * 0.6).to(torch.bfloat16) - off * 0.5
            q = (torch.randn(B, HQ, D, device="cuda", generator=g) * 0.3).to(torch.bfloat16)
            pk = km.pack_sealkv_middle(kr[:, :, HEAD:HEAD + SM].contiguous(),
                                       vr[:, :, HEAD:HEAD + SM].contiguous(), cb)
            real = dict(q=q, kh=kr[:, :, :HEAD].contiguous(), vh=vr[:, :, :HEAD].contiguous(),
                        kt=kr[:, :, S - TAIL:].contiguous(), vt=vr[:, :, S - TAIL:].contiguous(),
                        kc=pk["kc"], ks=pk["ks"], vc=pk["vc"], vs=pk["vs"], mean=pk["mean"])
            fn, out, _, gb, _ = sealkv_setup(kind, B, S, real=real)
            fn()
            torch.cuda.synchronize()
            # Reference: the dequantized middle (fp32) plus the BF16 sink/ring. No rotation is
            # applied; the kernel's correctness does not depend on the orthogonal basis of its inputs.
            nb = SM // 16
            u_k, u_v, kmus, vmus = codec.unpack_mean_records(pk["mean"])
            if kind == "k4v4":
                dk = codec.dequant_blocks(pk["kc"].reshape(B, HKV, nb, 16, 16), pk["ks"].reshape(B, HKV, nb, 16),
                                          u_k, kmus, cb)
                dv = codec.dequant_blocks(pk["vc"].reshape(B, HKV, nb, 16, 16), pk["vs"].reshape(B, HKV, nb, 16),
                                          u_v, vmus, cb)
            else:
                from sealkv import codec2, codec3
                dk = (codec.dequant_blocks(pk["kc"].reshape(B, HKV, nb, 16, 16), pk["ks"].reshape(B, HKV, nb, 16),
                                           u_k, kmus, cb) if kind == "k4v2"
                      else codec3.dequant_blocks_k2(pk["kc"].reshape(B, HKV, nb, 16, 8), pk["ks"].reshape(B, HKV, nb, 16),
                                                    u_k, kmus, cb))
                dv = codec2.dequant_blocks_v2(pk["vc"].reshape(B, HKV, nb, 16, 8), pk["vs"].reshape(B, HKV, nb, 16),
                                              u_v, vmus, cb)
            Kq = torch.cat([kr[:, :, :HEAD].float(), dk.reshape(B, HKV, SM, D), kr[:, :, S - TAIL:].float()], 2)
            Vq = torch.cat([vr[:, :, :HEAD].float(), dv.reshape(B, HKV, SM, D), vr[:, :, S - TAIL:].float()], 2)
            assert Kq.shape[2] == S
            ref_q = ref_attention(q, Kq, Vq)
            ref_true = ref_attention(q, kr, vr)
            e_q, e_true = relerr(out, ref_q), relerr(out, ref_true)
            t_real = time_graph(fn, iters)[0]
            fn_r, out_r, _, _, _ = sealkv_setup(kind, B, S)
            t_rand = time_graph(fn_r, iters)[0]
            say(check="sealkv_numerics_and_timing", kernel=kind, B=B, S=S,
                rel_err_vs_dequant=e_q, rel_err_vs_unquantised=e_true,
                ms_real_codes=t_real, ms_random_codes=t_rand, ratio_real_over_random=t_real / t_rand,
                note="kernel on real sealed codes vs fp32 attention over the dequantised middle; "
                     "codec error is the gap to the unquantised values")
            del fn, out, fn_r, out_r, real, pk, kr, vr, Kq, Vq, dk, dv
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", default="paired",
                    choices=["paired", "paired_b300", "k4v4", "k4v2", "k2v2", "fa3", "fa2",
                             "fi_trtllm", "fi_fa2"],
                    help="built-in kernel group: 'paired' runs fa3,k4v4,k4v2,k2v2 at every shape; "
                         "'paired_b300' runs fi_trtllm,k4v4,k4v2,k2v2 (FA3 does not exist on Blackwell)")
    ap.add_argument("--kernels", default=None,
                    help="explicit comma list run back-to-back per shape (overrides --kernel)")
    ap.add_argument("--out", required=True, help="JSONL file to append rows to (resumable)")
    ap.add_argument("--S", default="4096,8192,16384,32768,65536,131072,262144,524288,1048576",
                    help="comma list of context lengths")
    ap.add_argument("--B", default="1,4,8,16,32,64,128,256", help="comma list of batch sizes")
    ap.add_argument("--iters", type=int, default=30, help="timed replays per shape")
    ap.add_argument("--reps", type=int, default=10, help="graph replays per timed sample (--timing graph)")
    ap.add_argument("--timing", default="graph", choices=["graph", "event"])
    ap.add_argument("--also-event", action="store_true", help="also record the event-timing median")
    ap.add_argument("--max-bytes", type=float, default=74e9,
                    help="skip a (kernel, B, S) whose predicted bytes read exceed this")
    ap.add_argument("--check", action="store_true", help="run the validation set instead of the sweep")
    ap.add_argument("--autotune", action="store_true",
                    help="per-shape SealKV config selection, as the serving plugin does at start-up")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to idle between shapes")
    ap.add_argument("--burst", action="store_true",
                    help="idle --pause s before EACH timed loop (after autotuning), sample SM clock/power "
                         "during the loop; use with --iters 10 --reps 5 (50 launches, the published protocol)")
    ap.add_argument("--wide", dest="wide", action="store_true", default=None,
                    help="force SEALKV_REDUCE_WIDE=1 (the release default; this is also what an unset "
                         "--wide/--no-wide leaves in place)")
    ap.add_argument("--no-wide", dest="wide", action="store_false", default=None,
                    help="force SEALKV_REDUCE_WIDE=0 (single-warp merge)")
    ap.add_argument("--legacy-mode", action="store_true",
                    help="same as --no-wide (single-warp merge); recorded in each output row")
    a = ap.parse_args()

    wide = a.wide
    if a.legacy_mode:
        if wide is True:
            ap.error("--legacy-mode and --wide are contradictory")
        wide = False
    legacy_mode = bool(a.legacy_mode)
    if wide is not None:
        os.environ["SEALKV_REDUCE_WIDE"] = "1" if wide else "0"
    # wide=None (neither flag given) leaves SEALKV_REDUCE_WIDE unset, i.e. the release default (on).
    wide_recorded = wide if wide is not None else True

    if a.check:
        run_checks(a.out, a.iters)
        return

    Ss = [int(x) for x in a.S.split(",")]
    Bs = [int(x) for x in a.B.split(",")]
    gpu = torch.cuda.get_device_name(0)
    kernels = a.kernels.split(",") if a.kernels else (
        ["fa3", "k4v4", "k4v2", "k2v2"] if a.kernel == "paired" else
        ["fi_trtllm", "k4v4", "k4v2", "k2v2"] if a.kernel == "paired_b300" else [a.kernel]
    )
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line)
                done.add((r["kernel"], r["B"], r["S"]))
            except Exception:  # noqa: BLE001 - a truncated last line is skipped, not fatal
                pass

    for S in Ss:
        for B in Bs:
            for kern in kernels:
                if (kern, B, S) in done:
                    continue
                row = dict(kernel=kern, B=B, S=S, tokens=B * S, gpu=gpu, iters=a.iters, reps=a.reps,
                           timing=a.timing, dense_gb=dense_gb(B, S), wide=wide_recorded,
                           legacy_mode=legacy_mode)
                if predicted_bytes(kern, B, S) > a.max_bytes:
                    row.update(skipped="exceeds max-bytes")
                    print(json.dumps(row), flush=True)
                    open(a.out, "a").write(json.dumps(row) + "\n")
                    continue
                t0 = time.time()
                try:
                    if kern == "fa3":
                        fn, out, _, gb = fa3_setup(B, S)
                    elif kern == "fa2":
                        fn, out, _, gb = fa2_setup(B, S)
                    elif kern == "fi_trtllm":
                        fn, out, _, gb = fi_setup(B, S, "trtllm-gen", "HND")
                    elif kern == "fi_fa2":
                        fn, out, _, gb = fi_setup(B, S, "fa2", "NHD")
                    else:
                        cfg = sealkv_autotune(kern, B, S) if a.autotune else (32, 2, 12)
                        fn, out, _, gb, _ = sealkv_setup(kern, B, S, cfg=cfg)
                        row["cfg"] = list(cfg)
                    if a.burst:
                        torch.cuda.synchronize()
                        time.sleep(a.pause)
                        smp = ClockSampler()
                        smp.start()
                    med, mn, p90 = (time_graph if a.timing == "graph" else time_event)(
                        fn, a.iters, a.reps) if a.timing == "graph" else time_event(fn, a.iters)
                    if a.burst:
                        row.update(smp.stop())
                    row.update(median_ms=med, min_ms=mn, p90_ms=p90, gb=gb, tbs=gb / med,
                               dense_tbs=row["dense_gb"] / med)
                    if a.also_event:
                        row["event_median_ms"] = time_event(fn, a.iters)[0]
                    del fn, out
                except torch.cuda.OutOfMemoryError as e:
                    row.update(oom=True, err=str(e)[:120])
                except Exception as e:  # noqa: BLE001 - recorded per shape, sweep continues
                    row.update(error=type(e).__name__ + ": " + str(e)[:200])
                row["clock_mhz"] = sm_clock()
                row["wall_s"] = round(time.time() - t0, 1)
                torch.cuda.empty_cache()
                print(json.dumps(row), flush=True)
                open(a.out, "a").write(json.dumps(row) + "\n")
                if a.pause and not a.burst:
                    time.sleep(a.pause)


if __name__ == "__main__":
    main()
