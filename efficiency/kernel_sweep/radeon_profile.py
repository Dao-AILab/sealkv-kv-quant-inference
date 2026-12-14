"""Measure the encoder, per-step seal and split decode using one real store."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch


def measure(fn, repeat):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return dict(p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)), samples_ms=times)


def dump_prefill(path, pool, k, v, cb):
    """Capture the single fused K4V4 launch, including its exact output strides."""
    import hashlib
    import subprocess
    from sealkv.kernels import encoders
    from sealkv_vllm.backend import HEAD_TOK, BLOCK, TAIL_TOK, AHEAD
    path.mkdir(parents=True, exist_ok=True)
    length = k.shape[1]
    rin = ((length - HEAD_TOK - TAIL_TOK + AHEAD + BLOCK - 1) // BLOCK) * BLOCK
    rows = [pool._prologue(encoders, side[:, HEAD_TOK:HEAD_TOK + rin], rin // BLOCK)[0] for side in (k, v)]
    x = torch.stack(rows).view(-1, 128)
    std = x.std(-1, unbiased=False).clamp_min(1e-12)
    cb16, cbw = encoders.codebook(cb)
    for name, t in (("x", x), ("std", std), ("cb", cb16), ("cbw", cbw)):
        (path / name).write_bytes(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    outputs = {}
    for key in ("mid_kc", "mid_ks", "mid_vc", "mid_vs"):
        data = pool.b[key][0, 0].contiguous().view(torch.uint8).cpu().numpy().tobytes()
        outputs[key] = [len(data), hashlib.sha256(data).hexdigest()]
    llvm = Path("/opt/rocm/llvm/bin")
    subprocess.run([llvm / "llvm-objcopy", "--dump-section", f".hip_fatbin={path}/k4.bundle",
                    encoders.module().__file__], check=True)
    isa = "hip-amdgcn-amd-amdhsa--gfx1201"
    subprocess.run([llvm / "clang-offload-bundler", "--type=o", f"--input={path}/k4.bundle",
                    f"--targets={isa}", f"--output={path}/k4.hsaco", "--unbundle"], check=True)
    symbols = subprocess.check_output([llvm / "llvm-nm", path / "k4.hsaco"], text=True)
    symbol, = [l.split()[-1] for l in symbols.splitlines() if " T " in l and "viterbi_kernelILi2ELb1ELi64EE" in l]
    grid = min((x.shape[0] + 1) // 2, torch.cuda.get_device_properties(0).multi_processor_count * encoders.BPS)
    (path / "capture.json").write_text(json.dumps(dict(symbol=symbol, rows=x.shape[0], grid=grid,
        rin=rin, rout=pool.SM, lds=35840, block=64, outputs=outputs), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["k4v4", "k4v2", "k2v2"], required=True)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--repeat", type=int, default=20)
    p.add_argument("--dump-prefill", type=Path, help="Export a K4V4 ctx=64 launch for hardware counters")
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    os.environ.update(SEALKV_KBITS=opt.arm[1], SEALKV_VBITS=opt.arm[3])
    from sealkv.kernels import radeon, native_hip
    from sealkv_vllm import backend as b
    device = torch.device("cuda")
    torch.manual_seed(17)
    length = opt.length
    pool = b.SealKVPool(1, 1, length + 64, 8, 128, 32, device)
    pool.cfg = b._K.DEFAULT_CFG
    st = pool.layers[0]
    cb = b._codebook(device)
    k, v = [torch.randn(8, length, 128, device=device, dtype=torch.bfloat16) for _ in range(2)]
    q = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
    slots = pool.ident[:1]
    op, lse, _, out, _ = b._scratch(device, 1, 8, 32, 128, pool.cfg)
    def prefill():
        pool.prefill_store(0, 0, k, v, cb)
    prefill()
    if opt.dump_prefill:
        if opt.arm != "k4v4" or length <= 384 or os.environ.get("SEALKV_ENC_CTX", "64") != "64":
            raise ValueError("Prefill capture requires a sealed K4V4 ctx=64 store")
        dump_prefill(opt.dump_prefill, pool, k, v, cb)
    def seal():
        pool.seal_all(slots, 1, cb)
    store = pool.b
    buffers = [store[key][0] for key in ("sink_k", "sink_v", "mid_kc", "mid_ks", "mid_vc", "mid_vs",
                                          "ring_k", "ring_v", "mid_mean")]
    def decode(merge):
        radeon.decode(q, *buffers, cb, 128 ** -.5, True, out, pool.SM + 384,
                      store["L"], op, lse, slots, merge=merge)
    def merge():
        if native_hip.enabled():
            native_hip.launch("merge", [op, lse, out], [32, op.shape[2]])
        else:
            radeon._merge[(32,)](op, lse, out, radeon.SPLITS)
    ops = {"prefill_one_layer": prefill, "seal_one_step_one_layer": seal,
           "attention_partials": lambda: decode(False),
           "attention_merge": merge}
    results = {name: measure(fn, opt.repeat) for name, fn in ops.items()}
    trace = {}
    if native_hip.enabled():
        from sealkv_vllm import rot_kernels
        qr = torch.empty_like(q)
        def step():
            pool.rot_write(0, slots, 1, q, k[:, 0].unsqueeze(0), v[:, 0].unsqueeze(0), qr)
            seal()
            radeon.decode(qr, *buffers, cb, 128 ** -.5, True, out, pool.SM + 384,
                          store["L"], op, lse, slots)
            rot_kernels.rot_rows(out, qr, inverse=True)
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as prof:
            graph.replay()
            torch.cuda.synchronize()
        for event in prof.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                trace.setdefault(event.name, []).append(event.device_time_total)
        if not any("grouped_decode" in name for name in trace):
            raise RuntimeError("The captured step did not contain the native attention kernel")
    profile = dict(radeon_backend=native_hip.backend(), graph_kernel_us=trace, arm=opt.arm, length=length, layers=1, batch=1, kv_heads=8, q_heads=32,
                   operations=results)
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    opt.output.write_text(json.dumps(profile, indent=2))
    print(json.dumps({k: v["p50_ms"] for k, v in results.items()}))


if __name__ == "__main__":
    main()
