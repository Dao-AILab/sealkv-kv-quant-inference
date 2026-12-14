"""Compare index extraction, lookup and complete reconstruction over the same resident middle."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["k4v4", "k4v2", "k2v2"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(SEALKV_KBITS=args.arm[1], SEALKV_VBITS=args.arm[3], SEALKV_RADEON_BACKEND="hip")
    from sealkv_vllm import backend
    rocm = Path(os.environ.get("ROCM_HOME", "/opt/rocm"))
    source = Path(__file__).with_suffix(".hip")
    inc = source.parents[2] / "sealkv/csrc/rocm"
    batch, heads, length = 4, 8, 16384
    middle = length - 384
    device = torch.device("cuda")
    pool = backend.SealKVPool(1, batch, length + 64, heads, 128, 32, device)
    cb = backend._codebook(device)
    torch.manual_seed(17)
    for slot in range(batch):
        k, v = [torch.randn(heads, length, 128, device=device, dtype=torch.bfloat16) for _ in range(2)]
        pool.prefill_store(0, slot, k, v, cb)
    out = torch.empty(batch * heads * middle * 16, device=device)
    cases = [(side, stage) for side in "kv" for stage in range(3)]
    names = ["indices", "indices_and_lookup", "reconstruct"]
    samples = {f"{side}_{names[stage]}": [] for side, stage in cases}
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "probe.so"
        subprocess.run([str(rocm / "bin/hipcc"), f"--rocm-path={rocm}", "--offload-arch=gfx1201",
                        "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-I", str(inc),
                        str(source), "-o", str(lib)], check=True)
        launch = ctypes.CDLL(str(lib)).probe_launch
        launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        for repeat in range(26):
            for i in range(len(cases)):
                side, stage = cases[(i + repeat) % len(cases)]
                name = f"{side}_{names[stage]}"
                tensors = [pool.b["mid_" + side + "c"], pool.b["mid_" + side + "s"], pool.b["mid_mean"], cb, out]
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                err = launch(*(t.data_ptr() for t in tensors), batch*heads, middle, pool.SM,
                             int(args.arm[1 if side == "k" else 3]), side == "v", stage,
                             torch.cuda.current_stream().cuda_stream)
                if err:
                    raise RuntimeError(f"HIP launch failed with code {err}")
                end.record()
                end.synchronize()
                if repeat >= 2:
                    samples[name].append(start.elapsed_time(end))
                if repeat == 0:
                    checks[name] = out.abs().mean().item()
                    assert 0 < checks[name] < float("inf")
    result = dict(arm=args.arm, batch=batch, heads=heads, length=length, middle=middle,
                  visible=os.getenv("HIP_VISIBLE_DEVICES"), mean_abs_checksum=checks, samples_ms=samples,
                  median_ms={k: statistics.median(v) for k, v in samples.items()})
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
