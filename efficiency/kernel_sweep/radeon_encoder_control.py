"""Compare the legacy and native exact encoders on the same 65,536 normalized rows."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

from sealkv.codebook import load_codebook
from sealkv.kernels import encoders, native_hip
from tests.test_encoders import _regenerate_rows


def timed(fn):
    for _ in range(2):
        fn()
    ms = []
    for _ in range(5):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        result = fn()
        end.record()
        end.synchronize()
        ms.append(begin.elapsed_time(end))
    return result, ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cb = load_codebook().cuda()
    rows = _regenerate_rows(57344, 4096, 4096, 128, 42001).cuda().half()
    report = {}
    for bits, value in ((4, False), (2, False), (2, True)):
        if bits == 4:
            cb16, table = encoders.codebook(cb)
            def reference():
                return encoders.module().viterbi_encode(rows, cb16, table, encoders.WARPS, encoders.BPS, 64)
        else:
            table, permutation = encoders.codebook2(cb)
            def reference():
                return encoders.module2().viterbi2_encode(rows, table, permutation, int(value), encoders.BPS2, 64)
        ref, old_ms = timed(reference)
        new, hip_ms = timed(lambda: native_hip.encode(rows, cb, bits, value))
        mismatch = (new != ref).any(-1).sum().item()
        assert not mismatch, f"{bits}-bit value={value}: {mismatch} different rows"
        report[f"{bits}-{value}"] = dict(rows=len(rows), different_rows=mismatch, old_ms=old_ms, hip_ms=hip_ms,
                                         speedup=statistics.median(old_ms) / statistics.median(hip_ms),
                                         sha256=hashlib.sha256(new.cpu().numpy().tobytes()).hexdigest())
    torch.manual_seed(1201)
    for n in (1, 8, 15, 16, 32, 576, 65536):
        v = torch.randn(n, 128, device="cuda")
        reference = v.std(-1, unbiased=False).clamp_min(1e-12)
        report[f"std{n}"] = int((native_hip.deviations(v) != reference).sum())
        assert report[f"std{n}"] == 0
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
