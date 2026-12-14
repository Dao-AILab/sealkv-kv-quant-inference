#!/usr/bin/env bash
# Run in the project ROCm environment, with one explicitly visible gfx1201.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
dest=$(realpath -m "${1:?Pass an output directory for the wheel and logs}")
mkdir -p "$dest"
work=$(mktemp -d "$dest/qualify.XXXXXX")
export SOURCE_DATE_EPOCH=1704067200
python -m pip wheel --no-deps --no-build-isolation "$repo" -w "$work/wheels"
wheel=$(find "$work/wheels" -name 'sealkv-*.whl' -print -quit)
python -m pip install --no-deps --target "$work/site" "$wheel"
cd "$work"
export WHEEL_SITE="$work/site" PYTHONPATH="$work/site"
export TORCH_EXTENSIONS_DIR="$work/cache" SEALKV_RADEON_BACKEND=hip
check() {
    python - <<'PY'
import json
import os
from pathlib import Path

import torch
import sealkv
from sealkv.bench.k4v4 import make_args
from sealkv.codebook import load_codebook
from sealkv.kernels import k4v4, native_hip

assert Path(sealkv.__file__).is_relative_to(os.environ["WHEEL_SITE"])
data = make_args(1, 416)
cb = load_codebook().cuda()
out = torch.empty_like(data["q"])
op, lse, _ = k4v4.alloc_workspace(1, 8, 4, device=out.device)
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
def run():
    k4v4.sealkv_decode(**data, codebook=cb, out=out, op=op, lse=lse)
with torch.cuda.stream(stream):
    run()
    initial = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    data["q"].neg_()
    graph.replay()
    replayed = out.clone()
    run()
    assert out.isfinite().all() and torch.equal(out, replayed) and not torch.equal(out, initial)
    print(json.dumps(dict(pid=os.getpid(), package=sealkv.__file__, library=native_hip.module().__file__,
                          stream=stream.cuda_stream, graph=True)))
PY
}
check > first.log 2>&1 &
first_pid=$!
check > second.log 2>&1 &
second_pid=$!
first_rc=0
wait "$first_pid" || first_rc=$?
wait "$second_pid"
test "$first_rc" -eq 0
python -m sealkv.kernels.build --all > prewarm.log 2>&1
sha256sum "$wheel" > wheel.sha256
cat wheel.sha256
