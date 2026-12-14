#!/usr/bin/env bash
# Run from the qualified gfx1201 foundation with an explicit HIP_VISIBLE_DEVICES.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
run=$(realpath "${1:?Pass the setup.sh build directory}")
cd "$root"
py="$run/env/bin/python"
export PATH="$run/env/bin:$PATH"
export PYTHONPATH="$run/test-deps:$run/extra:$root${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$run/cache/torch" TRITON_CACHE_DIR="$run/cache/triton"
export LD_PRELOAD="/opt/rocm/lib/libamd_smi.so${LD_PRELOAD:+:$LD_PRELOAD}"
# The repository's offline MATH grader uses an ANTLR release that imports
# typing.io, removed in Python 3.13. Patch only these isolated test packages.
"$py" -m pip install --no-deps --target "$run/test-deps" \
    word2number==1.1 latex2sympy2==1.9.1 antlr4-python3-runtime==4.7.2
"$py" - "$run/test-deps" <<'PY'
from pathlib import Path
import sys
for p in Path(sys.argv[1]).rglob("*.py"):
    source = p.read_bytes()
    fixed = source.replace(b"from typing.io import TextIO", b"from typing import TextIO")
    if fixed != source:
        p.write_bytes(fixed)
PY
bash scripts/run_tests.sh cpu --reports "$run/cpu"
"$py" -m pytest -q tests/test_encoders.py tests/test_kernel_{k4v4,k4v2,k2v2}.py tests/test_native_hip.py
for width in 44 42 22; do
    SEALKV_KBITS="${width:0:1}" SEALKV_VBITS="${width:1:1}" \
        "$py" -m pytest -qs tests/test_plugin_seal.py tests/test_fast_seal.py tests/test_plugin_release.py \
            tests/test_native_hip.py::test_pool_interoperability_and_middle_fields
done
