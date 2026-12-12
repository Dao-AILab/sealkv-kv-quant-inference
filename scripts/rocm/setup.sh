#!/usr/bin/env bash
# Run inside the locked ROCm 10.1 R9700 foundation. Argument is a project-owned build directory.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
run=$(realpath -m "${1:?Pass a project build directory}")
mkdir -p "$run"
cd "$root"
python - <<'PY'
import sys, torch, triton
assert sys.version_info[:3] == (3, 13, 13), sys.version
assert torch.__version__ == "2.14.0+rocm10.1.0", torch.__version__
assert torch.version.hip == "7.16.26385" and triton.__version__ == "3.8.0"
assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1201"
PY
base_packages=$(python -c 'import site; print(site.getsitepackages()[0])')
python -m venv --system-site-packages "$run/env"
py="$run/env/bin/python"
export PATH="$run/env/bin:$PATH"
site_dir=$("$py" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$base_packages" > "$site_dir/foundation.pth"
printf '%s\n' /opt/rocm/share/amd_smi > "$site_dir/amd_smi.pth"
"$py" -m pip install -r scripts/rocm/requirements-foundation.txt
"$py" -m pip install --no-deps --target "$run/extra" numpy==2.2.6 llvmlite==0.44.0 numba==0.61.2
src="$run/vllm"
commit=89a77b10846fd96273cce78d86d2556ea582d26e
if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 --branch v0.16.0 https://github.com/vllm-project/vllm.git "$src"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]]
patch="$root/scripts/rocm/vllm-0.16.0-rocm10.patch"
if ! git -C "$src" apply -R --check "$patch" 2>/dev/null; then
    git -C "$src" apply "$patch"
fi
export CXX=/opt/rocm/llvm/bin/clang++ HIPCXX=/opt/rocm/llvm/bin/clang++
export CMAKE_PREFIX_PATH=/opt/rocm PYTORCH_ROCM_ARCH=gfx1201
export PYTHONPATH="$run/extra:$root${PYTHONPATH:+:$PYTHONPATH}"
export LD_PRELOAD="/opt/rocm/lib/libamd_smi.so${LD_PRELOAD:+:$LD_PRELOAD}"
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.16.0 "$py" -m pip install --no-build-isolation --no-deps -e "$src"
cmake -S "$src" -B "$run/vllm-build" -G Ninja -DVLLM_TARGET_DEVICE=rocm \
  -DVLLM_PYTHON_EXECUTABLE="$py" -DCMAKE_INSTALL_PREFIX="$src" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_BUILD_TYPE=Release -DHIP_FOUND=ON
components=(_C _moe_C _rocm_C cumem_allocator)
cmake --build "$run/vllm-build" --target "${components[@]}" -j "${MAX_JOBS:-8}"
for component in "${components[@]}"; do
    cmake --install "$run/vllm-build" --component "$component"
done
"$py" -m pip install --no-build-isolation --no-deps -e "$root"
export TORCH_EXTENSIONS_DIR="$run/cache/torch" TRITON_CACHE_DIR="$run/cache/triton"
"$py" -m sealkv.kernels.build --all
"$py" -c 'import torch,vllm._C,vllm._rocm_C; from vllm.platforms import current_platform; assert current_platform.is_rocm(); print(torch.ops._C.silu_and_mul)'
