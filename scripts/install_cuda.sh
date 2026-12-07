#!/usr/bin/env bash
# Assemble a CUDA 12.8 toolkit (nvcc 12.8.93) from NVIDIA's redistributable archives, without root.
#
# The SealKV kernels are compiled at first use by torch.utils.cpp_extension, which needs nvcc 12.8 (the CUDA version
# of torch 2.9.1+cu128) under CUDA_HOME. A machine that already has a CUDA 12.8 toolkit does not need this script.
# The script downloads the archives listed in requirements/cuda-toolkit.txt, checks each SHA-256, and builds the
# layout the tests expect: bin/ and nvvm/ of the nvcc archive, one merged include/ (runtime, nvcc and CCCL
# headers) and lib64/ with libcudart 12.8.90.
#
# Usage:
#   bash scripts/install_cuda.sh --prefix DIR [--with-sanitizer] [--ccbin PATH] [--skip-check] [--force]
#
# Options:
#   --prefix DIR       where the toolkit is assembled (required; afterwards use CUDA_HOME=DIR)
#   --with-sanitizer   also install NVIDIA compute-sanitizer 12.8.93 (used by scripts/run_sanitizer.sh)
#   --ccbin PATH       host C++ compiler for the check kernel (default: $SEALKV_NVCC_CCBIN, else the first of
#                      g++-14, g++-13, g++-12, g++-11 on PATH, else g++ if its major version is <= 14)
#   --skip-check       do not compile and run the one-kernel check at the end
#   --force            rebuild into a non-empty DIR (its bin/, nvvm/, include/, lib64/ are replaced)
#   -h, --help         print this help
#
# Needs curl (or wget), tar with xz support and sha256sum. Network access is needed once, to
# https://developer.download.nvidia.com/compute/cuda/redist/.
# Alternative: NVIDIA's CUDA 12.8 runfile (cuda_12.8.*_linux.run from developer.nvidia.com), run as
# `sh <runfile> --silent --toolkit --toolkitpath=DIR`; it installs no driver. Either toolkit works with
# scripts/setup_env.sh --cuda-home DIR. (NVIDIA's PyPI wheel nvidia-cuda-nvcc-cu12 is not enough: it ships
# ptxas and nvvm only, without the nvcc driver.)
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_URL="https://developer.download.nvidia.com/compute/cuda/redist"
PINS="$ROOT/requirements/cuda-toolkit.txt"
PREFIX=""
WITH_SAN=0
CCBIN="${SEALKV_NVCC_CCBIN:-}"
CHECK=1
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2;;
    --prefix=*) PREFIX="${1#*=}"; shift;;
    --with-sanitizer) WITH_SAN=1; shift;;
    --ccbin) CCBIN="${2:?--ccbin needs a path}"; shift 2;;
    --ccbin=*) CCBIN="${1#*=}"; shift;;
    --skip-check) CHECK=0; shift;;
    --force) FORCE=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "install_cuda.sh: unknown option '$1' (see --help)" >&2; exit 2;;
  esac
done
[ -n "$PREFIX" ] || { echo "install_cuda.sh: --prefix DIR is required (see --help)" >&2; exit 2; }
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || {
  echo "install_cuda.sh: the pinned archives are for Linux x86_64 only; use NVIDIA's runfile instead" >&2; exit 2; }
for t in tar sha256sum xz; do
  command -v "$t" >/dev/null || { echo "install_cuda.sh: '$t' is required but not on PATH" >&2; exit 2; }
done
if command -v curl >/dev/null; then FETCH=(curl -fsSL --retry 3 -o); elif command -v wget >/dev/null; then
  FETCH=(wget -q -O); else echo "install_cuda.sh: curl or wget is required" >&2; exit 2; fi

mkdir -p "$PREFIX"
PREFIX="$(cd "$PREFIX" && pwd)"
if [ "$FORCE" = 0 ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
  echo "install_cuda.sh: $PREFIX is not empty; pass --force to rebuild it" >&2; exit 2
fi

# ---- 1. download, verify and unpack the pinned archives into PREFIX/redist/<component> ---------------------------
COMPONENTS=(cuda_nvcc cuda_cudart cuda_cccl)
[ "$WITH_SAN" = 1 ] && COMPONENTS+=(cuda_sanitizer_api)
DL="$PREFIX/.download"
rm -rf "$DL" "$PREFIX/redist"
mkdir -p "$DL" "$PREFIX/redist"
for comp in "${COMPONENTS[@]}"; do
  line="$(grep -E "^$comp[[:space:]]" "$PINS" || true)"
  [ -n "$line" ] || { echo "install_cuda.sh: $comp is not pinned in $PINS" >&2; exit 1; }
  read -r _ ver rel sha <<< "$line"
  f="$DL/$(basename "$rel")"
  echo "[install_cuda] $comp $ver: downloading $(basename "$rel")"
  "${FETCH[@]}" "$f" "$BASE_URL/$rel"
  got="$(sha256sum "$f" | cut -d' ' -f1)"
  [ "$got" = "$sha" ] || { echo "install_cuda.sh: SHA-256 mismatch for $(basename "$rel"): got $got, pinned $sha" >&2; exit 1; }
  mkdir -p "$PREFIX/redist/$comp"
  tar -xJf "$f" -C "$PREFIX/redist/$comp" --strip-components=1
done
rm -rf "$DL"
R="$PREFIX/redist"
for d in cuda_nvcc/bin cuda_nvcc/nvvm cuda_nvcc/include cuda_cudart/include cuda_cudart/lib cuda_cccl/include; do
  [ -d "$R/$d" ] || { echo "install_cuda.sh: expected $R/$d after unpacking; archive layout changed?" >&2; exit 1; }
done

# ---- 2. assemble the toolkit layout -------------------------------------------------------------------------------
# nvcc derives its TOP directory from the real path of its own binary (nvcc.profile: TOP = $(_HERE_)/..) and adds
# -I$(TOP)/include and -L$(TOP)/lib64, so bin/ and nvvm/ are copied (not linked) into PREFIX; include/ is one merged
# copy of the runtime, nvcc and CCCL headers.
rm -rf "$PREFIX/bin" "$PREFIX/nvvm" "$PREFIX/include" "$PREFIX/lib64" "$PREFIX/compute-sanitizer"
cp -a "$R/cuda_nvcc/bin" "$PREFIX/bin"
cp -a "$R/cuda_nvcc/nvvm" "$PREFIX/nvvm"
mkdir -p "$PREFIX/include"
cp -a "$R/cuda_cudart/include/." "$PREFIX/include/"
cp -a "$R/cuda_nvcc/include/." "$PREFIX/include/"
cp -a "$R/cuda_cccl/include/." "$PREFIX/include/"
cp -a "$R/cuda_cudart/lib" "$PREFIX/lib64"
if [ -f "$R/cuda_nvcc/LICENSE" ]; then cp -a "$R/cuda_nvcc/LICENSE" "$PREFIX/LICENSE"; fi
if [ "$WITH_SAN" = 1 ]; then
  [ -x "$R/cuda_sanitizer_api/compute-sanitizer/compute-sanitizer" ] || {
    echo "install_cuda.sh: compute-sanitizer binary not found in the sanitizer archive" >&2; exit 1; }
  cp -a "$R/cuda_sanitizer_api/compute-sanitizer" "$PREFIX/compute-sanitizer"
  ln -sfn ../compute-sanitizer/compute-sanitizer "$PREFIX/bin/compute-sanitizer"
fi
rm -rf "$R"

NVV="$("$PREFIX/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\), V\([0-9.]*\).*/\1 \2/p')"
[ "${NVV%% *}" = "12.8" ] || { echo "install_cuda.sh: assembled nvcc reports '$NVV', expected release 12.8" >&2; exit 1; }
{
  echo "# CUDA toolkit assembled by scripts/install_cuda.sh on $(date -u +%Y-%m-%d) from $BASE_URL"
  echo "nvcc_release=${NVV%% *} nvcc_version=${NVV##* }"
  for comp in "${COMPONENTS[@]}"; do grep -E "^$comp[[:space:]]" "$PINS" | tr -s ' '; done
  grep -h 'define CCCL_VERSION' "$PREFIX/include/cuda/std/__cccl/version.h" 2>/dev/null || true
} > "$PREFIX/TOOLKIT_MANIFEST.txt"
echo "[install_cuda] assembled CUDA ${NVV%% *} (nvcc ${NVV##* }) in $PREFIX"

# ---- 3. one-kernel check ------------------------------------------------------------------------------------------
if [ "$CHECK" = 1 ]; then
  if [ -z "$CCBIN" ]; then
    for c in g++-14 g++-13 g++-12 g++-11 g++; do
      p="$(command -v "$c" || true)"; [ -n "$p" ] || continue
      v="$("$p" -dumpversion | cut -d. -f1)"
      if [ "$v" -le 14 ]; then CCBIN="$p"; break; fi
    done
  fi
  [ -n "$CCBIN" ] || { echo "install_cuda.sh: no host compiler with major version <= 14 for the check;" \
    "install g++-14 or pass --ccbin (nvcc 12.8 rejects newer compilers)" >&2; exit 1; }
  T="$(mktemp -d)"
  trap 'rm -rf "$T"' EXIT
  cat > "$T/check.cu" <<'CU'
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
__global__ void k(const __nv_bfloat16* x, float* out) {
  using R = cub::BlockReduce<float, 128>;
  __shared__ typename R::TempStorage tmp;
  float s = R(tmp).Sum(__bfloat162float(x[threadIdx.x]));
  if (threadIdx.x == 0) *out = s;
}
int main() {
  __nv_bfloat16 h[128]; for (int i = 0; i < 128; ++i) h[i] = __float2bfloat16(1.0f);
  __nv_bfloat16* d; float* o; float r = 0.f;
  if (cudaMalloc(&d, sizeof(h)) != cudaSuccess || cudaMalloc(&o, sizeof(float)) != cudaSuccess) {
    std::printf("NO_DEVICE\n"); return 3; }
  cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
  k<<<1, 128>>>(d, o);
  cudaError_t e = cudaMemcpy(&r, o, sizeof(float), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) { std::printf("CUDA_ERROR %s\n", cudaGetErrorString(e)); return 1; }
  std::printf(r == 128.f ? "KERNEL_OK sum=%.1f\n" : "KERNEL_WRONG sum=%.1f\n", r);
  return r == 128.f ? 0 : 1;
}
CU
  echo "[install_cuda] compiling the check kernel for sm_90a with host compiler $CCBIN"
  # -isystem as torch.utils.cpp_extension passes it: with glibc >= 2.41, CUDA 12.8's crt/math_functions.h declares
  # cospi/sinpi/rsqrt with an exception specification that differs from glibc's, which the CUDA front end reports
  # as an error unless the CUDA headers are system headers.
  "$PREFIX/bin/nvcc" -std=c++17 -isystem "$PREFIX/include" -gencode arch=compute_90a,code=sm_90a -ccbin "$CCBIN" \
    "$T/check.cu" -o "$T/check" -Xlinker -rpath="$PREFIX/lib64"
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    set +e; OUT="$("$T/check" 2>&1)"; rc=$?; set -e
    echo "[install_cuda] check kernel: $OUT"
    if [ "$rc" = 3 ]; then
      echo "[install_cuda] no visible device (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES-}'): compiled only"
    elif [ "$rc" != 0 ]; then
      echo "install_cuda.sh: the check kernel failed; is the driver recent enough for CUDA 12.8 and is the GPU an H100?" >&2
      exit 1
    fi
  else
    echo "[install_cuda] no NVIDIA driver found: the check kernel was compiled but not run"
  fi
fi
echo "[install_cuda] done. Next: bash scripts/setup_env.sh --cuda-home $PREFIX"
