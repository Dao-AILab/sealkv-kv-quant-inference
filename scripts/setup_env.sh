#!/usr/bin/env bash
# Create the SealKV core environment (Linux x86_64, NVIDIA H100 / sm_90a, Python 3.12) and write env.sh.
#
# The venv holds torch 2.9.1+cu128, triton 3.5.1 and vLLM 0.16.0 (the versions the results were produced with), the benchmark
# dependencies, and an editable install of this repository. The CUDA kernels are compiled later, at first use, with
# the nvcc of --cuda-home and the host compiler recorded in env.sh; this script only checks that both are usable.
#
# Usage:
#   bash scripts/setup_env.sh [--venv DIR] [--exact] [--no-vllm] [--cuda-home DIR] [--hf-home DIR]
#                             [--skip-gpu-checks] [--check-only]
#
# Options:
#   --venv DIR          venv to create (default: <repo>/.venv); an existing venv at DIR is reused
#   --exact             install requirements/lock-core.txt, the exact 197-distribution set of the reference venv
#                       (default: requirements/core.txt, whose direct pins let pip resolve the rest)
#   --no-vllm           leave out vLLM (kernel, codec and CPU tests only; the vLLM plugin tests need it)
#   --cuda-home DIR     CUDA 12.8 toolkit (default: $CUDA_HOME, else /usr/local/cuda-12.8); build one with
#                       scripts/install_cuda.sh if the machine has none
#   --hf-home DIR       also export HF_HOME=DIR in env.sh (default: leave HF_HOME to the user)
#   --skip-gpu-checks   skip the FlashAttention-version check, which needs a visible H100
#   --check-only        run the toolkit and compiler checks, then exit without creating anything
#   -h, --help          print this help
#
# Environment: SEALKV_NVCC_CCBIN (host compiler for nvcc; default: the first of g++-14, g++-13, g++-12, g++-11 on
# PATH, else g++ if its major version is <= 14), SEALKV_ALLOW_ANY_CCBIN=1 (accept a newer host compiler; unsupported).
#
# The script fails, with a message that names the fix, when nvcc's CUDA version is not 12.8 (torch.version.cuda),
# when no host compiler with major version <= 14 is found, or when vLLM does not report FlashAttention 3.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "setup_env.sh: ERROR: $*" >&2; exit 1; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
EXACT=0
NO_VLLM=0
CUDA_DIR="${CUDA_HOME:-/usr/local/cuda-12.8}"
HFH=""
GPU_CHECKS=1
CHECK_ONLY=0
TORCH_CUDA="12.8"      # torch 2.9.1+cu128, pinned in requirements/core.txt and lock-core.txt
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV="${2:?--venv needs a directory}"; shift 2;;
    --venv=*) VENV="${1#*=}"; shift;;
    --exact) EXACT=1; shift;;
    --no-vllm) NO_VLLM=1; shift;;
    --cuda-home) CUDA_DIR="${2:?--cuda-home needs a directory}"; shift 2;;
    --cuda-home=*) CUDA_DIR="${1#*=}"; shift;;
    --hf-home) HFH="${2:?--hf-home needs a directory}"; shift 2;;
    --hf-home=*) HFH="${1#*=}"; shift;;
    --skip-gpu-checks) GPU_CHECKS=0; shift;;
    --check-only) CHECK_ONLY=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "setup_env.sh: unknown option '$1' (see --help)" >&2; exit 2;;
  esac
done

# ---- 1. preflight: CUDA toolkit ------------------------------------------------------------------------------------
[ -x "$CUDA_DIR/bin/nvcc" ] || die "no nvcc under --cuda-home $CUDA_DIR. Install a CUDA 12.8 toolkit, for example" \
  "with 'bash scripts/install_cuda.sh --prefix DIR', and pass --cuda-home DIR."
NVCC_REL="$("$CUDA_DIR/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
[ "$NVCC_REL" = "$TORCH_CUDA" ] || die "nvcc under $CUDA_DIR is CUDA $NVCC_REL, but torch 2.9.1 is built for CUDA" \
  "$TORCH_CUDA; the JIT-compiled kernels must use the same CUDA version. Point --cuda-home at a CUDA 12.8 toolkit" \
  "(bash scripts/install_cuda.sh --prefix DIR builds one without root)."
echo "[setup_env] CUDA toolkit: $CUDA_DIR (nvcc $NVCC_REL)"

# ---- 2. preflight: host compiler (nvcc 12.8 accepts g++ <= 14) -------------------------------------------------------
ccmajor() { "$1" -dumpversion 2>/dev/null | cut -d. -f1; }
CCBIN="${SEALKV_NVCC_CCBIN:-}"
if [ -n "$CCBIN" ]; then
  command -v "$CCBIN" >/dev/null || die "SEALKV_NVCC_CCBIN=$CCBIN is not an executable"
  CCBIN="$(command -v "$CCBIN")"
  v="$(ccmajor "$CCBIN")"
  if [ -z "$v" ] || [ "$v" -gt 14 ]; then
    [ "${SEALKV_ALLOW_ANY_CCBIN:-0}" = 1 ] || die "SEALKV_NVCC_CCBIN=$CCBIN is g++ $v; nvcc 12.8 needs g++ <= 14." \
      "Install g++-14 and set SEALKV_NVCC_CCBIN to it (SEALKV_ALLOW_ANY_CCBIN=1 overrides; unsupported)."
    echo "[setup_env] WARNING: using unsupported host compiler $CCBIN (g++ $v) because SEALKV_ALLOW_ANY_CCBIN=1"
  fi
else
  for c in g++-14 g++-13 g++-12 g++-11 g++; do
    p="$(command -v "$c" || true)"; [ -n "$p" ] || continue
    v="$(ccmajor "$p")"
    if [ -n "$v" ] && [ "$v" -le 14 ]; then CCBIN="$p"; break; fi
  done
  [ -n "$CCBIN" ] || die "no host C++ compiler with major version <= 14 on PATH (found: $(command -v g++ || echo none)" \
    "$( (command -v g++ >/dev/null && g++ -dumpversion) || true)). nvcc 12.8 rejects newer compilers; install g++-14" \
    "(Ubuntu: apt install g++-14) or set SEALKV_NVCC_CCBIN to a g++ <= 14."
fi
echo "[setup_env] host compiler for nvcc: $CCBIN (g++ $(ccmajor "$CCBIN"))"
if [ "$CHECK_ONLY" = 1 ]; then echo "[setup_env] --check-only: toolkit and compiler checks passed"; exit 0; fi

# ---- 3. venv and packages -----------------------------------------------------------------------------------------
UV="$(command -v uv || true)"
if [ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ]; then UV="$HOME/.local/bin/uv"; fi
[ -n "$UV" ] || die "uv is required (https://docs.astral.sh/uv/getting-started/installation/)"
if [ "$EXACT" = 1 ]; then REQ="$ROOT/requirements/lock-core.txt"; else REQ="$ROOT/requirements/core.txt"; fi
REQ_USED="$REQ"
if [ "$NO_VLLM" = 1 ]; then
  REQ_USED="$(mktemp)"
  grep -v -i -E '^vllm==' "$REQ" > "$REQ_USED"
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "[setup_env] creating venv $VENV (Python 3.12)"
  "$UV" venv --python 3.12 "$VENV"
fi
PY="$VENV/bin/python"
echo "[setup_env] installing $(basename "$REQ")$([ "$NO_VLLM" = 1 ] && echo ' without vllm')"
if [ "$EXACT" = 1 ]; then
  # lock-core.txt already pins the full 197-distribution closure. Some pins sit outside their dependents'
  # declared ranges (datasets==5.0.0 declares fsspec<=2026.4.0, but the lock pins fsspec 2026.7.0), which a
  # strict resolver refuses. --no-deps installs the pins exactly as locked.
  "$UV" pip install --python "$PY" --no-deps -r "$REQ_USED"
else
  "$UV" pip install --python "$PY" -r "$REQ_USED"
fi
echo "[setup_env] installing this repository in editable mode"
"$UV" pip install --python "$PY" --no-deps -e "$ROOT"
[ "$REQ_USED" != "$REQ" ] && rm -f "$REQ_USED"

# ---- 4. env.sh ------------------------------------------------------------------------------------------------------
C="$ROOT/.cache"
{
  echo "# Generated by scripts/setup_env.sh on $(date -u +%Y-%m-%d). Source it before using SealKV: source env.sh"
  echo "source \"$VENV/bin/activate\""
  echo "export CUDA_HOME=\"$CUDA_DIR\""
  echo "export PATH=\"\$CUDA_HOME/bin:\$PATH\""
  echo "export SEALKV_NVCC_CCBIN=\"$CCBIN\""
  echo "# Caches stay inside the repository (git-ignored) unless already set. The JIT .so files are specific to the"
  echo "# torch ABI: never share TORCH_EXTENSIONS_DIR with another torch version or with a concurrent build."
  for kv in TORCH_EXTENSIONS_DIR=torch_extensions TRITON_CACHE_DIR=triton VLLM_CACHE_ROOT=vllm XDG_CACHE_HOME=xdg \
            TORCHINDUCTOR_CACHE_DIR=inductor FLASHINFER_WORKSPACE_BASE=flashinfer TVM_FFI_CACHE_DIR=tvm-ffi \
            NLTK_DATA=nltk MPLCONFIGDIR=mpl TMPDIR=tmp; do
    echo "export ${kv%%=*}=\"\${${kv%%=*}:-$C/${kv#*=}}\""
  done
  [ -n "$HFH" ] && echo "export HF_HOME=\"$HFH\""
  echo "# vLLM's inter-process ZMQ sockets are plain filesystem paths capped at 107 bytes"
  echo "# (sizeof(sockaddr_un.sun_path)); TMPDIR above is under this checkout and can easily be too deep"
  echo "# for that (an EFS mount, a CI workspace, a nested project folder), so point vLLM's own socket"
  echo "# directory at a short, fixed, checkout-specific path under /tmp instead of TMPDIR."
  IPC_TAG="$(printf '%s' "$ROOT" | cksum | cut -d' ' -f1)"
  echo "export VLLM_RPC_BASE_PATH=\"\${VLLM_RPC_BASE_PATH:-/tmp/sealkv-ipc-$IPC_TAG}\""
  echo "# Keep the tree free of __pycache__."
  echo "export PYTHONDONTWRITEBYTECODE=1"
  echo "mkdir -p \"\$TORCH_EXTENSIONS_DIR\" \"\$TRITON_CACHE_DIR\" \"\$VLLM_CACHE_ROOT\" \"\$XDG_CACHE_HOME\" \\"
  echo "  \"\$TORCHINDUCTOR_CACHE_DIR\" \"\$FLASHINFER_WORKSPACE_BASE\" \"\$TVM_FFI_CACHE_DIR\" \"\$NLTK_DATA\" \"\$MPLCONFIGDIR\" \"\$TMPDIR\" \"\$VLLM_RPC_BASE_PATH\""
} > "$ROOT/env.sh"
echo "[setup_env] wrote $ROOT/env.sh"

# ---- 5. post-install checks -----------------------------------------------------------------------------------------
# shellcheck disable=SC1091
source "$ROOT/env.sh"
"$PY" - "$TORCH_CUDA" "$NO_VLLM" <<'PY'
import sys
import torch, triton
want_cuda, no_vllm = sys.argv[1], sys.argv[2] == "1"
print(f"[setup_env] torch {torch.__version__} (CUDA {torch.version.cuda}) | triton {triton.__version__}", end="")
if not no_vllm:
    import vllm
    print(f" | vllm {vllm.__version__}", end="")
print()
if torch.version.cuda != want_cuda:
    sys.exit(f"setup_env.sh: ERROR: torch reports CUDA {torch.version.cuda}, expected {want_cuda}; "
             "the installed torch wheel is not the cu128 build")
PY
if [ "$EXACT" = 1 ]; then
  "$PY" - "$REQ" "$NO_VLLM" <<'PY'
import re, sys
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
lock = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if line and not line.startswith("#"):
        name, ver = line.split("==")
        lock[norm(name)] = ver
if sys.argv[2] == "1":
    lock.pop("vllm", None)
have = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
have.pop("sealkv", None)
missing = sorted(set(lock) - set(have))
wrong = sorted(n for n in lock if n in have and have[n] != lock[n])
extra = sorted(set(have) - set(lock))
print(f"[setup_env] lock check: {len(lock)} pinned, {len(have)} installed (+ editable sealkv); "
      f"missing {len(missing)}, different {len(wrong)}, extra {len(extra)}")
for n in missing: print(f"  missing  {n}=={lock[n]}")
for n in wrong: print(f"  differs  {n}: installed {have[n]}, lock {lock[n]}")
for n in extra: print(f"  extra    {n}=={have[n]}")
if (missing or wrong) and sys.argv[2] != "1":
    sys.exit("setup_env.sh: ERROR: the venv does not match requirements/lock-core.txt")
PY
fi
if [ "$NO_VLLM" = 0 ] && [ "$GPU_CHECKS" = 1 ]; then
  FA="$("$PY" -c 'from vllm.v1.attention.backends.fa_utils import get_flash_attn_version as g; print(g())' 2>/dev/null | tail -1 || true)"
  echo "[setup_env] FlashAttention version used by vLLM: ${FA:-unknown}"
  [ "$FA" = 3 ] || die "vLLM reports FlashAttention version '${FA:-unknown}', expected 3. FA3 needs a visible H100" \
    "(check CUDA_VISIBLE_DEVICES) and torch 2.9.1; a different torch silently falls back to FA2, which changes" \
    "accuracy. On a machine without a GPU, rerun with --skip-gpu-checks."
elif [ "$NO_VLLM" = 0 ]; then
  echo "[setup_env] FlashAttention check skipped (--skip-gpu-checks)"
fi
echo "[setup_env] done. Next: source env.sh && scripts/run_tests.sh cpu"
