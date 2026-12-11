"""JIT build helper shared by the decode-kernel loaders and the prefill encoder loader: the
build-cache directory, the host-compiler check, and the nvcc and host flags.

Every loader passes ``-allow-unsupported-compiler`` to nvcc, because CUDA 12.8 does not officially
support g++ newer than 14. With that flag nvcc accepts a newer g++ without complaint and may generate
wrong code, so the build refuses unless a host compiler at or below g++-14 is chosen. The
compiler comes from ``SEALKV_NVCC_CCBIN``, else the first of ``g++-14``/``g++-13``/``g++-12``
on ``PATH``, else a default ``g++`` of major version 14 or lower. ``SEALKV_ALLOW_ANY_CCBIN=1``
turns the check off.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.cpp_extension import load

from . import _env

_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc"


def csrc_path(name: str) -> str:
    """Absolute path of a shipped ``.cu`` file under ``sealkv/csrc/`` by file name."""
    path = _CSRC_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"sealkv/csrc/{name} is not part of this release tree ({path})")
    return str(path)


def cache_dir(name: str) -> str:
    """Where a JIT extension named ``name`` is built and cached: ``TORCH_EXTENSIONS_DIR`` if
    the caller has set it (each of the three kernels still gets its own sub-directory, so two
    extensions never share a build directory), else ``SEALKV_CACHE_DIR``, else
    ``~/.cache/sealkv/torch_extensions/<torch version>``."""
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if not root:
        root = os.environ.get("SEALKV_CACHE_DIR")
    if not root:
        root = os.path.join(os.path.expanduser("~"), ".cache", "sealkv", "torch_extensions",
                            torch.__version__)
    return os.path.join(root, name)


def _gxx_major(path: str) -> "int | None":
    try:
        out = subprocess.run([path, "-dumpversion"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        return int(out.stdout.strip().split(".")[0])
    except ValueError:
        return None


_CCBIN_MESSAGE = (
    "sealkv.kernels._build: no host compiler at or below g++-14 was found (nvcc 12.8 passes "
    "-allow-unsupported-compiler for every build, which means a newer default g++ would build "
    "silently WRONG code instead of refusing outright). Install g++-14 (or older) and either "
    "put it first on PATH as one of g++-14/g++-13/g++-12, or point SEALKV_NVCC_CCBIN at its "
    "path directly. To build anyway with whatever g++ is on PATH (unsupported, for experts), "
    "set SEALKV_ALLOW_ANY_CCBIN=1. Found on PATH: g++ -dumpversion = {found!r}."
)


def resolve_ccbin() -> str:
    """The ``-ccbin`` path to pass to nvcc. See the module docstring for the rule."""
    explicit = os.environ.get("SEALKV_NVCC_CCBIN")
    if explicit:
        return explicit
    if _env.flag("SEALKV_ALLOW_ANY_CCBIN", False):
        found = shutil.which("g++")
        if not found:
            raise RuntimeError("SEALKV_ALLOW_ANY_CCBIN=1 but no g++ is on PATH")
        return found
    for candidate in ("g++-14", "g++-13", "g++-12"):
        found = shutil.which(candidate)
        if found:
            return found
    found = shutil.which("g++")
    major = _gxx_major(found) if found else None
    if found and major is not None and major <= 14:
        return found
    raise RuntimeError(_CCBIN_MESSAGE.format(found=major if found else "no g++ on PATH"))


def _check_matching_cuda() -> None:
    """Refuses when nvcc's own CUDA version does not match the CUDA torch was built
    against -- a mismatch here means the extension would be built against a different
    runtime than the one the rest of the process links."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        cuda_home = os.environ.get("CUDA_HOME", "")
        candidate = os.path.join(cuda_home, "bin", "nvcc")
        nvcc = candidate if os.path.exists(candidate) else None
    if not nvcc:
        return  # let torch's own extension loader raise its own, clearer error
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return
    torch_cuda = torch.version.cuda
    if torch_cuda and out.returncode == 0 and torch_cuda not in out.stdout:
        raise RuntimeError(
            f"sealkv.kernels._build: nvcc's CUDA version does not match torch.version.cuda "
            f"({torch_cuda!r}); rebuild against a matching CUDA 12.8 toolkit. nvcc --version "
            f"reported: {out.stdout.strip()!r}"
        )


def load_extension(name: str, sources: Sequence[str], defs_env: str):
    """Compiles (or returns the already-cached) JIT extension ``name`` from ``sources``.

    ``defs_env`` names the environment variable (``SEALKV_K4V4_DEFS``,
    ``SEALKV_K4V2_DEFS`` or ``SEALKV_K2V2_DEFS``) whose value, split on whitespace, is appended
    to the nvcc invocation as extra flags -- for example
    ``SEALKV_K4V4_DEFS="-DSEALKV_ONLY_DEFAULT_CFG"`` for a single-instantiation debug build.
    ``SEALKV_BUILD_VERBOSE=1`` prints the full JIT build log.
    """
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        if arch != "gfx1201":
            raise RuntimeError(f"SealKV HIP encoders require gfx1201, found {arch}")
        if name not in {"sealkv_encode_k4", "sealkv_encode_2bit"}:
            raise ValueError(f"{name} uses the Triton decoder on Radeon")
        # hipify emits a sibling .hip file. Give it an immutable copy outside
        # the package so a read-only installation can be shared by workers.
        source = Path(sources[0])
        # Translate the shared intrinsics along with the translation unit.
        # hipify's header discovery otherwise depends on the caller's cwd.
        header = source.with_name("encoder_intrinsics.h").read_bytes()
        content = source.read_bytes().replace(b'#include "encoder_intrinsics.h"', header)
        defs = os.environ.get(defs_env, "").split()
        digest = hashlib.sha256(content)
        for flag in defs:
            digest.update(b"\0" + flag.encode())
        build_dir = Path(cache_dir(name)) / (
            f"{sys.implementation.cache_tag}-{torch.__version__}-{torch.version.hip}-{arch}"
        ) / digest.hexdigest()[:16]
        build_dir.mkdir(parents=True, exist_ok=True)
        staged = build_dir / source.name
        if not staged.exists():
            with tempfile.NamedTemporaryFile(dir=build_dir, delete=False) as f:
                f.write(content)
            os.replace(f.name, staged)
        return load(name=name, sources=[str(staged)], build_directory=str(build_dir),
                    extra_cuda_cflags=["-O3", f"--offload-arch={arch}", "-ffp-contract=off",
                                       *defs],
                    verbose=_env.flag("SEALKV_BUILD_VERBOSE", False))
    if os.environ.get("SEALKV_SKIP_CUDA_CHECK") != "1":   # B300 (sm_103): nvcc 12.9 vs torch cu128
        _check_matching_cuda()
    ccbin = resolve_ccbin()
    build_dir = cache_dir(name)
    os.makedirs(build_dir, exist_ok=True)
    cuda_flags = [
        "-O3", "-std=c++17", os.environ.get("SEALKV_GENCODE", "-gencode=arch=compute_90a,code=sm_90a"),
        "--ptxas-options=-v", "-lineinfo", "-allow-unsupported-compiler",
        f"-ccbin={ccbin}",
    ]
    cuda_flags += os.environ.get(defs_env, "").split()
    return load(
        name=name,
        sources=list(sources),
        extra_cuda_cflags=cuda_flags,
        extra_cflags=["-O3", "-std=c++17"],
        verbose=_env.flag("SEALKV_BUILD_VERBOSE", False),
        build_directory=build_dir,
    )
