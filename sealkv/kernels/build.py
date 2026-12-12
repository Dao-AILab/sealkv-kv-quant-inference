"""Pre-builds the fused decode-kernel JIT extensions so a later import (or a benchmark, or a
served request) does not pay the compile time.

Usage::

    python -m sealkv.kernels.build [--all | --only k4v4,k4v2,k2v2] [--default-config-only]

On Radeon, the decoder targets warm the selected Radeon specializations for a real packed frame.
``--all`` (also the default) builds every kernel: ``k4v4``, ``k4v2``, ``k2v2`` and the prefill
``encoders``. ``--only`` restricts the build to a comma-separated subset of those names.
On CUDA, ``--default-config-only`` builds one template instantiation instead of fifteen, for a much shorter
build while iterating; pair it with ``SEALKV_CFG=32,2,12`` wherever the plugin then runs.
"""
from __future__ import annotations

import argparse
import importlib
import os
import time

import torch

_ALL = ("k4v4", "k4v2", "k2v2", "encoders")
_DEFS_ENV = {"k4v4": "SEALKV_K4V4_DEFS", "k4v2": "SEALKV_K4V2_DEFS", "k2v2": "SEALKV_K2V2_DEFS"}


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true",
                     help="build every kernel (the default when neither --all nor --only is given)")
    grp.add_argument("--only", default=None,
                     help=f"comma-separated subset of {_ALL}")
    ap.add_argument("--default-config-only", action="store_true",
                    help="build only the default (32, 2, 12) template instantiation "
                         "(adds -DSEALKV_ONLY_DEFAULT_CFG; pair with SEALKV_CFG=32,2,12 "
                         "wherever the built extension is then used)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    only = args.only if args.only is not None else ",".join(_ALL)
    names = [n.strip() for n in only.split(",") if n.strip()]
    unknown = [n for n in names if n not in _ALL]
    if unknown:
        raise SystemExit(f"--only: unknown kernel name(s) {unknown}; choose from {_ALL}")

    if args.default_config_only:
        for kernel, env_name in _DEFS_ENV.items():
            if kernel in names:
                extra = os.environ.get(env_name, "")
                if "-DSEALKV_ONLY_DEFAULT_CFG" not in extra:
                    os.environ[env_name] = (extra + " -DSEALKV_ONLY_DEFAULT_CFG").strip()

    for kernel in names:
        if kernel == "encoders":
            mod = importlib.import_module("sealkv.kernels.encoders")
            t0 = time.monotonic()
            from . import native_hip
            if native_hip.enabled() and mod.CTX == mod.CTX2 == 64:
                native_hip.module()
            else:
                mod.module()
                mod.module2()
            dt = time.monotonic() - t0
            print(f"sealkv.kernels.build: encoders built in {dt:.1f} s")
            continue
        mod = importlib.import_module(f"sealkv.kernels.{kernel}")
        t0 = time.monotonic()
        if torch.version.hip:
            bench = importlib.import_module(f"sealkv.bench.{kernel}")
            from sealkv.codebook import load_codebook
            inputs = bench.make_args(1, 416)
            mod.sealkv_decode(**inputs, codebook=load_codebook().to("cuda"))
            torch.cuda.synchronize()
            from .native_hip import backend
            print(f"sealkv.kernels.build: warmed {kernel} Radeon {backend()} decoder")
            continue
        built = mod.module()
        dt = time.monotonic() - t0
        so_path = getattr(built, "__file__", None)
        so_size = f"{os.path.getsize(so_path) / 1e6:.1f} MB" if so_path and os.path.exists(so_path) else "unknown"
        print(f"sealkv.kernels.build: {kernel} built in {dt:.1f} s ({so_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
