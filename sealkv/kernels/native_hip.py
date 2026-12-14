"""Build the gfx1201 HIP sources without CUDA translation. All launches use the caller's stream."""
import hashlib
import importlib.util
import operator
import os
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import torch

from ._build import cache_dir


@lru_cache(maxsize=None)
def _device_default(device):
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    return "hip" if arch == "gfx1201" else "reference"


def backend():
    mode = os.environ.get("SEALKV_RADEON_BACKEND")
    if mode is None:
        if torch.version.hip and (torch.cuda.is_initialized() or torch.cuda.is_available()):
            return _device_default(torch.cuda.current_device())
        return "reference"
    if mode not in ("reference", "hip", "hip-direct"):
        raise ValueError(f"Unknown SEALKV_RADEON_BACKEND={mode!r}")
    return mode


def enabled():
    return bool(torch.version.hip) and backend() != "reference"


@lru_cache(maxsize=1)
def module():
    import fcntl  # The Linux HIP build is the only path that needs a POSIX lock.

    root = Path(__file__).resolve().parents[1] / "csrc" / "rocm"
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx1201":
        raise RuntimeError(f"The native SealKV HIP module requires gfx1201, found {arch}")
    rocm = Path(os.environ.get("ROCM_HOME", "/opt/rocm"))
    hipcc = str(rocm / "bin" / "hipcc") if (rocm / "bin/hipcc").exists() else shutil.which("hipcc")
    if not hipcc:
        raise RuntimeError("hipcc is required to build the native SealKV extension")
    flags = [f"--rocm-path={rocm}", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", f"--offload-arch={arch}",
             "-I" + sysconfig.get_path("include"), "-I" + str(Path(torch.__file__).parent / "include")]
    files = sorted(f for f in root.iterdir() if f.suffix in {".cpp", ".hip", ".h"})
    key = hashlib.sha256()
    for value in (sys.implementation.cache_tag, str(torch.__version__), str(torch.version.hip), hipcc,
                  subprocess.check_output([hipcc, "--version"], text=True), *flags):
        key.update(value.encode() + b"\0")
    for source in files:
        key.update(source.name.encode() + b"\0" + source.read_bytes())
    path = Path(cache_dir("sealkv_native_hip")) / key.hexdigest()[:24]
    path.mkdir(exist_ok=True, parents=True)
    lib = path / "_sealkv_native_hip.so"
    with (path / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.is_file():
            with tempfile.TemporaryDirectory(dir=path) as tmp:
                target = Path(tmp) / lib.name
                subprocess.run([hipcc, *flags, *(str(f) for f in files if f.suffix != ".h"),
                                "-o", str(target)], check=True)
                os.replace(target, lib)
    spec = importlib.util.spec_from_file_location("_sealkv_native_hip", lib)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def launch(name, tensors, sizes, factor=1.0):
    device = tensors[0].device
    if device.type != "cuda" or any(t is not None and t.device != device for t in tensors):
        raise ValueError(f"{name} expects tensors on a single HIP device")
    with torch.cuda.device(device):
        getattr(module(), name)([t.data_ptr() if t is not None else 0 for t in tensors],
                                sizes, factor, torch.cuda.current_stream(device).cuda_stream)


def encode(x, cb, bits, value=False, *, std=None, codes=None, scales=None, rin=1, rout=1,
           lengths=None, slots=None, row_offset=0):
    """Row-major input, strided prefill destination or device-indexed per-layer pool."""
    rows = x.numel() // 128
    if x.shape[-1] != 128 or not x.is_contiguous() or cb.numel() != 1024 or not cb.is_floating_point():
        raise ValueError("Expected contiguous D128 rows and a floating 1024-entry codebook")
    if bits not in (2, 4):
        raise ValueError("Expected a 2/4-bit trellis")
    if cb.dtype not in (torch.bfloat16, torch.float16):
        cb = cb.to(torch.float16)
    cb = cb.contiguous()
    if rin < 1 or rout < 1 or rows % rin or row_offset < 0 or row_offset + rin > rout:
        raise ValueError("Invalid prefill destination row mapping")
    normalized = std is None
    if x.dtype != (torch.float16 if normalized else torch.float32):
        raise ValueError("Expected FP16 normalized rows or FP32 residuals")
    if codes is None:
        codes = torch.empty((rows, bits * 4), dtype=torch.int32, device=x.device)
    if codes.dtype != torch.int32 or not codes.is_contiguous():
        raise ValueError("Packed codes must be contiguous int32")
    if slots is None:
        if codes.numel() < (rows // rin) * rout * bits * 4:
            raise ValueError("Packed code destination is too small")
    elif (codes.ndim != 5 or x.ndim != 4 or codes.shape[-2:] != (rout, bits * 4)
          or codes.shape[0] != x.shape[0] or codes.shape[2] != x.shape[2]
          or slots.dtype != torch.int32 or slots.numel() < x.shape[1] or not slots.is_contiguous()
          or lengths is None or lengths.dtype != torch.int32 or not lengths.is_contiguous()
          or lengths.numel() != codes.shape[1]):
        raise ValueError("Invalid per-layer pool or device slot mapping")
    if not normalized and (std.dtype != torch.float32 or not std.is_contiguous() or std.numel() != rows
                           or scales is None or scales.dtype != torch.bfloat16 or not scales.is_contiguous()
                           or scales.numel() < codes.numel() // (bits * 4)):
        raise ValueError("Invalid residual standard deviation or output scales")
    heads, pool_slots, batch = (codes.shape[2], codes.shape[1], x.shape[1]) if slots is not None else (0, 0, 0)
    # The normalized input occupies both pointer slots to keep the stream device unambiguous.
    launch("encode", [x, x if normalized else None, std, cb, codes, scales, lengths, slots],
           [rows, rin, rout, bits, value, heads, pool_slots, batch, row_offset, cb.dtype == torch.float16])
    return codes


def block_mean_residual(x_rows, nb, base, u, mus):
    """Validate the prefill views before passing their raw pointers to block_means<false>."""
    nb = operator.index(nb)
    if x_rows.ndim != 3 or x_rows.dtype != torch.bfloat16 or x_rows.shape[2] != 128:
        raise ValueError("x_rows must be BF16 [groups, rows, 128]")
    groups = x_rows.shape[0]
    rows = 16 * nb
    # Seal::chunk and the HIP grid size are computed with signed 32-bit integers.
    if nb < 0 or rows >= 2**31 or groups * nb >= 2**31:
        raise ValueError("nb is outside the supported HIP launch range")
    if nb == 0 or groups == 0:
        return
    if x_rows.shape[1] < rows or x_rows.stride()[1:] != (128, 1):
        raise ValueError(f"x_rows needs at least {rows} rows per group with strides (128, 1)")

    def check_capacity(name, tensor, elements):
        if (tensor.storage_offset() + elements) * tensor.element_size() > tensor.untyped_storage().nbytes():
            raise ValueError(f"{name} storage is too small")

    # A slice of a longer prompt keeps the original stride between groups.
    check_capacity("x_rows", x_rows, (groups - 1) * x_rows.stride(0) + rows * 128)
    for name, tensor, dtype, shape in (
        ("base", base, torch.float32, (groups, rows, 128)),
        ("u", u, torch.uint8, (groups, nb, 128)),
        ("mus", mus, torch.bfloat16, (groups, nb)),
    ):
        if tensor.dtype != dtype or tensor.shape != shape or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous {dtype} {shape}")
        check_capacity(name, tensor, tensor.numel())
    launch("seal", [x_rows, None, None, None, None, base, None, u, mus],
           [1, groups, 1, nb, rows, 0, 1, x_rows.stride(0), 0])


def deviations(x, out=None):
    if x.dtype != torch.float32 or not x.is_contiguous() or x.shape[-1] != 128:
        raise ValueError("Row deviation requires contiguous FP32 D128 residuals")
    result = torch.empty_like(x[..., 0], memory_format=torch.contiguous_format) if out is None else out
    if result.shape != x.shape[:-1] or result.dtype != x.dtype or not result.is_contiguous():
        raise ValueError("Incorrect standard deviation workspace")
    launch("deviation", [x, result], [result.numel()])
    return result


def prefill(k, v, cb, kc, ks, vc, vs, mean):
    heads, length, _ = k.shape
    if not length:
        return
    capacity = kc.shape[-2]
    # The temporary residual buffer is bounded independently of the prompt length.
    chunk = min(2048, length)
    scratch = k.new_empty((2, heads, chunk, 128), dtype=torch.float32)
    for offset in range(0, length, chunk):
        count = min(chunk, length - offset)
        x = scratch.view(-1)[:2 * heads * count * 128].view(2, heads, count, 128)
        launch("seal", [k[:, offset:], v[:, offset:], None, None, mean, x, None, None, None],
               [1, heads, 1, capacity // 16, count, offset, 1, k.stride(0), v.stride(0)])
        std = deviations(x)
        for side, codes, scales in ((0, kc, ks), (1, vc, vs)):
            encode(x[side], cb, codes.shape[-1] // 4, bool(side), std=std[side], codes=codes,
                   scales=scales, rin=count, rout=capacity, row_offset=offset)


def seal_step(b, res, slots, n, cb):
    if n == 0:
        return
    ring = b["ring_k"]
    layers, pool_slots, heads = ring.shape[:3]
    blocks = b["mid_mean"].shape[-2]
    launch("seal", [ring, b["ring_v"], b["L"], slots, b["mid_mean"], res, b["s"], None, None],
           [n, heads, pool_slots, blocks, 1, 0, layers, 256 * 128, 256 * 128])
    scratch = b["native_std"][:res.numel() // 128].view(res.shape[:-1])
    std = deviations(res, scratch)
    for side, label in enumerate(("k", "v")):
        codes = b["mid_" + label + "c"]
        encode(res[side], cb, codes.shape[-1] // 4, bool(side), std=std[side], codes=codes,
               scales=b["mid_" + label + "s"], rout=blocks * 16, lengths=b["L"], slots=slots)
