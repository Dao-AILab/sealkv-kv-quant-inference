"""Replay a captured HIP K4 prefill for rocprofv3 and verify all four output hashes."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--cold", action="store_true", help="Touch a 512 MiB buffer before each replay")
    parser.add_argument("--iterations", type=int, default=3)
    options = parser.parse_args()
    if options.iterations < 1:
        parser.error("--iterations must be positive")
    path = options.capture
    cfg = json.loads((path / "capture.json").read_text())
    hip = ct.CDLL("/opt/rocm/lib/libamdhip64.so")
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int

    def call(name, *args):
        ret = getattr(hip, name)(*args)
        if ret:
            raise RuntimeError(f"{name} returned HIP error {ret}")

    def allocate(nbytes):
        device = ptr()
        call("hipMalloc", ct.byref(device), size(nbytes))
        return device

    call("hipInit", 0)
    module, kernel = ptr(), ptr()
    call("hipModuleLoad", ct.byref(module), bytes(path / "k4.hsaco"))
    call("hipModuleGetFunction", ct.byref(kernel), module, cfg["symbol"].encode())
    inputs = []
    for key in ("x", "std", "cb", "cbw"):
        data = (path / key).read_bytes()
        device = allocate(len(data))
        call("hipMemcpy", device, data, size(len(data)), 1)
        inputs.append(device)
    outputs = {}
    for key, (nbytes, _) in cfg["outputs"].items():
        outputs[key] = allocate(nbytes)
        call("hipMemset", outputs[key], 0, size(nbytes))
    args = [ptr(), *inputs, outputs["mid_kc"], outputs["mid_ks"],
            integer(cfg["rows"]), integer(cfg["rin"]), integer(cfg["rout"]), integer(cfg["rows"] // 2),
            outputs["mid_vc"], outputs["mid_vs"]]
    params = (ptr * len(args))(*(ct.addressof(a) for a in args))
    evict = allocate(512 << 20) if options.cold else None
    for rep in range(options.iterations):
        if evict is not None:
            call("hipMemset", evict, (rep + 1) & 255, size(512 << 20))
            call("hipDeviceSynchronize")
        call("hipModuleLaunchKernel", kernel, cfg["grid"], 1, 1, cfg["block"], 1, 1, cfg["lds"], ptr(), params, ptr())
        call("hipDeviceSynchronize")
    for key, (nbytes, digest) in cfg["outputs"].items():
        host = ct.create_string_buffer(nbytes)
        call("hipMemcpy", host, outputs[key], size(nbytes), 2)
        assert hashlib.sha256(host.raw).hexdigest() == digest, key
    print("Verified all four K4V4 prefill output hashes")
    for device in [*inputs, *outputs.values()]:
        call("hipFree", device)
    if evict is not None:
        call("hipFree", evict)
    call("hipModuleUnload", module)


if __name__ == "__main__":
    main()
