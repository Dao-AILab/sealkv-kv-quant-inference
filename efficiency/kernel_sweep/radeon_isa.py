"""Compile native HIP for gfx1201 and record compiler resource usage and static WMMA counts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

import yaml


def capture(*cmd):
    return subprocess.check_output(list(map(str, cmd)), text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[2] / "sealkv" / "csrc" / "rocm"
    llvm = args.rocm / "llvm/bin"
    hipcc = args.rocm / "bin/hipcc"
    summary = dict(compiler=capture(hipcc, "--version").strip(), arch="gfx1201", sources={}, kernels=[])
    for path in sorted(src.glob("*")):
        summary["sources"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    flags = [f"--rocm-path={args.rocm}", "--offload-arch=gfx1201", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC"]
    summary["flags"] = flags
    for path in sorted(src.glob("*.hip")):
        base = args.output / path.stem
        bundle, obj = base.with_suffix(".bundle"), base.with_suffix(".hsaco")
        capture(hipcc, "--genco", *flags, path, "-o", bundle)
        capture(llvm / "clang-offload-bundler", "--type=o", f"--input={bundle}",
                "--targets=hipv4-amdgcn-amd-amdhsa--gfx1201", f"--output={obj}", "--unbundle")
        raw = capture(llvm / "llvm-readelf", "-n", obj)
        base.with_suffix(".metadata").write_text(raw)
        dis = capture(llvm / "llvm-objdump", "-d", obj)
        base.with_suffix(".asm").write_text(dis)
        instructions = {}
        symbol = None
        for line in dis.splitlines():
            match = re.match(r"^[\da-f]+ <(.+)>:$", line)
            if match:
                symbol = match[1]
                instructions[symbol] = Counter()
            elif symbol is not None:
                opcode = re.match(r"\s+(v_wmma_\w+)", line)
                if opcode:
                    instructions[symbol][opcode[1]] += 1
        kernels = yaml.safe_load(raw[raw.index("amdhsa.kernels:"):])["amdhsa.kernels"]
        for k in kernels:
            name = k[".name"]
            summary["kernels"].append(dict(unit=path.name, name=capture("c++filt", name).strip(),
                static_wmma=dict(instructions[name]), **{key[1:]: k[key] for key in
                (".vgpr_count", ".sgpr_count", ".vgpr_spill_count", ".sgpr_spill_count",
                 ".group_segment_fixed_size", ".private_segment_fixed_size", ".max_flat_workgroup_size",
                 ".wavefront_size")}))
    (args.output / "resources.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
