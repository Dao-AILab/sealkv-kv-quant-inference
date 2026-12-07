#!/usr/bin/env python3
"""Single source of truth for the four tau2-bench arms (agent = Qwen3-Coder-30B-A3B-Instruct,
vLLM 0.16.0), shared by the airline and retail domains.

Parity: every arm runs the same engine configuration (TP=1 on one H100; same max_model_len,
max_num_seqs, batched tokens, block size, GPU memory fraction, tool parser and served name). Arms
differ only in the KV-cache flags the SealKV arms add. Prefix caching and chunked prefill are off for
every arm, because the SealKV backend refuses both.
"""
from __future__ import annotations
import json, math, os

LOCAL = os.environ.get("TAU2_LOCAL", os.path.expanduser("~/.cache/sealkv/tau2_local"))
VLLM_PY = os.environ.get("TAU2_VLLM_PY", "python3")
HF_HOME = os.environ.get("TAU2_HF_HOME", os.path.expanduser("~/.cache/huggingface"))

AGENT_MODEL = os.environ.get("TAU2_AGENT_MODEL", "Qwen/Qwen3-Coder-30B-A3B-Instruct")
AGENT_MODEL_REVISION = os.environ.get("TAU2_AGENT_MODEL_REVISION", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120")
USERSIM_MODEL = os.environ.get("TAU2_USERSIM_MODEL", "Qwen/Qwen3-32B")
SERVED_AGENT = "agent"
SERVED_USER = "usersim"

# ---- engine configuration shared by ALL arms (parity) ----------------------
MAX_MODEL_LEN = 65536          # 131072 does not fit the SealKV pool next to the 61 GB weights on one H100
MAX_NUM_SEQS = 4               # = tau2 --max-concurrency per agent server
BLOCK_SIZE = 16
GPU_MEM = 0.92
COMMON_FLAGS = [
    "--dtype", "bfloat16",
    "--max-model-len", str(MAX_MODEL_LEN),
    "--max-num-seqs", str(MAX_NUM_SEQS),
    "--max-num-batched-tokens", str(MAX_MODEL_LEN + 64),      # chunked prefill off => must be >= max_model_len
    "--block-size", str(BLOCK_SIZE),
    "--gpu-memory-utilization", str(GPU_MEM),
    "--no-enable-prefix-caching", "--no-enable-chunked-prefill",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
    "--disable-log-requests",
]
CUDAGRAPH_CFG = json.dumps({"cudagraph_mode": "FULL_AND_PIECEWISE",
                            "cudagraph_capture_sizes": sorted({s for s in (1, 2, 4, 8) if s <= MAX_NUM_SEQS} | {MAX_NUM_SEQS})})
NUM_GPU_BLOCKS_OVERRIDE = MAX_NUM_SEQS * math.ceil(MAX_MODEL_LEN / BLOCK_SIZE) + 256   # SealKV: no preemption

ARM_ORDER = ("bf16", "k4v4", "k4v2", "k2v2")

ARMS = {
    "bf16": dict(
        wrapper=None, kv=None,
        kv_flags=[],
        mode_flags=["--compilation-config", CUDAGRAPH_CFG],       # CUDA graphs, same capture sizes as SealKV
        env={},
        note="dense BF16 KV, stock vLLM 0.16.0 attention",
    ),
    "k4v4": dict(
        wrapper="sealkv_vllm.serve", kv="sealkv",
        kv_flags=["--attention-backend", "CUSTOM", "--kv-cache-dtype", "sealkv",
                  "--num-gpu-blocks-override", str(NUM_GPU_BLOCKS_OVERRIDE)],
        mode_flags=["--compilation-config", CUDAGRAPH_CFG],
        env={"SEALKV_KBITS": "4", "SEALKV_VBITS": "4"},
        note="SealKV K4V4 (both roles at 4 bits, 141 B/tok/head)",
    ),
    "k4v2": dict(
        wrapper="sealkv_vllm.serve", kv="sealkv",
        kv_flags=["--attention-backend", "CUSTOM", "--kv-cache-dtype", "sealkv",
                  "--num-gpu-blocks-override", str(NUM_GPU_BLOCKS_OVERRIDE)],
        mode_flags=["--compilation-config", CUDAGRAPH_CFG],
        env={"SEALKV_KBITS": "4", "SEALKV_VBITS": "2"},
        note="SealKV K4V2 (V at 2 bits, 109 B/tok/head)",
    ),
    "k2v2": dict(
        wrapper="sealkv_vllm.serve", kv="sealkv",
        kv_flags=["--attention-backend", "CUSTOM", "--kv-cache-dtype", "sealkv",
                  "--num-gpu-blocks-override", str(NUM_GPU_BLOCKS_OVERRIDE)],
        mode_flags=["--compilation-config", CUDAGRAPH_CFG],
        env={"SEALKV_KBITS": "2", "SEALKV_VBITS": "2"},
        note="SealKV K2V2 (both roles at 2 bits, 77 B/tok/head)",
    ),
}


def server_cmd(arm: str, port: int, legacy_mode: bool = False) -> list[str]:
    a = ARMS[arm]
    if a["wrapper"] is None:
        cmd = [VLLM_PY, "-m", "vllm.entrypoints.openai.api_server"]
    else:
        cmd = [VLLM_PY, "-m", a["wrapper"], "--kv", a["kv"]]
        if legacy_mode:
            cmd.append("--legacy-mode")
    return cmd + ["--model", AGENT_MODEL, "--revision", AGENT_MODEL_REVISION,
                  "--served-model-name", SERVED_AGENT, "--port", str(port)] \
        + COMMON_FLAGS + list(a["kv_flags"]) + list(a["mode_flags"])


def server_env(arm: str, gpu: int, triton_root: str) -> dict:
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "TRITON_CACHE_DIR": f"{triton_root}/.triton_{arm}/gpu{gpu}",
        "PYTHONUNBUFFERED": "1",
    })
    for k, v in ARMS[arm]["env"].items():
        env[k] = v
    return env


DOMAIN_N_TASKS = {"airline": 50, "retail": 114}


def unit_name(domain: str, arm: str, kind: str, i: int | None = None) -> str:
    """Name of one simulation directory or queue unit: `<domain>__<arm>__<gate|tNNN>`. `kind` is
    "gate" or "task"; `i` is the 0-based task index for kind="task"."""
    tag = "gate" if kind == "gate" else f"t{i:03d}"
    return f"{domain}__{arm}__{tag}"


def sim_dir_patterns(domain: str, arm: str) -> list[str]:
    """Glob patterns for this arm's simulation directories under tau2-bench's `data/simulations/`.
    The first pattern matches the directories this release writes. The others match older naming
    schemes, so analyze.py can read older result trees."""
    pats = [f"{domain}__{arm}__t[0-9][0-9][0-9]"]     # current naming
    if domain == "airline":
        pats.append(f"{arm}__t[0-9][0-9]")            # older airline naming: no domain prefix, 2-digit index
    else:
        pats.append(f"retail__{arm}__t[0-9][0-9][0-9]")  # older retail naming: same as current
    return pats


def usersim_cmd(port: int) -> list[str]:
    """User simulator: Qwen3-32B in BF16 with TP=2. The bf16 weights (65.6 GB) leave too little memory
    for a KV sequence on one H100, so it runs on two GPUs. It stays up for all arms."""
    return [VLLM_PY, "-m", "vllm.entrypoints.openai.api_server",
            "--model", USERSIM_MODEL, "--served-model-name", SERVED_USER, "--port", str(port),
            "--tensor-parallel-size", "2", "--dtype", "bfloat16", "--max-model-len", "40960",
            "--gpu-memory-utilization", "0.90", "--enable-prefix-caching",
            "--disable-log-requests", "--disable-custom-all-reduce"]


def _cli() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Print every arm's vLLM server command and environment.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--usersim-port", type=int, default=8101)
    ap.add_argument("--legacy-mode", action="store_true")
    args = ap.parse_args()
    for arm in ARM_ORDER:
        print(arm, " ".join(server_cmd(arm, args.port, legacy_mode=args.legacy_mode)))
        print("   env:", ARMS[arm]["env"])
    print("usersim", " ".join(usersim_cmd(args.usersim_port)))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
