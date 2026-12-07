#!/usr/bin/env python3
"""Single source of truth for the four SWE-bench-Verified arms: the vLLM server
command, the environment it needs, and the output directory each arm writes its
predictions to.

Every path here comes from an environment variable (with a documented default
where one is safe) so this file runs unmodified on any box; see `README.md`
"Environment variables" for the full list and what each one must point to.

Do not "improve" anything in this file casually. A flag that differs between one
instance and the next silently turns one experiment into two -- see the module
docstring of `gpu_worker.py` for why every instance in an arm must see byte-
identical server flags.
"""
from __future__ import annotations

import os

ROOT = os.environ.get("SWEBV_ROOT", os.path.expanduser("~/.cache/sealkv/swebench_verified_run"))
# Interpreter that runs the vLLM server (BF16 and every SealKV arm). It needs
# vllm==0.16.0 and, for the SealKV arms, the `sealkv_vllm` package (`pip install -e .`).
VLLM_PY = os.environ.get("SWEBV_VLLM_PY", "python3")
# Interpreter that launches the agent (agentstop.agents.run). The gpu_worker.py process must also
# have `agentstop` and `mini-swe-agent` importable. Usually this is the same venv; set
# SWEBV_AGSTOP_PY only if the agent scaffold lives in a different venv.
AGSTOP_PY = os.environ.get("SWEBV_AGSTOP_PY", "python3")
HF_HOME = os.environ.get("SWEBV_HF_HOME", os.path.expanduser("~/.cache/huggingface"))
# Prompts + manifest: every arm reads {PROMPT_BASE}/{idx}/prompt.txt so all arms
# see the same prompt for a given instance (prep_manifest.py writes this tree).
PROMPT_BASE = os.environ.get("SWEBV_PROMPT_BASE", f"{ROOT}/prompts")

MODEL = os.environ.get("SWEBV_MODEL", "Qwen/Qwen3-Coder-30B-A3B-Instruct")
# Pinned HF snapshot (see download_model.py). Passed to vLLM with --revision so a later
# upload under the same repo name cannot change the served weights.
MODEL_REVISION = os.environ.get("SWEBV_MODEL_REVISION", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120")

# Agent sampling and step limits, identical for every arm.
AGENT_ARGS = ["--temperature", "0.7", "--top_p", "0.8", "--min_p", "0.0",
              "--top_k", "20", "--max_steps", "100", "--max_tokens", "4096",
              "--stream"]
AGENT_TIMEOUT_S = 7200        # 2 h wall per instance
DOCKER_PULL_TIMEOUT_S = 1800

ARM_ORDER = ("bf16", "k4v4", "k4v2", "k2v2")

# Flags for the BF16 arm: stock vLLM, CUDA graphs and prefix caching on.
COMMON_FLAGS = [
    "--dtype", "bfloat16", "--max-model-len", "81920",
    "--gpu-memory-utilization", "0.92",
    "--enable-prefix-caching", "--disable-log-requests",
]

# Flags shared by every SealKV arm. The backend refuses prefix caching and chunked prefill,
# needs CUDA graphs (not --enforce-eager), and sets its own KV-block count so vLLM never preempts.
#   --num-gpu-blocks-override 10496  = 2 (max_num_seqs) x ceil(81920/16) + 256
#   --max-num-batched-tokens 81984   = 81920 + 64 (chunked prefill is off, so
#                                       this must be >= max_model_len)
SEALKV_COMMON_FLAGS = [
    "--dtype", "bfloat16", "--max-model-len", "81920",
    "--gpu-memory-utilization", "0.92",
    "--no-enable-prefix-caching", "--no-enable-chunked-prefill",
    "--disable-log-requests",
    "--attention-backend", "CUSTOM", "--kv-cache-dtype", "sealkv",
    "--block-size", "16", "--max-num-seqs", "2",
    "--num-gpu-blocks-override", "10496",
    "--max-num-batched-tokens", "81984",
    "--compilation-config",
    '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2]}',
]

ARMS = {
    "bf16": dict(
        served="qwen3-coder-30b-bf16",
        pred_name="qwen3-coder-30b-bf16",
        wrapper=None,
        common=COMMON_FLAGS,
        extra=["--block-size", "16"],
        outdir=os.environ.get("SWEBV_OUT_BF16", f"{ROOT}/swebench_bf16"),
        triton_tag="bf16",
        note="dense BF16 baseline: no plugin, CUDA graphs ON, prefix caching ON",
    ),
    "k4v4": dict(
        served="qwen3-coder-30b-k4v4",
        pred_name="qwen3-coder-30b-k4v4",
        wrapper="sealkv_vllm.serve",
        kv="sealkv",
        common=SEALKV_COMMON_FLAGS,
        extra=[],
        env={"SEALKV_KBITS": "4", "SEALKV_VBITS": "4"},
        outdir=os.environ.get("SWEBV_OUT_K4V4", f"{ROOT}/swebench_k4v4"),
        triton_tag="k4v4",
        note="SealKV K4V4 (both roles at 4 bits, 141 B/tok/head), CUDA graphs",
    ),
    "k4v2": dict(
        served="qwen3-coder-30b-k4v2",
        pred_name="qwen3-coder-30b-k4v2",
        wrapper="sealkv_vllm.serve",
        kv="sealkv",
        common=SEALKV_COMMON_FLAGS,
        extra=[],
        env={"SEALKV_KBITS": "4", "SEALKV_VBITS": "2"},
        outdir=os.environ.get("SWEBV_OUT_K4V2", f"{ROOT}/swebench_k4v2"),
        triton_tag="k4v2",
        note="SealKV K4V2 (V at 2 bits, 109 B/tok/head), CUDA graphs",
    ),
    "k2v2": dict(
        served="qwen3-coder-30b-k2v2",
        pred_name="qwen3-coder-30b-k2v2",
        wrapper="sealkv_vllm.serve",
        kv="sealkv",
        common=SEALKV_COMMON_FLAGS,
        extra=[],
        env={"SEALKV_KBITS": "2", "SEALKV_VBITS": "2"},
        outdir=os.environ.get("SWEBV_OUT_K2V2", f"{ROOT}/swebench_k2v2"),
        triton_tag="k2v2",
        note="SealKV K2V2 (both roles at 2 bits, 77 B/tok/head), CUDA graphs",
    ),
}


def server_cmd(arm: str, port: int, legacy_mode: bool = False) -> list[str]:
    """The vLLM launch command for `arm`. `legacy_mode=True` appends --legacy-mode, which is only
    valid for the SealKV arms and selects the production code paths (see sealkv_vllm/modes.py).
    The default (legacy_mode=False) is the release's serving path."""
    a = ARMS[arm]
    if a["wrapper"] is None:
        cmd = [VLLM_PY, "-m", "vllm.entrypoints.openai.api_server"]
    else:
        cmd = [VLLM_PY, "-m", a["wrapper"], "--kv", a["kv"]]
        if legacy_mode:
            cmd.append("--legacy-mode")
    return cmd + ["--model", MODEL, "--revision", MODEL_REVISION,
                  "--served-model-name", a["served"], "--port", str(port)] \
        + list(a["common"]) + list(a["extra"])


def server_env(arm: str) -> dict:
    """Extra environment for `arm`'s server process (empty for bf16)."""
    return dict(ARMS[arm].get("env", {}))


def _cli() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Print every arm's vLLM server command and environment.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--legacy-mode", action="store_true")
    args = ap.parse_args()
    for arm in ARM_ORDER:
        print(arm, " ".join(server_cmd(arm, args.port, legacy_mode=args.legacy_mode)))
        print("   env:", server_env(arm))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
