"""CPU checks that ``agentic/swebench/arms.py`` and ``agentic/tau2/tau2_arms.py`` build the
server command lines with the expected flags and values. Only flag names and values are
checked, not paths, interpreters or ports. No GPU, vLLM or network access is needed:
``server_cmd`` and ``server_env`` are pure string and dict builders.
"""
from __future__ import annotations

import json

import pytest

from agentic.swebench import arms as SW
from agentic.tau2 import tau2_arms as T2

pytestmark = pytest.mark.cpu


# ---------------------------------------------------------------- swebench/arms.py
def test_swebench_arm_order():
    assert SW.ARM_ORDER == ("bf16", "k4v4", "k4v2", "k2v2")
    assert set(SW.ARMS) == set(SW.ARM_ORDER)


def test_swebench_bf16_has_no_kv_wrapper():
    cmd = SW.server_cmd("bf16", 8000)
    assert "sealkv_vllm.serve" not in " ".join(cmd)
    assert "--kv" not in cmd
    assert "--enable-prefix-caching" in cmd
    assert SW.server_env("bf16") == {}


@pytest.mark.parametrize("arm,kbits,vbits", [("k4v4", "4", "4"), ("k4v2", "4", "2"), ("k2v2", "2", "2")])
def test_swebench_sealkv_arms_flags(arm, kbits, vbits):
    cmd = SW.server_cmd(arm, 8000)
    assert cmd[1:4] == ["-m", "sealkv_vllm.serve", "--kv"]
    assert cmd[4] == "sealkv"
    for flag, val in [("--max-model-len", "81920"), ("--gpu-memory-utilization", "0.92"),
                      ("--max-num-seqs", "2"), ("--num-gpu-blocks-override", "10496"),
                      ("--max-num-batched-tokens", "81984"), ("--block-size", "16"),
                      ("--attention-backend", "CUSTOM"), ("--kv-cache-dtype", "sealkv")]:
        assert flag in cmd, f"{arm}: missing {flag}"
        assert cmd[cmd.index(flag) + 1] == val, f"{arm}: {flag} value"
    assert "--no-enable-prefix-caching" in cmd
    assert "--no-enable-chunked-prefill" in cmd
    assert "--enforce-eager" not in cmd
    cc = json.loads(cmd[cmd.index("--compilation-config") + 1])
    assert cc["cudagraph_capture_sizes"] == [1, 2]
    assert cc["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    env = SW.server_env(arm)
    assert env == {"SEALKV_KBITS": kbits, "SEALKV_VBITS": vbits}


def test_swebench_legacy_mode_appends_flag():
    cmd = SW.server_cmd("k4v4", 8000, legacy_mode=True)
    assert "--legacy-mode" in cmd
    cmd = SW.server_cmd("k4v4", 8000, legacy_mode=False)
    assert "--legacy-mode" not in cmd
    # bf16 never takes the flag (no wrapper to pass it to)
    assert "--legacy-mode" not in SW.server_cmd("bf16", 8000, legacy_mode=True)


def test_swebench_model_and_revision_pinned():
    cmd = SW.server_cmd("bf16", 8000)
    assert cmd[cmd.index("--model") + 1] == SW.MODEL
    assert cmd[cmd.index("--revision") + 1] == SW.MODEL_REVISION
    assert SW.MODEL_REVISION == "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"


# ---------------------------------------------------------------- tau2/tau2_arms.py
def test_tau2_arm_order():
    assert T2.ARM_ORDER == ("bf16", "k4v4", "k4v2", "k2v2")
    assert set(T2.ARMS) == set(T2.ARM_ORDER)


def test_tau2_engine_parity_flags_shared_by_every_arm():
    for arm in T2.ARM_ORDER:
        cmd = T2.server_cmd(arm, 8000)
        for flag, val in [("--max-model-len", "65536"), ("--max-num-seqs", "4"),
                          ("--block-size", "16"), ("--gpu-memory-utilization", "0.92")]:
            assert cmd[cmd.index(flag) + 1] == val, f"{arm}: {flag}"
        assert "--no-enable-prefix-caching" in cmd
        assert "--no-enable-chunked-prefill" in cmd
        assert "--enable-auto-tool-choice" in cmd
        assert cmd[cmd.index("--tool-call-parser") + 1] == "qwen3_coder"


@pytest.mark.parametrize("arm,kbits,vbits", [("k4v4", "4", "4"), ("k4v2", "4", "2"), ("k2v2", "2", "2")])
def test_tau2_sealkv_arms_kv_flags_and_codec(arm, kbits, vbits):
    cmd = T2.server_cmd(arm, 8000)
    assert cmd[1:4] == ["-m", "sealkv_vllm.serve", "--kv"]
    for flag, val in [("--attention-backend", "CUSTOM"), ("--kv-cache-dtype", "sealkv"),
                      ("--num-gpu-blocks-override", str(T2.NUM_GPU_BLOCKS_OVERRIDE))]:
        assert cmd[cmd.index(flag) + 1] == val, f"{arm}: {flag}"
    assert T2.ARMS[arm]["env"] == {"SEALKV_KBITS": kbits, "SEALKV_VBITS": vbits}


def test_tau2_num_gpu_blocks_override_formula():
    # n * ceil(max_model_len / block_size) + 256
    import math
    want = T2.MAX_NUM_SEQS * math.ceil(T2.MAX_MODEL_LEN / T2.BLOCK_SIZE) + 256
    assert T2.NUM_GPU_BLOCKS_OVERRIDE == want


def test_tau2_usersim_cmd_tp2_bf16():
    cmd = T2.usersim_cmd(8101)
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen3-32B"
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    assert "--enable-prefix-caching" in cmd


def test_tau2_unit_naming_and_sim_dir_patterns():
    assert T2.unit_name("airline", "bf16", "gate") == "airline__bf16__gate"
    assert T2.unit_name("airline", "bf16", "task", 3) == "airline__bf16__t003"
    assert T2.unit_name("retail", "k4v4", "task", 113) == "retail__k4v4__t113"
    pats = T2.sim_dir_patterns("airline", "bf16")
    assert pats[0] == "airline__bf16__t[0-9][0-9][0-9]"
    assert pats[1] == "bf16__t[0-9][0-9]"          # historical airline naming
    pats = T2.sim_dir_patterns("retail", "k4v4")
    assert pats[1] == "retail__k4v4__t[0-9][0-9][0-9]"  # historical retail naming (== unified)
