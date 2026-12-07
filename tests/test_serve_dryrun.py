"""``python -m sealkv_vllm.serve --sealkv-dry-run`` exits 0 without a GPU: it installs the
plugin (patches + backend registration; no CUDA touched, since nothing is built or allocated
at import time), builds vLLM's own argument parser, parses the (possibly wrapper-injected)
flags, prints them, and exits -- so this file needs vLLM importable but no device, and every
test runs the wrapper as a subprocess with ``CUDA_VISIBLE_DEVICES=""``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.vllm(gpu=False)

_ENV = dict(os.environ)
_ENV["CUDA_VISIBLE_DEVICES"] = ""
_ENV.pop("SEALKV_WRAP_KV", None)
_ENV.pop("SEALKV_WRAPPER_INVOKED", None)
_ENV.pop("SEALKV_LEGACY_MODE", None)

BASE = ["--model", "Qwen/Qwen3-0.6B", "--max-model-len", "4096"]


def _run(args, env_extra=None):
    env = dict(_ENV)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run([sys.executable, "-m", "sealkv_vllm.serve", "--sealkv-dry-run", *args],
                          env=env, capture_output=True, text=True, timeout=180)
    return proc


def _dryrun_json(proc):
    for line in proc.stdout.splitlines():
        if "DRY-RUN parsed OK: " in line:
            return json.loads(line.split("DRY-RUN parsed OK: ", 1)[1])
    return None


def test_dry_run_injects_flags_and_exits_zero():
    proc = _run(BASE)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d = _dryrun_json(proc)
    assert d is not None, proc.stdout
    assert d["kv_cache_dtype"] == "sealkv"
    assert "CUSTOM" in d["attention_backend"]
    assert d["enable_prefix_caching"] is False
    assert d["enable_chunked_prefill"] is False
    assert d["max_model_len"] == 4096
    assert d["max_num_seqs"] == 2                       # injected default
    assert d["max_num_batched_tokens"] == 4096 + 64      # injected
    assert d["num_gpu_blocks_override"] == 2 * ((4096 + 15) // 16) + 256   # n * ceil(mml/16) + 256
    assert "sealkv-wrap" in proc.stdout


def test_dry_run_respects_explicit_max_num_seqs_in_the_block_override():
    proc = _run(BASE + ["--max-num-seqs", "5"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d = _dryrun_json(proc)
    assert d["max_num_seqs"] == 5
    assert d["num_gpu_blocks_override"] == 5 * ((4096 + 15) // 16) + 256


def test_dry_run_bf16_passthrough_installs_nothing():
    proc = _run(BASE + ["--kv", "bf16"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SealKV plugin NOT installed" in proc.stdout
    d = _dryrun_json(proc)
    assert d["kv_cache_dtype"] != "sealkv"


def test_max_model_len_is_required():
    proc = subprocess.run([sys.executable, "-m", "sealkv_vllm.serve", "--sealkv-dry-run",
                          "--model", "Qwen/Qwen3-0.6B"], env=_ENV, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode != 0
    assert "max-model-len is required" in proc.stdout + proc.stderr


@pytest.mark.parametrize("flag,why", [
    ("--enforce-eager", "CUDA graphs"),
    ("--enable-prefix-caching", "block_table"),
    ("--enable-chunked-prefill", "whole contiguous"),
])
def test_forbidden_flags_are_refused(flag, why):
    proc = _run(BASE + [flag])
    assert proc.returncode != 0
    assert "incompatible with --kv sealkv" in proc.stdout + proc.stderr


def test_enforce_eager_allowed_with_the_validation_escape_hatch():
    proc = _run(BASE + ["--enforce-eager"], env_extra={"SEALKV_WRAP_ALLOW_EAGER": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "VALIDATION MODE" in proc.stdout
    d = _dryrun_json(proc)
    assert d["enforce_eager"] is True


@pytest.mark.parametrize("args", [
    ["--speculative-config", '{"method": "ngram", "num_speculative_tokens": 3}'],
    ['--speculative-config={"method": "suffix", "num_speculative_tokens": 4}'],
    ["--speculative_config", '{"method": "ngram", "num_speculative_tokens": 3}'],
    ["--speculative-config.method", "ngram"],
], ids=["json", "equals", "underscore", "dotted"])
def test_speculative_decoding_is_refused(args):
    proc = _run(BASE + args)
    assert proc.returncode != 0
    assert "speculative decoding is not supported" in proc.stdout + proc.stderr


def test_capture_sizes_stay_within_max_num_batched_tokens():
    proc = _run(["--model", "Qwen/Qwen3-0.6B", "--max-model-len", "256", "--max-num-seqs", "64"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d = _dryrun_json(proc)
    assert d["max_num_batched_tokens"] == 256 + 64
    assert d["cudagraph_capture_sizes"] == [1, 2, 4, 8, 16, 64], d["cudagraph_capture_sizes"]


def test_pipeline_parallel_size_gt_1_is_refused():
    proc = _run(BASE + ["--pipeline-parallel-size", "2"])
    assert proc.returncode != 0
    assert "pipeline parallelism" in proc.stdout + proc.stderr


def test_legacy_mode_flag_is_handled_and_stripped_before_vllm_parses_argv():
    """``--legacy-mode`` is a wrapper-only flag (like ``--sealkv-dry-run``). It must not reach
    vLLM's argument parser, and it sets ``SEALKV_LEGACY_MODE=1`` before the plugin installs."""
    proc = _run(BASE + ["--legacy-mode"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "mode=legacy" in proc.stdout, proc.stdout
    assert "unrecognized argument" not in (proc.stdout + proc.stderr).lower()


def test_dry_run_default_mode_is_reported():
    proc = _run(BASE)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "mode=default" in proc.stdout, proc.stdout
