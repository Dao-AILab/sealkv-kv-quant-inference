"""Live smoke test for ``sealkv_hf.vllm_stream``: a small vLLM 0.16 engine (Qwen3-0.6B)
generating with the ``sealkv:k4v4`` and ``sealkv:k3v3`` specs.

Each arm runs in its own subprocess (``_vllm_smoke_worker.py``). A vLLM V1 engine's GPU memory
is not fully released when the ``LLM`` object is dropped, so two engines built in one process
can fail with an out-of-memory error.

Marked ``vllm`` (needs vLLM and a GPU), not ``live``: the ``live`` marker is reserved for the
subprocess-per-run scripts under ``tests/live/``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.vllm

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "_vllm_smoke_worker.py")


def _last_json_line(stdout: str, prefix: str):
    for line in reversed(stdout.splitlines()):
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


@pytest.mark.parametrize("arm_spec,prompt_repeats", [
    ("sealkv:k4v4", 130),   # K=4: the CUDA encoder, full ~1,000-token prompt
    ("sealkv:k3v3", 40),    # K=3: the reference trellis backend is much slower per sealed
                            # block (a batched Viterbi search, not a fused kernel), so the
                            # prompt is shorter (still > sink=128 + window=256). The full
                            # ~1,000-token prompt took over 7 minutes per request.
])
def test_vllm_smoke_generates_and_seals(arm_spec, prompt_repeats):
    p = subprocess.run([sys.executable, WORKER, "--spec", arm_spec,
                       "--prompt-repeats", str(prompt_repeats)], cwd=HERE,
                      env=dict(os.environ), capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    result = _last_json_line(p.stdout, "SMOKE ")
    assert result is not None, p.stdout[-2000:]

    assert result["n_outputs"] == 2
    assert all(n > 0 for n in result["gen_lens"])

    stats = result["stats"]
    assert stats["done_keys"] > 0, "no blocks were ever sealed"
    assert stats["rot_fired"] > 0, "the model-level rotation patch never fired"

    report = result["trellis_backends"]
    assert report, "no trellis backend was recorded"
    for key, backend in report.items():
        assert backend in ("cuda", "reference", "triton")


def test_vllm_smoke_rejects_bad_engine_config():
    """``assert_engine_safe`` catches a misconfigured engine (chunked prefill / prefix
    caching / mismatched block_size / no eager mode) via lightweight stand-ins, without
    needing a real engine build (and so needs no GPU of its own)."""
    pytest.importorskip("vllm")
    from sealkv_hf import vllm_stream

    class _Cfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _VC:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _Engine:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config

    class _LLM:
        def __init__(self, vllm_config):
            self.llm_engine = _Engine(vllm_config)

    good = _VC(scheduler_config=_Cfg(chunked_prefill_enabled=False),
              cache_config=_Cfg(enable_prefix_caching=False, block_size=16),
              model_config=_Cfg(enforce_eager=True))
    vllm_stream.assert_engine_safe(_LLM(good), 16)  # does not raise

    for bad_kwargs in [
        dict(scheduler_config=_Cfg(chunked_prefill_enabled=True),
             cache_config=_Cfg(enable_prefix_caching=False, block_size=16),
             model_config=_Cfg(enforce_eager=True)),
        dict(scheduler_config=_Cfg(chunked_prefill_enabled=False),
             cache_config=_Cfg(enable_prefix_caching=True, block_size=16),
             model_config=_Cfg(enforce_eager=True)),
        dict(scheduler_config=_Cfg(chunked_prefill_enabled=False),
             cache_config=_Cfg(enable_prefix_caching=False, block_size=32),
             model_config=_Cfg(enforce_eager=True)),
        dict(scheduler_config=_Cfg(chunked_prefill_enabled=False),
             cache_config=_Cfg(enable_prefix_caching=False, block_size=16),
             model_config=_Cfg(enforce_eager=False)),
    ]:
        with pytest.raises(SystemExit):
            vllm_stream.assert_engine_safe(_LLM(_VC(**bad_kwargs)), 16)
