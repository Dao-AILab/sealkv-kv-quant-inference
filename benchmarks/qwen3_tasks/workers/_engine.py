"""Shared vLLM setup for the accuracy workers (aime, gpqa, math500, humaneval, niah).

Every worker: (1) sets the environment variables it needs, (2) if the arm is not ``bf16``, installs the
SealKV cache BEFORE the engine is built, (3) builds one in-process ``vllm.LLM`` with eager mode, no
prefix caching, no chunked prefill and ``block_size=16``, (4) asserts the engine honored those settings,
and (5) after generating, checks that the quantizer really fired before any record is written.

``--engine plugin`` (``ENGINES``) runs the same worker through the served system, the ``sealkv_vllm``
plugin with its fused CUDA kernels and CUDA graphs, instead of the ``sealkv_hf`` quantizer. Prompts,
seeds, sampling, caps and grading are unchanged, so the two engines' records are directly comparable.
The plugin supports the widths with a fused kernel (K4V4, K4V2, K2V2), not K3V3.

Importing this module touches neither vLLM, CUDA nor ``os.environ``: :func:`setup_environment` is a
function a worker's ``main()`` calls, so importing it from a CPU-only test is safe.
"""
from __future__ import annotations

import json
import os
from typing import Iterable, Optional

# Human-readable arm name -> sealkv_hf spec string. The other settings (T=128, L=10, sink=128,
# window=256, block=16, mean=fp32, rot=rht) are the spec defaults used for every SealKV arm.
ARM_SPECS = {
    "bf16": None,
    "k4v4": "sealkv:k4v4",
    "k4v2": "sealkv:k4v2",
    "k3v3": "sealkv:k3v3",
    "k2v2": "sealkv:k2v2",
}
HEAD_DIM = 128
BLOCK_SIZE = 16

# Pinned snapshot revisions for the models these workers use. Pass the pinned revision explicitly: a
# snapshot downloaded by revision writes only ``snapshots/<rev>/`` in the HF cache, with no ``refs/main``
# pointer, so a later ``LLM(model=repo)`` with no revision fails under ``HF_HUB_OFFLINE=1``
# (``LocalEntryNotFoundError``) even though the snapshot is present.
MODEL_REVISIONS = {
    "qwen/qwen3-0.6b": "c1899de289a04d12100db370d81485cdf75e47ca",
    "qwen/qwen3-4b": "1cfa9a7208912126459214e8b04321603b3df60c",
    "qwen/qwen3-8b": "b968826d9c46dd6066d109eabc6255188de91218",
    "qwen/qwen3-14b": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}


def resolve_revision(model: str, revision: Optional[str] = None) -> Optional[str]:
    """The revision to pin a load of ``model`` to: an explicit ``--revision`` wins; otherwise the
    known pin from ``MODEL_REVISIONS`` (case-insensitive on the repo id); otherwise ``None`` (an
    unrecognized ``--model``, e.g. a user's own checkpoint, falls back to the caller's default
    resolution instead of failing here)."""
    if revision:
        return revision
    return MODEL_REVISIONS.get(model.strip().lower())


def setup_environment() -> None:
    """Environment defaults every worker needs before importing vLLM. Idempotent (``setdefault``), so
    calling it more than once, or after a caller has already set stricter values, is harmless."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_PLUGINS", "")


def resolve_arm(arm: str) -> Optional[str]:
    key = arm.strip().lower()
    if key not in ARM_SPECS:
        raise ValueError(f"unknown --arm {arm!r}; expected one of {sorted(ARM_SPECS)} (or --kv SPEC directly)")
    return ARM_SPECS[key]


ENGINES = ("plugin", "hf")
PLUGIN_WIDTHS = {"sealkv:k4v4": (4, 4), "sealkv:k4v2": (4, 2), "sealkv:k2v2": (2, 2)}
_PLUGIN_COUNT = {"prefill_store": 0}


def install_arm(spec: Optional[str], max_model_len: int, engine: str = "plugin") -> None:
    """Install the SealKV KV cache for ``spec`` (a resolved spec string, or ``None`` for the BF16
    baseline, which installs nothing). ``engine="hf"``: the sealkv_hf simulated quantizer hook.
    ``engine="plugin"``: the served ``sealkv_vllm`` plugin (patches + backend). Must run before
    ``build_llm``."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")
    if spec is None:
        return
    if engine == "plugin":
        if spec not in PLUGIN_WIDTHS:
            raise ValueError(f"--engine plugin runs {sorted(PLUGIN_WIDTHS)} (the widths with a fused kernel), "
                             f"not {spec!r}")
        kb, vb = PLUGIN_WIDTHS[spec]
        os.environ["SEALKV_KBITS"], os.environ["SEALKV_VBITS"] = str(kb), str(vb)
        os.environ["SEALKV_POOL_BYTES_PER_TOK"] = "1"   # the plugin stores the KV itself
        import sealkv_vllm.patch as _P
        import sealkv_vllm.backend as _B

        _P.apply_sealkv_patches()
        _B.register()
        # count prompt seals so fire_check can prove the compressed cache was really written
        orig = _B.SealKVPool.prefill_store

        def prefill_store(self, *a, **k):
            _PLUGIN_COUNT["prefill_store"] += 1
            return orig(self, *a, **k)

        _B.SealKVPool.prefill_store = prefill_store
        return
    from sealkv_hf import vllm_stream

    vllm_stream.install(spec, head_dim=HEAD_DIM, max_model_len=max_model_len)


def build_llm(model: str, max_model_len: int, gpu_mem_util: float = 0.90,
             max_num_seqs: Optional[int] = None, dtype: str = "bfloat16",
             revision: Optional[str] = None, engine: str = "plugin", spec: Optional[str] = None):
    """One in-process ``vllm.LLM`` with the engine settings every
    arm (SealKV or BF16): eager mode, no prefix caching, no chunked prefill, ``block_size=16``.

    ``revision`` pins the exact snapshot to load (see ``MODEL_REVISIONS``/``resolve_revision`` above);
    passing ``None`` here (the default) resolves it from that table, so callers do not have to repeat
    the lookup. Both ``revision`` and ``tokenizer_revision`` are set to the same pin, since a mismatched
    tokenizer snapshot would drift silently.

    ``async_scheduling=False`` is always passed. vLLM V1 enables overlapped scheduling by default, and
    that path has a timing-dependent race: if every request in a step finishes on the same step, the next
    queued ``sample_tokens`` call can hit an ``AssertionError`` in ``vllm/v1/worker/gpu/model_runner.py``.
    With the flag off, every step runs synchronously, so that code path is never entered and results are
    reproducible. The cost is the CPU/GPU step overlap, which only matters with pipeline parallelism
    (not used here)."""
    from vllm import LLM

    rev = resolve_revision(model, revision)
    kwargs = dict(model=model, enforce_eager=True, max_model_len=max_model_len, block_size=BLOCK_SIZE,
                  enable_prefix_caching=False, enable_chunked_prefill=False,
                  gpu_memory_utilization=gpu_mem_util, dtype=dtype,
                  async_scheduling=False)
    if rev:
        kwargs["revision"] = rev
        kwargs["tokenizer_revision"] = rev
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = max_num_seqs
    if engine == "plugin":
        # The served engine: CUDA graphs (FULL_AND_PIECEWISE), no chunked prefill, no prefix caching, a
        # token budget of one whole prompt. The SealKV arm adds the plugin backend and a block count
        # covering max_num_seqs full-length requests. The BF16 arm is the same engine without the plugin
        # (vLLM's own FA3 path).
        import math

        n = max_num_seqs or 32
        kwargs.update(enforce_eager=False, max_num_seqs=n, max_num_batched_tokens=max_model_len + 64,
                      compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE",
                                          "cudagraph_capture_sizes": sorted({1, 2, 4, 8, 16, n})})
        if spec is not None:
            kwargs.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                          num_gpu_blocks_override=n * math.ceil(max_model_len / BLOCK_SIZE) + 256)
    return LLM(**kwargs)


def assert_engine_safe(llm, spec: Optional[str], engine: str = "plugin") -> None:
    """Fail loud (not corrupt silently) if the engine ignored the required settings. A no-op for the
    BF16 baseline, which installs no in-place quantizer and so has nothing to corrupt."""
    if spec is None:
        return
    if engine == "plugin":
        dt = str(llm.llm_engine.vllm_config.cache_config.cache_dtype)
        if dt != "sealkv":
            raise SystemExit(f"_engine.assert_engine_safe: --engine plugin built a {dt!r} KV cache, not 'sealkv'")
        return
    from sealkv_hf import vllm_stream

    vllm_stream.assert_engine_safe(llm, BLOCK_SIZE)


def fire_check(spec: Optional[str], engine: str = "plugin") -> dict:
    """Read the live counters of the quantizer (``sealkv_hf.vllm_stream.block_streaming_stats``, or the
    plugin's own counters) and raise if a non-BF16 arm never quantized anything. Without this check, a
    missing hook would quietly run BF16 and record it as the quantized arm. Returns the stats dict either
    way so the worker can log it."""
    if spec is None:
        return {}
    if engine == "plugin":
        import sealkv_vllm.backend as _B

        pools = list(_B._POOL.values())
        sealed = max((int(pl.b["s"].max().item()) for pl in pools), default=0)
        stats = {"prefill_store_calls": _PLUGIN_COUNT["prefill_store"], "max_sealed_rows": sealed,
                 "decode_forward_calls": _B._CALLS[0], "kbits": _B.KBITS, "vbits": _B.VBITS}
        if not pools or stats["prefill_store_calls"] == 0 or sealed == 0:
            raise SystemExit(f"_engine.fire_check: plugin spec={spec!r} never sealed anything ({stats}) -- "
                             f"this would silently record a BF16 run as {spec!r}")
        print(f"[fire_check] plugin {stats}", flush=True)
        return stats
    from sealkv_hf import vllm_stream

    stats = vllm_stream.block_streaming_stats()
    if stats.get("done_keys", 0) == 0 or stats.get("rot_fired", 0) == 0:
        raise SystemExit(
            f"_engine.fire_check: spec={spec!r} never fired (done_keys={stats.get('done_keys')}, "
            f"rot_fired={stats.get('rot_fired')}) -- this would silently record a BF16 run as {spec!r}"
        )
    return stats


def read_done_doc_ids(output_path: str) -> set[int]:
    """Doc ids already present in a JSONL output file (resume-by-skip)."""
    done: set[int] = set()
    if not os.path.exists(output_path):
        return done
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["doc_id"]))
            except Exception:
                pass
    return done


def append_records(output_path: str, records: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def sampling_seed(seed: Optional[int], pass_idx: int) -> Optional[int]:
    """Per-request sampling seed for one pass: ``seed + pass_idx`` when the user gives ``--seed``, else
    ``None`` (unseeded sampling)."""
    return None if seed is None else seed + pass_idx

BOXED_INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
