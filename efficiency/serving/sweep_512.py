#!/usr/bin/env python3
"""One (arm, batch size) point of the serving-throughput sweep.

Runs Qwen3-8B in vLLM 0.16 and measures decode-only throughput at a fixed prompt length and batch
size N. ``--plugin`` runs with the SealKV plugin (the arm is set by ``--kbits``/``--vbits``).
``--no-plugin`` runs the same vLLM build without the plugin, which is the BF16 baseline. Prints one
line, ``SWEEP {json}``.

Measurement protocol (each rule guards against a wrong number):

* Decode is isolated by differencing two generations of ``--gbase`` and ``--gbase + --gen`` tokens.
  With a long prompt and chunked prefill off, vLLM prefills one sequence per step, so each
  generation starts with a prefill ramp. ``--gbase`` must be at least the largest batch size, so
  both legs share the same ramp and the difference is exactly ``--gen`` decode steps.
* ``ignore_eos=True`` and an exact token-count check. An early end-of-sequence token would shorten
  one leg and inflate its tokens/s.
* CUDA-graph capture sizes are set explicitly. At a large ``max_num_batched_tokens``, vLLM can
  silently capture no graphs, and decode then runs eager.
* The KV pool must hold ``N * ceil(max_model_len / 16)`` blocks. Otherwise vLLM preempts and
  recomputes requests, so the point is reported with ``capacity_ok=0``.
* Repeats alternate the two generation lengths. The median is reported, and the per-repeat pairs
  are kept in ``paired_ms`` to show run-to-run spread.

Environment fallbacks (a flag always wins over its variable): ``--prompt-tokens`` / ``SW_PROMPT_TOK``
(default 15,768), ``--yarn-factor`` / ``SW_ROPE_YARN`` (no YaRN patch unless set; use 4.0 at 64K),
``--gpu-util`` / ``SW_UTIL`` (default 0.93), ``--plugin``/``--no-plugin`` / ``SEALKV_OWN``,
``--eager`` / ``OWN_EAGER`` (force eager mode), ``--attention-off`` / ``SEALKV_ATTN_OFF`` (timing-only
leg with attention removed; off by default).

``--legacy-mode`` sets the fixed kernel variables in ``LEGACY_MODE_VARS`` (single-warp merge, SDPA
prompt attention, other toggles off) unless they are already set, and records their resolved values
on every ``SWEEP`` line. Without it, the release defaults apply (wide small-batch merge, FA3 prompt
attention).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time

SENT = ("The transformer architecture processes tokens through stacked attention "
        "and feed-forward layers, and the key-value cache stores past keys and "
        "values so each new token attends to the full history without recomputation. ")
LAYERS, HKV, D = 36, 8, 128
GBASE_DEFAULT, GEN_DEFAULT = 104, 512

LEGACY_MODE_VARS = {
    "SEALKV_REDUCE_WIDE": "0", "SEALKV_PREFILL_ATTN": "sdpa", "SEALKV_FAST_SEAL": "0",
    "SEALKV_FAST_SEAL2": "0", "SEALKV_DECROW_BATCH": "0", "SEALKV_MD_HOST_CACHE": "0",
}


def _flag(name: str, default: str) -> bool:
    v = os.environ.get(name, default)
    if v in ("", "0", "false", "False", "no", "off"):
        return False
    if v in ("1", "true", "True", "yes", "on"):
        return True
    raise ValueError(f"{name}: expected a boolean-ish value, got {v!r}")


def resolve_legacy_mode(legacy_mode: bool) -> dict:
    """Sets every unset variable in LEGACY_MODE_VARS when `legacy_mode` is true; an already-set
    variable always wins. Returns the resolved values (also written on every SWEEP line)."""
    if legacy_mode:
        for k, v in LEGACY_MODE_VARS.items():
            os.environ.setdefault(k, v)
        try:
            import sealkv._vendor.cptc_trellis as _cptc  # noqa: F401
            os.environ.setdefault("SEALKV_TRELLIS_BACKEND", "triton")
        except ImportError:
            os.environ.setdefault("SEALKV_TRELLIS_BACKEND", "cuda")
            print("sweep_512: --legacy-mode: no vendored CPTC Triton encoder installed; "
                  "using the CUDA trellis backend. Seal timing may differ from the Triton path.",
                  file=sys.stderr)
    resolved = {k.lower().removeprefix("sealkv_"): os.environ.get(k) for k in LEGACY_MODE_VARS}
    resolved["trellis_backend"] = os.environ.get("SEALKV_TRELLIS_BACKEND", "cuda")
    resolved["legacy_mode"] = int(legacy_mode)
    return resolved


def pinned_revision(model: str, revision: str | None = None) -> str | None:
    """The snapshot revision to load ``model`` at: ``--revision`` if given, else the pin in
    ``benchmarks/qwen3_tasks/workers/_engine.py``. A download by commit hash writes no ``refs/main``,
    so without the pin an offline engine cannot find the cached snapshot."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo not in sys.path:
        sys.path.insert(0, repo)  # run by path from run_point.sh, not as a module
    from benchmarks.qwen3_tasks.workers._engine import resolve_revision
    return resolve_revision(model, revision)


def smi_mem(gpu_visible: str) -> int:
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        if gpu_visible:
            cmd = cmd[:1] + ["-i", gpu_visible] + cmd[1:]
        return int(subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return -1


class ClockSampler:
    """Samples the SM clock every 50 ms in a background thread. The min and median go on the SWEEP line."""

    def __init__(self, gpu_visible: str):
        self.gpu_visible = gpu_visible
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _loop(self):
        cmd = ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]
        if self.gpu_visible:
            cmd = cmd[:1] + ["-i", self.gpu_visible] + cmd[1:]
        while not self._stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
                if out:
                    self.samples.append(int(out.splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(0.05)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def stats(self):
        if not self.samples:
            return None, None
        return min(self.samples), statistics.median(self.samples)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, help="batch size (sequences decoding concurrently)")
    ap.add_argument("--reps", type=int, default=1, help="repeats, alternating the two generation lengths (default: 1)")
    ap.add_argument("--gen", type=int, default=GEN_DEFAULT,
                    help=f"decode steps the difference method isolates (default: {GEN_DEFAULT})")
    ap.add_argument("--gbase", type=int, default=GBASE_DEFAULT,
                    help=f"shorter generation's length; must be >= --n's largest sweep value (default: {GBASE_DEFAULT})")
    plugin = ap.add_mutually_exclusive_group()
    plugin.add_argument("--plugin", dest="plugin", action="store_true", default=None,
                         help="install the SealKV vLLM plugin (env fallback: SEALKV_OWN; default: on)")
    plugin.add_argument("--no-plugin", dest="plugin", action="store_false",
                         help="the same vLLM build with the plugin NOT installed (the BF16 baseline)")
    ap.add_argument("--kbits", type=int, default=None, help="SealKV K width in bits (env fallback: SEALKV_KBITS; default 4)")
    ap.add_argument("--vbits", type=int, default=None, help="SealKV V width in bits (env fallback: SEALKV_VBITS; default 4)")
    ap.add_argument("--prompt-tokens", type=int, default=None,
                    help="target prompt length (env fallback: SW_PROMPT_TOK; default 15768, about 16K context at the end of generation)")
    ap.add_argument("--yarn-factor", type=float, default=None,
                    help="YaRN rope-scaling factor; unset = no patch (env fallback: SW_ROPE_YARN; protocol uses 4.0 at 64K)")
    ap.add_argument("--gpu-util", type=float, default=None, help="gpu_memory_utilization (env fallback: SW_UTIL; default 0.93)")
    ap.add_argument("--bf16-cache-blocks", type=int, help="Replay a measured BF16 KV pool budget in 16-token blocks")
    ap.add_argument("--eager", action="store_true", default=None, help="force enforce_eager=True (env fallback: OWN_EAGER)")
    ap.add_argument("--attention-off", action="store_true", default=None,
                    help="timing-only 'rest' leg with attention removed (env fallback: SEALKV_ATTN_OFF)")
    ap.add_argument("--legacy-mode", action="store_true",
                    help="use the single-warp merge, SDPA prompt attention and other fixed kernel settings "
                         "unless already set; recorded on each SWEEP line")
    ap.add_argument("--model", default="Qwen/Qwen3-8B",
                    help="model to serve (default: Qwen/Qwen3-8B; Qwen/Qwen3-0.6B is a smaller option for quick checks)")
    ap.add_argument("--revision", default=None,
                    help="override the pinned snapshot revision for --model (default: the pin in "
                         "benchmarks/qwen3_tasks/workers/_engine.py, if any)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved environment and vLLM kwargs, then exit")
    ap.add_argument("--audit-residency", action="store_true",
                    help="Require full concurrent decode and zero scheduler preemptions, also time 64 output tokens")
    ap.add_argument("--capacity-only", action="store_true", help="Run only the resident-batch check")
    ap.add_argument("--e2e-reps", type=int, default=1, help="Warm full-prompt 64-token generations in capacity-only mode")
    a = ap.parse_args()
    if a.e2e_reps < 1:
        ap.error("--e2e-reps must be positive")

    plugin = a.plugin if a.plugin is not None else _flag("SEALKV_OWN", "1")
    if a.bf16_cache_blocks is not None and (plugin or a.bf16_cache_blocks < 1):
        ap.error("--bf16-cache-blocks requires --no-plugin and a positive block count")
    kbits = a.kbits or int(os.environ.get("SEALKV_KBITS", "4"))
    vbits = a.vbits or int(os.environ.get("SEALKV_VBITS", "4"))
    prompt_tok = a.prompt_tokens or int(os.environ.get("SW_PROMPT_TOK", "15768"))
    yarn = a.yarn_factor or (float(os.environ["SW_ROPE_YARN"]) if os.environ.get("SW_ROPE_YARN") else None)
    util = a.gpu_util or float(os.environ.get("SW_UTIL", "0.93"))
    eager = a.eager if a.eager is not None else _flag("OWN_EAGER", "0")
    attn_off = a.attention_off if a.attention_off is not None else _flag("SEALKV_ATTN_OFF", "0")
    rev = pinned_revision(a.model, a.revision)
    pm = resolve_legacy_mode(a.legacy_mode)

    gpu_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    N, GEN, GBASE = a.n, a.gen, a.gbase
    G = GBASE + GEN
    mml = prompt_tok + G + 64
    need_blocks = N * math.ceil(mml / 16)

    if a.dry_run:
        print(json.dumps(dict(
            model=a.model, revision=rev, plugin=int(plugin), kbits=kbits, vbits=vbits, prompt_tokens=prompt_tok,
            yarn_factor=yarn, gpu_util=util, eager=int(eager), attention_off=int(attn_off),
            n=N, gen=GEN, gbase=GBASE, max_model_len=mml, need_blocks=need_blocks,
            cuda_visible_devices=gpu_visible, **pm), indent=2))
        return

    os.environ.setdefault("SEALKV_KBITS", str(kbits))
    os.environ.setdefault("SEALKV_VBITS", str(vbits))
    if plugin:
        import sealkv_vllm.patch as _P
        _P.apply_sealkv_patches()
        import sealkv_vllm.backend as _B
        _B.register()
        SLOT_B = _B.SLOT_B
    else:
        SLOT_B = 141

    import torch  # noqa: F401  (imported after the plugin is installed)
    from vllm import LLM, SamplingParams

    kw = dict(model=a.model, enforce_eager=eager,
              **({"hf_overrides": {"rope_parameters": {"rope_type": "yarn", "factor": yarn,
                                                        "rope_theta": 1000000.0,
                                                        "original_max_position_embeddings": 32768}}}
                 if yarn else {}),
              gpu_memory_utilization=util, max_model_len=mml, dtype="bfloat16", max_num_seqs=N,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=mml + 64,
              **({} if eager else
                 {"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                         "cudagraph_capture_sizes": sorted({1, 2, 4, 8, 16, N})}}))
    if rev:
        kw.update(revision=rev, tokenizer_revision=rev)
    if plugin:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=need_blocks + 256)
    elif a.bf16_cache_blocks is not None:
        kw.update(block_size=16, num_gpu_blocks_override=a.bf16_cache_blocks)

    with ClockSampler(gpu_visible) as clk:
        llm = LLM(**kw)
        mem_after_init = smi_mem(gpu_visible)
        tok = llm.get_tokenizer()
        prompt = (SENT * max(1, prompt_tok // len(tok.encode(SENT)))).strip()
        nt = len(tok.encode(prompt))

        nb = None
        for path in ("llm_engine.cache_config.num_gpu_blocks", "llm_engine.vllm_config.cache_config.num_gpu_blocks"):
            o = llm
            try:
                for p in path.split("."):
                    o = getattr(o, p)
                nb = int(o)
                break
            except Exception:
                pass
        cap_ok = int(nb is None or nb >= need_blocks)

        audit = {"full_steps": 0, "preemptions": 0, "max_active": 0}
        strict = a.audit_residency or a.capacity_only
        full_durations = []
        previous_full = None
        if strict:
            scheduler = llm.llm_engine.engine_core.engine_core.scheduler
            schedule = scheduler.schedule

            def observed_schedule():
                nonlocal previous_full
                now = time.perf_counter()
                reply = schedule()
                steps = reply.num_scheduled_tokens
                audit["preemptions"] += len(reply.preempted_req_ids or ())
                audit["max_active"] = max(audit["max_active"], len(steps))
                if len(steps) == N and all(value == 1 for value in steps.values()):
                    audit["full_steps"] += 1
                    if plugin and audit["full_steps"] == 4 and "live_slots" not in audit:
                        from sealkv_vllm import backend as seal_backend
                        pool, = seal_backend._POOL.values()
                        live = sorted(pool.key2slot.values())
                        if len(set(live)) != N or pool.dummy in live:
                            raise RuntimeError(f"RESIDENCY_LIMIT logical slots {live}, requested {N}")
                        audit["live_slots"] = live
                        audit["pool_capacity"] = pool.SM
                    if previous_full is not None:
                        full_durations.append(now - previous_full)
                    previous_full = now
                else:
                    previous_full = None
                return reply

            scheduler.schedule = observed_schedule
            # The scheduler can serialize excess requests and still return valid outputs.
            # Reject a known capacity miss before timing an entire recomputed batch.
            actual_blocks = N * math.ceil((nt + G) / 16)
            if nb is None or nb < actual_blocks:
                raise RuntimeError(f"RESIDENCY_LIMIT available_blocks={nb} needed={actual_blocks}")
        elapsed64 = []
        if strict:
            # Compile and load native operators before the 64-token end-to-end measurement.
            llm.generate([{"prompt_token_ids": tok.encode(prompt)[:512]}] * N,
                         SamplingParams(max_tokens=2, temperature=0., ignore_eos=True), use_tqdm=False)
            audit.update(full_steps=0, preemptions=0, max_active=0)
            previous_full = None
            full_durations.clear()
            def generate64():
                before = audit["full_steps"]
                start = time.perf_counter()
                observed = llm.generate([prompt] * N, SamplingParams(max_tokens=64, temperature=0., ignore_eos=True),
                                        use_tqdm=False)
                elapsed = time.perf_counter() - start
                if len(observed) != N or any(len(x.outputs[0].token_ids) != 64 for x in observed):
                    raise RuntimeError("Incomplete 64-token generation")
                if audit["full_steps"] == before or audit["preemptions"]:
                    raise RuntimeError(f"RESIDENCY_LIMIT {audit}")
                return elapsed
            first64 = generate64()
            screening_steps = full_durations[2:-2] or full_durations
            audit["screen_steady_ms"] = [t * 1000 for t in screening_steps]
            audit["screen_tokps"] = N / statistics.median(screening_steps) if screening_steps else None
            if a.capacity_only:
                elapsed64 = [generate64() for _ in range(a.e2e_reps)] if a.e2e_reps > 1 else [first64]
                print("CAPACITY " + json.dumps(dict(N=N, prompt=nt, audit=audit, seconds=elapsed64, first64=first64,
                                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                                    num_gpu_blocks=nb, need_blocks=actual_blocks)))
                return
        spB = SamplingParams(max_tokens=GBASE, temperature=0.0, ignore_eos=True)
        spG = SamplingParams(max_tokens=G, temperature=0.0, ignore_eos=True)
        if not strict:
            llm.generate([prompt] * N, SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True))
        tb, tg, txt = [], [], ""
        for rep in range(a.reps):
            order = ((spB, tb), (spG, tg)) if rep % 2 == 0 else ((spG, tg), (spB, tb))
            legs = {}
            for sampling, samples in order:
                start = time.perf_counter()
                before = audit["full_steps"]
                leg = llm.generate([prompt] * N, sampling, use_tqdm=False)
                samples.append(time.perf_counter() - start)
                legs[sampling.max_tokens] = leg
                if strict and (audit["full_steps"] == before or audit["preemptions"]):
                    raise RuntimeError(f"RESIDENCY_LIMIT {audit}")
            ob, og = legs[GBASE], legs[G]
            for o, want in ((ob, GBASE), (og, G)):
                bad = [len(x.outputs[0].token_ids) for x in o if len(x.outputs[0].token_ids) != want]
                assert len(o) == N and not bad, f"token-count mismatch: wanted {N} x {want}, got {bad[:4]}"
            txt = og[0].outputs[0].text[:80]
            if strict:
                elapsed64.append(generate64())
    clk_min, clk_med = clk.stats()
    if plugin and torch.version.hip:
        from sealkv.kernels.native_hip import backend

    dec = (statistics.median(tg) - statistics.median(tb)) / GEN
    paired = sorted((g - b) / GEN * 1e3 for g, b in zip(tg, tb))
    dec_paired = statistics.median(paired)
    S = nt + GBASE + GEN

    dense_B = 2 * LAYERS * N * S * HKV * D * 2
    ours_B = LAYERS * N * (384 * HKV * D * 2 * 2 + max(S - 384, 0) * HKV * SLOT_B)
    print("SWEEP " + json.dumps(dict(
        own=int(plugin), eager=int(eager), attention_off=int(attn_off),
        N=N, S=S, prompt=nt, gbase=GBASE, gen=GEN, reps=a.reps,
        decode_ms=dec * 1e3, tokps=N / dec,
        decode_ms_paired=dec_paired, tokps_paired=1000*N/dec_paired, paired_ms=paired,
        paired_spread_ms=(paired[-1] - paired[0]) if len(paired) > 1 else 0.0,
        t_base_s=tb, t_long_s=tg,
        kv_bytes_per_step=(ours_B if plugin else dense_B),
        kv_read_TBps=(ours_B if plugin else dense_B) / dec / 1e12,
        dense_equiv_TBps=dense_B / dec / 1e12,
        num_gpu_blocks=nb, need_blocks=need_blocks, capacity_ok=cap_ok, bf16_blocks_override=a.bf16_cache_blocks,
        mem_used_MiB=mem_after_init, mem_peak_MiB=smi_mem(gpu_visible), text=txt,
        mem_frac=util, audit=audit if strict else None, seconds_64=elapsed64,
        first64=first64 if strict else None, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        decode_backend=(backend() if plugin else "vllm")
                       if torch.version.hip else "fa3", yarn_factor=(yarn or 1.0),
        clk_min=clk_min, clk_med=clk_med, **pm)))


if __name__ == "__main__":
    main()
