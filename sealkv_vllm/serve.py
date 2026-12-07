#!/usr/bin/env python3
"""``python -m sealkv_vllm.serve``: starts vLLM 0.16.0's OpenAI server with the SealKV plugin.

The plugin is installed in every process, including the spawned engine-core child, because
the patches are plain module state that a fresh interpreter does not inherit.

Wrapper-only flags (stripped before vLLM sees ``sys.argv``):
  --kv sealkv|bf16              sealkv (default): install the plugin. bf16: no plugin.
  --sealkv-dry-run              Parse and print the engine config, then exit. No GPU needed.
  --sealkv-pool-bytes-per-tok N SEALKV_POOL_BYTES_PER_TOK (default 1: vLLM's paged pool is
                                bookkeeping only; the plugin stores the KV itself).
  --legacy-mode                  sets SEALKV_LEGACY_MODE=1 (reference kernel paths; see
                                sealkv_vllm.modes).

With ``--kv sealkv`` the wrapper adds, and says so, the flags the backend needs when they are
missing (``--attention-backend CUSTOM --kv-cache-dtype sealkv --no-enable-prefix-caching
--no-enable-chunked-prefill --num-gpu-blocks-override --max-num-batched-tokens
--compilation-config``). It refuses flags the backend cannot serve (``--enforce-eager``,
``--enable-prefix-caching``, ``--enable-chunked-prefill``, and PP>1).
"""
import json
import math
import os
import runpy
import sys
import typing

_TAG = f"sealkv-wrap:pid{os.getpid()}"


def _say(msg):
    print(f"[{_TAG}] {msg}", flush=True)


def _fatal(msg):
    print(f"[{_TAG}] FATAL: {msg}", flush=True)
    raise SystemExit(2)


# ---------------------------------------------------------------- parent: argv -> env
WRAP_VALUE_FLAGS = {"--kv", "--sealkv-pool-bytes-per-tok"}
WRAP_BOOL_FLAGS = {"--sealkv-dry-run", "--legacy-mode"}
FORBIDDEN = {"--enforce-eager": "the fused plugin needs CUDA graphs",
             "--enable-prefix-caching": "not supported by the SealKV backend",
             "--enable-chunked-prefill": "not supported by the SealKV backend (prompts are sealed whole)"}


def _flag_value(flags, name):
    """value of --name (either '--name v' or '--name=v'), or None."""
    for i, a in enumerate(flags):
        if a == name and i + 1 < len(flags):
            return flags[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def _has_flag(flags, name):
    return any(a == name or a.startswith(name + "=") for a in flags)


def _run():
    """Runs the wrapper. Importing this module does nothing: the body runs only when the
    module is executed directly or re-imported as a spawned child (``__mp_main__``)."""
    if "SEALKV_WRAP_KV" not in os.environ:          # ---- PARENT invocation
        argv, wrap, passthrough = sys.argv[1:], {}, []
        i = 0
        while i < len(argv):
            a = argv[i]
            if a in WRAP_VALUE_FLAGS and i + 1 < len(argv):
                wrap[a] = argv[i + 1]; i += 2
            elif a in WRAP_BOOL_FLAGS:
                wrap[a] = "1"; i += 1
            else:
                passthrough.append(a); i += 1
        kv = wrap.get("--kv", "sealkv").lower()
        if kv not in ("sealkv", "bf16", "fp16"):
            _fatal(f"--kv must be sealkv or bf16, got {kv!r}")
        os.environ["SEALKV_WRAP_KV"] = kv
        os.environ["SEALKV_WRAP_DRYRUN"] = wrap.get("--sealkv-dry-run", "0")
        if wrap.get("--legacy-mode") == "1":
            os.environ["SEALKV_LEGACY_MODE"] = "1"
        if kv == "sealkv":
            os.environ["SEALKV_POOL_BYTES_PER_TOK"] = wrap.get(
                "--sealkv-pool-bytes-per-tok", os.environ.get("SEALKV_POOL_BYTES_PER_TOK", "1"))
            # SEALKV_WRAP_ALLOW_EAGER=1 is for validation runs only: the shadow checker
            # (SEALKV_SHADOW) does host syncs that cannot run inside CUDA-graph capture.
            # Do not use it for timing.
            allow_eager = os.environ.get("SEALKV_WRAP_ALLOW_EAGER") == "1"
            for f, why in FORBIDDEN.items():
                if f == "--enforce-eager" and allow_eager:
                    if _has_flag(passthrough, f):
                        _say("VALIDATION MODE: --enforce-eager permitted by SEALKV_WRAP_ALLOW_EAGER=1")
                    continue
                if _has_flag(passthrough, f):
                    _fatal(f"{f} is incompatible with --kv sealkv: {why}")
            if any(x.startswith(("--speculative-config", "--speculative_config")) for x in passthrough):
                _fatal("speculative decoding is not supported with --kv sealkv")
            pp = _flag_value(passthrough, "--pipeline-parallel-size")
            if pp not in (None, "1"):
                _fatal("pipeline parallelism is not supported by the SealKV backend")
            for f, want in (("--attention-backend", "CUSTOM"), ("--kv-cache-dtype", "sealkv")):
                got = _flag_value(passthrough, f)
                if got is None:
                    passthrough += [f, want]; _say(f"injected {f} {want}")
                elif got.upper() != want.upper():
                    _fatal(f"{f} {got!r} conflicts with --kv sealkv (needs {want})")
            for f in ("--no-enable-prefix-caching", "--no-enable-chunked-prefill"):
                if not _has_flag(passthrough, f):
                    passthrough.append(f); _say(f"injected {f}")
            mml = _flag_value(passthrough, "--max-model-len")
            if mml is None:
                _fatal("--max-model-len is required (sizes the SealKV pool and the block override)")
            mml = int(mml)
            n = _flag_value(passthrough, "--max-num-seqs")
            if n is None:
                n = 2; passthrough += ["--max-num-seqs", "2"]
                _say("injected --max-num-seqs 2 (each slot costs a fixed per-token-per-head byte "
                     "budget at max_model_len; see the README's memory-sizing section)")
            n = int(n)
            bs = int(_flag_value(passthrough, "--block-size") or 16)
            if not _has_flag(passthrough, "--num-gpu-blocks-override"):
                nb = n * math.ceil(mml / bs) + 256          # enough blocks that vLLM never preempts
                passthrough += ["--num-gpu-blocks-override", str(nb)]
                _say(f"injected --num-gpu-blocks-override {nb} (= {n} x ceil({mml}/{bs}) + 256)")
            if not _has_flag(passthrough, "--max-num-batched-tokens"):
                passthrough += ["--max-num-batched-tokens", str(mml + 64)]
                _say(f"injected --max-num-batched-tokens {mml + 64} (chunked prefill off => must be >= max_model_len)")
            if not _has_flag(passthrough, "--compilation-config"):
                # vLLM drops capture sizes above max_num_batched_tokens, so they are not injected
                try:
                    mnbt = int(_flag_value(passthrough, "--max-num-batched-tokens"))
                except ValueError:                  # a human-readable value such as 16k: vLLM parses it
                    mnbt = None
                sizes = sorted(x for x in {s for s in (1, 2, 4, 8, 16) if s <= n} | {n}
                               if mnbt is None or x <= mnbt)
                if not sizes:
                    _fatal(f"no CUDA-graph capture size fits --max-num-batched-tokens {mnbt}")
                cc = {"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": sizes}
                passthrough += ["--compilation-config", json.dumps(cc)]
                _say(f"injected --compilation-config {json.dumps(cc)} (explicit sizes: vLLM emits an "
                     "empty capture list at a large max_num_batched_tokens otherwise)")
        sys.argv = ["vllm.entrypoints.openai.api_server"] + passthrough
        _say(f"published env: SEALKV_WRAP_KV={kv!r} SEALKV_POOL_BYTES_PER_TOK="
             f"{os.environ.get('SEALKV_POOL_BYTES_PER_TOK')!r} SEALKV_LEGACY_MODE="
             f"{os.environ.get('SEALKV_LEGACY_MODE', '0')!r}")
        _say(f"passthrough argv: {passthrough}")

    # ---------------------------------------------------------------- EVERY process: install
    kv = os.environ["SEALKV_WRAP_KV"]

    if kv in ("bf16", "fp16"):
        _say("BF16 baseline -- SealKV plugin NOT installed")
    else:
        import sealkv_vllm
        _resolved = sealkv_vllm.install()   # patches, backend registration, mode resolution (prints its own line)

        # ---- startup self-check (module state) ----
        import vllm.engine.arg_utils as _au
        import vllm.config.cache as _cache
        from vllm.v1.attention.backends.registry import AttentionBackendEnum as _ABE
        from vllm.model_executor.layers.attention.attention import Attention as _Attn
        import vllm.v1.core.single_type_kv_cache_manager as _st
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as _GMR
        from sealkv_vllm.spec import SealKVFullAttentionSpec as _Spec
        import vllm.envs as _envs
        _B = sealkv_vllm.backend
        _probs = []
        if _ABE.CUSTOM.get_class() is not _B.SealKVAttentionBackend:
            _probs.append(f"CUSTOM -> {_ABE.CUSTOM.get_path()}")
        if "sealkv" not in typing.get_args(_cache.CacheDType) or "sealkv" not in typing.get_args(_au.CacheDType):
            _probs.append("CacheDType Literal lacks 'sealkv' (argparse choices would reject --kv-cache-dtype sealkv)")
        if not getattr(_Attn, "_sealkv_spec_patched", False):
            _probs.append("Attention.get_kv_cache_spec NOT patched")
        if _st.spec_manager_map.get(_Spec) is not _st.FullAttentionManager:
            _probs.append("spec_manager_map lacks SealKVFullAttentionSpec")
        if _GMR._update_states.__module__ != "sealkv_vllm.backend":
            _probs.append("GPUModelRunner._update_states finish hook NOT installed")
        if _GMR._is_uniform_decode.__module__ != "sealkv_vllm.backend":
            _probs.append("GPUModelRunner._is_uniform_decode prompt guard NOT installed")
        if _envs.VLLM_USE_V2_MODEL_RUNNER:
            _probs.append("VLLM_USE_V2_MODEL_RUNNER is on (finish hook targets the V1 runner)")
        if _probs:
            _fatal("SealKV plugin not installed correctly: " + "; ".join(_probs))
        _say(f"plugin installed: CUSTOM -> {_ABE.CUSTOM.get_path()}, CacheDType+=sealkv, "
             f"finish hook on V1 GPUModelRunner, SEALKV_POOL_BYTES_PER_TOK="
             f"{os.environ.get('SEALKV_POOL_BYTES_PER_TOK')}, mode=" +
             ("legacy" if _resolved["legacy_mode"] == "1" else "default") + " " +
             " ".join(f"{k}={v}" for k, v in _resolved.items() if k != "legacy_mode"))

        # ---- engine-config self-check (runs in the PARENT: api_server -> create_engine_config) ----
        _orig_cec = _au.EngineArgs.create_engine_config

        def _checked_create_engine_config(self, *a, **kw):
            cfg = _orig_cec(self, *a, **kw)
            from vllm.config.compilation import CUDAGraphMode
            cc, sc, mc, pc = cfg.cache_config, cfg.scheduler_config, cfg.model_config, cfg.parallel_config
            comp, ac = cfg.compilation_config, cfg.attention_config
            probs = []
            if cc.cache_dtype != "sealkv": probs.append(f"cache_dtype={cc.cache_dtype!r}")
            if ac.backend is not _ABE.CUSTOM: probs.append(f"attention backend={ac.backend!r}")
            if cc.enable_prefix_caching: probs.append("prefix caching ON")
            if sc.enable_chunked_prefill: probs.append("chunked prefill ON")
            if os.environ.get("SEALKV_WRAP_ALLOW_EAGER") != "1":
                if mc.enforce_eager: probs.append("enforce_eager ON")
                if comp.cudagraph_mode == CUDAGraphMode.NONE or not comp.cudagraph_capture_sizes:
                    probs.append(f"cudagraphs off (mode={comp.cudagraph_mode}, sizes={comp.cudagraph_capture_sizes})")
            if cfg.speculative_config is not None:
                probs.append("speculative decoding is not supported")
            if pc.pipeline_parallel_size != 1: probs.append("PP > 1")
            if cc.num_gpu_blocks_override is None: probs.append("num_gpu_blocks_override unset (pool assumes no preemption)")
            nL, nkh = mc.get_num_layers(pc), mc.get_num_kv_heads(pc)
            Hq, D = mc.get_num_attention_heads(pc), mc.get_head_size()
            if D != 128: probs.append(f"head_size {D} (kernel is HDIM=128 only)")
            if Hq % nkh or Hq // nkh > 8: probs.append(f"Hq/Hkv = {Hq}/{nkh} (kernel needs G*qlen <= 8)")
            if probs:
                _fatal("engine config rejected for --kv sealkv: " + "; ".join(probs))
            mml, n = mc.max_model_len, sc.max_num_seqs
            from sealkv.bits import bytes_per_token_head, per_slot_bytes
            _kb = int(os.environ.get("SEALKV_KBITS", "4"))
            _vb = int(os.environ.get("SEALKV_VBITS", "4"))
            _slot_b = bytes_per_token_head(_kb, _vb, D=D)
            per_slot = per_slot_bytes(mml, _kb, _vb, nL, nkh, D=D)
            _say(f"ENGINE CONFIG OK: attn=CUSTOM/{_ABE.CUSTOM.get_path().rsplit('.',1)[1]} kv_cache_dtype=sealkv "
                 f"cudagraph_mode={comp.cudagraph_mode.name} sizes={comp.cudagraph_capture_sizes} "
                 f"prefix_caching={cc.enable_prefix_caching} chunked_prefill={sc.enable_chunked_prefill} "
                 f"enforce_eager={mc.enforce_eager} max_model_len={mml} max_num_seqs={n} "
                 f"max_num_batched_tokens={sc.max_num_batched_tokens} block_size={cc.block_size} "
                 f"num_gpu_blocks_override={cc.num_gpu_blocks_override} layers={nL} kv_heads={nkh} q_heads={Hq} "
                 f"head_dim={D} G={Hq // nkh}; codec=K{_kb}V{_vb} ({_slot_b} B/tok/head); "
                 f"SealKV pool ~{per_slot * (n + 1) / 2**30:.1f} GiB "
                 f"({n}+1 slots x {per_slot / 2**30:.2f} GiB, allocated at first attention forward)")
            return cfg

        _au.EngineArgs.create_engine_config = _checked_create_engine_config

        # ---- model self-check (runs in the ENGINE-CORE CHILD after weights load) ----
        _orig_load = _GMR.load_model

        def _checked_load_model(self, *a, **kw):
            r = _orig_load(self, *a, **kw)
            layers = [m for m in self.get_model().modules() if isinstance(m, _Attn)]
            bad = sorted({type(m.impl).__name__ for m in layers if not isinstance(m.impl, _B.SealKVImpl)})
            if not layers or bad:
                _fatal(f"attention did NOT route to SealKVImpl: {len(layers)} Attention layers, impls={bad}")
            _say(f"MODEL OK: {len(layers)} Attention layers -> SealKVImpl "
                 f"(backend {layers[0].attn_backend.__name__}), kv_cache_dtype="
                 f"{self.vllm_config.cache_config.cache_dtype}, runner={type(self).__module__}")
            return r

        _GMR.load_model = _checked_load_model

    # ---------------------------------------------------------------- parent only: exec / dry-run
    if os.environ.get("SEALKV_WRAPPER_INVOKED") != "1":
        os.environ["SEALKV_WRAPPER_INVOKED"] = "1"       # inherited by the spawned EngineCore
        if os.environ.get("SEALKV_WRAP_DRYRUN") == "1":
            from vllm.utils.argparse_utils import FlexibleArgumentParser
            from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
            from vllm.engine.arg_utils import AsyncEngineArgs
            args = make_arg_parser(FlexibleArgumentParser()).parse_args(sys.argv[1:])
            validate_parsed_serve_args(args)
            ea = AsyncEngineArgs.from_cli_args(args)
            _say("DRY-RUN parsed OK: " + json.dumps({
                "model": ea.model, "served_model_name": ea.served_model_name, "kv_cache_dtype": ea.kv_cache_dtype,
                "attention_backend": str(ea.attention_backend), "enforce_eager": ea.enforce_eager,
                "enable_prefix_caching": ea.enable_prefix_caching, "enable_chunked_prefill": ea.enable_chunked_prefill,
                "max_model_len": ea.max_model_len, "max_num_seqs": ea.max_num_seqs,
                "max_num_batched_tokens": ea.max_num_batched_tokens, "num_gpu_blocks_override": ea.num_gpu_blocks_override,
                "gpu_memory_utilization": ea.gpu_memory_utilization, "block_size": ea.block_size,
                "cudagraph_mode": str(ea.compilation_config.cudagraph_mode),
                "cudagraph_capture_sizes": ea.compilation_config.cudagraph_capture_sizes,
                "speculative_config": ea.speculative_config,
                "enable_log_requests": ea.enable_log_requests, "port": args.port}, default=str))
            raise SystemExit(0)
        _say("exec vllm.entrypoints.openai.api_server")
        runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


if __name__ in ("__main__", "__mp_main__"):
    _run()