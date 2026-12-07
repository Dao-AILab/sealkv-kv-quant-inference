"""Mixed-lifetime stress test of the SealKV decode path under vLLM continuous batching. The
workload has more requests than slots (max_num_seqs), prompts from 60 to 3000 tokens (below 128,
below 384, and long), and generation lengths that make requests finish at different times. New
requests join mid-decode, slots are freed and recycled, and CUDA-graph replays include padding rows.

Modes (one process each; ``--mode all`` runs them and compares the results):
  shadow     eager, with SEALKV_SHADOW, SEALKV_STRICT and SEALKV_SLOTCHECK. Every layer of every
             decode step is compared against fp32 attention on a bf16 shadow KV. Any LUT/host slot
             disagreement aborts. At the end every slot must have been freed by the finish hook.
             Uses ``--model``, unless ``--shadow-model`` overrides it for this sub-mode only.
  graph      CUDA graphs on, greedy: token ids.
  eager      same requests, eager, greedy: token ids. Offline generate() schedules the same
             requests identically, so eager and graph see the same batch composition each step.
  eager2     a second, independent eager run (K2V2 only), to check that eager execution is
             bitwise deterministic.
  nocompile  CUDA graphs requested with compilation_config mode NONE. This disables Inductor and
             skips graph capture, so the output should equal eager (K2V2 only).
  bf16       stock vLLM bf16, greedy: reference tokens for the agreement report.

Graph vs eager: at K4V4 and K4V2 the two token streams must be identical, and this is gated. At
K2V2 they are not always identical. vLLM's Inductor-compiled forward is not bitwise identical to
its eager forward, and K2V2's thin 2-bit/2-bit margin lets that noise flip a greedy argmax now and
then. At K2V2, graph vs eager is therefore reported but not gated. The K2V2 gates are eager vs
eager2 (determinism) and nocompile vs eager (identical).

Shadow model: the K2V2 shadow check runs on a larger model by default (SEALKV_LIVE_MODEL_K2V2_SHADOW,
see test_live_checks.py), because K2V2 is below its operating range on the 0.6B model. At K2V2 the
shadow max is reported but not gated; the shadow median (gated below 0.15) is the main signal.
K4V4 and K4V2 gate both the median and the max (below 0.30) on the default model.

K2V2 kernel pin: the K2V2 subprocesses run with SEALKV_CFG=32,2,12. Without a pin, the live
autotune can pick different, valid, nearly tied kernel configs in separate processes, which would
make eager vs eager2 also test autotune agreement. The pin is set only in each subprocess's
environment.

Usage: stress_vllm_sealkv.py --gpu-id 0 --mode all --out /path/prefix [--model Qwen/Qwen3-8B]
       [--shadow-model Qwen/Qwen3-8B]
"""
from __future__ import annotations
import argparse, json, os, statistics, subprocess, sys

PROMPTS = [60, 100, 130, 300, 383, 384, 400, 900, 1500, 2000, 700, 200, 1200, 3000]
GENS = [40, 300, 120, 80, 200, 60, 250, 150, 90, 70, 180, 260, 110, 50]
SENT = ("The transformer architecture processes tokens through stacked attention "
        "and feed-forward layers, and the key-value cache stores past keys and "
        "values so each new token attends to the full history without recomputation. ")
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi "
         "rho sigma tau upsilon phi chi psi omega").split()

# Read the width from the same env vars test_live_checks.py and the backend use.
KBITS = int(os.environ.get("SEALKV_KBITS", "4"))
VBITS = int(os.environ.get("SEALKV_VBITS", "4"))
IS_K2V2 = (KBITS == 2 and VBITS == 2)

# Ceiling for the shadow max relative error (not applied at K2V2, see the module docstring).
SHADOW_MAX_DEFAULT = 0.30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--mode", required=True,
                    choices=["shadow", "graph", "eager", "eager2", "nocompile", "bf16", "all"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--shadow-model", default=None,
                    help="override --model for the shadow sub-mode only, under --mode all")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--out", required=True, help="output prefix (files <out>.<mode>.json)")
    a = ap.parse_args()
    if a.mode == "all":
        modes = ["shadow", "eager", "graph", "bf16"]
        if IS_K2V2:
            # K2V2: check eager determinism and nocompile==eager instead of graph==eager.
            modes += ["eager2", "nocompile"]
        res = {}
        for mode in modes:
            env = dict(os.environ)
            model = a.model
            if mode == "shadow":
                env.update(SEALKV_SHADOW=a.out + ".shadow.log", SEALKV_STRICT="1", SEALKV_SLOTCHECK="1",
                           SEALKV_SLOTLOG=a.out + ".slotlog")
                if a.shadow_model:
                    model = a.shadow_model
            if IS_K2V2:
                # Pin the fused kernel config so the K2V2 sub-modes (separate processes) are
                # comparable. Same value and pattern as release_live_checks.py's cfgpin check.
                # The ambient environment is not changed.
                env["SEALKV_CFG"] = "32,2,12"
            r = subprocess.run([sys.executable, __file__, "--gpu-id", str(a.gpu_id), "--mode", mode,
                                "--model", model, "--max-num-seqs", str(a.max_num_seqs), "--out", a.out]
                               + (["--revision", a.revision] if a.revision else []),
                               env=env, capture_output=True, text=True)
            ok = r.returncode == 0
            print(f"[stress] mode={mode} rc={r.returncode}" + (f" model={model}" if mode == "shadow" else ""))
            if not ok:
                print(r.stdout[-3000:]); print(r.stderr[-3000:]); sys.exit(1)
            res[mode] = json.load(open(f"{a.out}.{mode}.json"))
        # ---- report
        sh = res["shadow"]
        shadow_max_ok = sh["max"] < SHADOW_MAX_DEFAULT
        print(f"[stress] SHADOW: model={sh['model']} samples={sh['samples']} "
              f"median_rel_err={sh['median']:.5f} (gated, < 0.15) "
              f"short_rows_seen={sh['short_rows']} "
              f"slots: freed_by_hook={sh['n_freed']} reclaimed_by_fallback={sh['n_reclaimed']} "
              f"live_at_end={sh['live_at_end']} (<= max_num_seqs) lifecycle_ok={sh['lifecycle_ok']} "
              f"slotlog={sh['slotlog']}")
        if IS_K2V2:
            # K2V2: the shadow max is reported, not gated. The median stays gated.
            print(f"[stress] SHADOW MAX (K2V2, reported not gated): {sh['max']:.5f} "
                  f"vs ceiling {SHADOW_MAX_DEFAULT} ({'clears it' if shadow_max_ok else 'exceeds it'})")
        else:
            print(f"[stress] SHADOW MAX (gated, < {SHADOW_MAX_DEFAULT}): {sh['max']:.5f}")
        e, g, b = res["eager"]["tokens"], res["graph"]["tokens"], res["bf16"]["tokens"]
        ident = sum(1 for x, y in zip(e, g) if x == y)
        fr = []
        for x, y in zip(e, b):
            m = min(len(x), len(y)); fr.append(sum(1 for i in range(m) if x[i] == y[i]) / max(m, 1))
        print(f"[stress] SEALKV(eager) vs BF16: mean token agreement {statistics.mean(fr):.3f}, "
              f"per request {[round(f, 2) for f in fr]}")
        base_ok = (sh["median"] < 0.15 and sh["lifecycle_ok"] and not sh["slotlog"]
                  and (IS_K2V2 or shadow_max_ok))
        if IS_K2V2:
            # K2V2: GRAPH vs EAGER is reported, not gated (see the module docstring). Gated
            # instead on two properties that hold by design: eager is deterministic, and
            # disabling Inductor (nocompile) reproduces eager bitwise.
            print(f"[stress] GRAPH vs EAGER (reported, not gated): identical token streams "
                  f"{ident}/{len(e)}")
            e2, nc = res["eager2"]["tokens"], res["nocompile"]["tokens"]
            ident_e2 = sum(1 for x, y in zip(e, e2) if x == y)
            ident_nc = sum(1 for x, y in zip(e, nc) if x == y)
            print(f"[stress] EAGER vs EAGER2 (determinism, gated): identical token streams "
                  f"{ident_e2}/{len(e)}")
            print(f"[stress] NOCOMPILE vs EAGER (bitwise, gated): identical token streams "
                  f"{ident_nc}/{len(e)}")
            ok = base_ok and ident_e2 == len(e) and ident_nc == len(e)
        else:
            print(f"[stress] GRAPH vs EAGER (same batches): identical token streams {ident}/{len(e)}")
            ok = base_ok and ident == len(e)
        print(f"[stress] {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu_id)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")
    os.environ.setdefault("VLLM_DISABLE_USAGE_STATS", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("SEALKV_POOL_BYTES_PER_TOK", "1")
    own = a.mode != "bf16"
    _B = None
    if own:
        import sealkv_vllm
        sealkv_vllm.install()
        import sealkv_vllm.backend as _B
    from vllm import LLM, SamplingParams
    n = a.max_num_seqs
    mml = max(p + g for p, g in zip(PROMPTS, GENS)) + 64
    # eager2 is a second eager run (determinism check). nocompile keeps enforce_eager False,
    # so the engine is built on the graph path; with Inductor disabled, its output should equal
    # eager.
    eager = a.mode in ("shadow", "eager", "eager2", "bf16")
    kw = dict(model=a.model, enforce_eager=eager, gpu_memory_utilization=0.85,
              max_model_len=mml, dtype="bfloat16", max_num_seqs=n,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=mml + 64)
    if a.revision:
        kw["revision"] = a.revision
    if a.mode == "nocompile":
        kw["compilation_config"] = {"mode": "NONE"}
    elif not eager:
        kw["compilation_config"] = {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                    "cudagraph_capture_sizes": sorted({1, 2, 4, 8, n})}
    if own:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=(n * mml + 15) // 16 + 256)
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    prompts = []
    for i, tgt in enumerate(PROMPTS):
        # distinct prompts (a word tag + repeated sentence) trimmed to ~tgt tokens
        base = f"Request {WORDS[i]} {WORDS[(i * 7) % len(WORDS)]}: " + SENT * (tgt // len(tok.encode(SENT)) + 1)
        ids = tok.encode(base)[:tgt]
        prompts.append(tok.decode(ids))
    sps = [SamplingParams(max_tokens=g, temperature=0.0, ignore_eos=True) for g in GENS]
    outs = llm.generate(prompts, sampling_params=sps, use_tqdm=False)
    tokens = [list(o.outputs[0].token_ids) for o in outs]
    result = {"mode": a.mode, "model": a.model, "tokens": tokens,
              "prompt_tok": [len(o.prompt_token_ids) for o in outs]}
    if a.mode == "shadow":
        errs, short = [], 0
        for line in open(os.environ["SEALKV_SHADOW"]):
            if "rel_err=" in line:
                errs.append(float(line.rsplit("rel_err=", 1)[1]))
                Ls = line.split("L=")[1].split(" smx=")[0]
                short += sum(1 for x in json.loads(Ls) if x < 384)
        errs.sort()
        pool = next(iter(_B._POOL.values()))
        # vLLM reports a request as finished at the START of the next step, so the last
        # wave (<= max_num_seqs requests) is still mapped when generate() returns; every
        # earlier request must have been freed by the finish hook, none by the fallback.
        result.update(samples=len(errs), median=statistics.median(errs) if errs else 9.9,
                      max=errs[-1] if errs else 9.9, short_rows=short,
                      live_at_end=len(pool.key2slot), n_freed=pool.n_freed, n_reclaimed=pool.n_reclaimed,
                      lifecycle_ok=(len(pool.key2slot) <= n and pool.n_freed >= len(PROMPTS) - n
                                    and pool.n_reclaimed == 0),
                      slotlog=os.path.exists(os.environ.get("SEALKV_SLOTLOG", "/nonexistent")))
        assert errs, "no shadow samples"
    json.dump(result, open(f"{a.out}.{a.mode}.json", "w"))
    print(f"[stress] mode={a.mode} done: {len(tokens)} requests, gen lens {[len(t) for t in tokens]}")


if __name__ == "__main__":
    main()
