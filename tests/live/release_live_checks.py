"""Live-engine release checks for the SealKV vLLM backend. These need a real vLLM engine. Each
check runs in its own process, so a refused engine cannot affect the next check.

  restart   two engines built one after another in ONE process: the second must serve
            correctly with fresh stores, and its greedy output must equal the first engine's
            on the same prompts.
  prefix    enable_prefix_caching=True must be REFUSED at startup (two requests could share
            their first block, hence one store slot).
  chunked   enable_chunked_prefill=True must be REFUSED (a prompt would arrive in pieces).
  spec      a speculative_config must be REFUSED at startup.
  batchmix  one engine, requests of very different lengths and lifetimes, greedy: token ids
            must match a bf16 run of the same prompts token for token.
  cfgpin_repro  two INDEPENDENT processes, each with SEALKV_CFG pinned to the same kernel
            config: greedy output must be bitwise identical. This is the regression test for
            SEALKV_CFG's reproducibility guarantee. The live GPU-timing autotune in
            `_tune_kernel` is not reproducible bit-for-bit across processes or under shared-GPU
            load. Every candidate config is numerically correct but they are not bitwise
            identical to each other, so pinning is the way to get bitwise reproducibility.
            Does not touch the ambient environment's own SEALKV_CFG.

Usage: release_live_checks.py --gpu-id 0 --check all --out <prefix> [--model Qwen/Qwen3-8B]
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys

PROMPTS = ["What is 2+2? Answer with a number.",
           "Name three primary colors.",
           "Write one short sentence about the ocean.",
           "List the first five prime numbers.",
           "Say hello in French."]
LONG = ("The transformer architecture processes tokens through stacked attention and "
        "feed-forward layers, and the key-value cache stores past keys and values. ")


def _env(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for k, v in {"VLLM_LOGGING_LEVEL": "WARNING", "VLLM_USE_DEEP_GEMM": "0",
                 "VLLM_DEEP_GEMM_WARMUP": "skip", "VLLM_DISABLE_USAGE_STATS": "1",
                 "DO_NOT_TRACK": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                 "SEALKV_POOL_BYTES_PER_TOK": "1"}.items():
        os.environ.setdefault(k, v)


def _plugin():
    import sealkv_vllm
    sealkv_vllm.install()
    import sealkv_vllm.backend as B
    return B


def _llm(own, mml, nseq, model, revision, **extra):
    from vllm import LLM
    kw = dict(model=model, enforce_eager=False, max_model_len=mml, dtype="bfloat16",
              gpu_memory_utilization=0.85, max_num_seqs=nseq, enable_prefix_caching=False,
              enable_chunked_prefill=False, max_num_batched_tokens=max(8192, mml + 64),
              compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE",
                                  "cudagraph_capture_sizes": sorted({1, 2, 4, 8, nseq})})
    if revision:
        kw["revision"] = revision
    kw.update(extra)
    if own:
        import math
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=nseq * math.ceil(mml / 16) + 256)
    return LLM(**kw)


def _drop(llm, B):
    """Release everything the finished engine holds: ours explicitly, vLLM's by dropping
    the object and its process group."""
    import gc, torch
    del llm
    try:
        from vllm.distributed.parallel_state import (destroy_distributed_environment,
                                                     destroy_model_parallel)
        destroy_model_parallel(); destroy_distributed_environment()
    except Exception:
        pass
    B.release(force=True)          # the engine object is gone; the last wave is still mapped
    gc.collect(); torch.cuda.empty_cache()
    free, tot = torch.cuda.mem_get_info()
    print(f"[drop] free {free / 2**30:.1f} / {tot / 2**30:.1f} GiB after releasing the engine", flush=True)


def check_restart(a):
    """Two engines in one process. gpu_memory_utilization is deliberately low (0.45) so the
    check is about OUR state handling (fresh stores, layer numbering, identical outputs) and
    not about whether vLLM itself returns every byte of the first engine's weights."""
    B = _plugin()
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=24)
    outs = []
    for engine in range(2):
        llm = _llm(True, 1024, 4, a.model, a.revision, gpu_memory_utilization=0.45)
        o = llm.generate(PROMPTS, sampling_params=sp, use_tqdm=False)
        outs.append([list(x.outputs[0].token_ids) for x in o])
        pool = next(iter(B._POOL.values()))
        print(f"[restart] engine {engine}: pool sig={pool.sig} layers={pool.n_impls} "
              f"live={len(pool.key2slot)} freed={pool.n_freed} reclaimed={pool.n_reclaimed}", flush=True)
        del o
        _drop(llm, B)
    same = sum(1 for x, y in zip(*outs) if x == y)
    print(f"[restart] identical outputs across engines: {same}/{len(PROMPTS)}", flush=True)
    return {"identical": same, "n": len(PROMPTS), "ok": same == len(PROMPTS)}


def _expect_refusal(a, kw, needle):
    _plugin()
    try:
        _llm(True, 1024, 4, a.model, a.revision, **kw)
    except Exception as e:                      # noqa: BLE001 - any refusal is fine, message matters
        msg = str(e)
        ok = needle in msg
        print(f"[refusal] {kw}: {'REFUSED' if ok else 'raised but wrong message'}: {msg[:200]}", flush=True)
        return {"refused": ok, "msg": msg[:300], "ok": ok}
    print(f"[refusal] {kw}: ENGINE STARTED -- guard missing", flush=True)
    return {"refused": False, "ok": False}


def check_prefix(a):
    return _expect_refusal(a, {"enable_prefix_caching": True}, "prefix caching")


def check_chunked(a):
    return _expect_refusal(a, {"enable_chunked_prefill": True, "max_num_batched_tokens": 512},
                           "chunked prefill")


def check_spec(a):
    return _expect_refusal(a, {"speculative_config": {"method": "ngram", "num_speculative_tokens": 3,
                                                      "prompt_lookup_max": 4}},
                           "speculative decoding")


def _batchmix_arm(a, arm):
    """One arm of the batchmix check, in its own process (an engine per process is the
    supported pattern; see check_restart for the same-process case)."""
    from vllm import SamplingParams
    tok_n = [8, 40, 300, 900, 2000, 60, 1500, 20]
    gens = [16, 64, 24, 100, 32, 200, 48, 12]
    B = _plugin() if arm == "sealkv" else None
    llm = _llm(arm == "sealkv", 3072, 8, a.model, a.revision)
    tk = llm.get_tokenizer()
    prompts = []
    for i, n in enumerate(tok_n):
        base = f"Request {i}: " + LONG * (n // len(tk.encode(LONG)) + 1)
        prompts.append(tk.decode(tk.encode(base)[:n]))
    o = llm.generate(prompts, sampling_params=[SamplingParams(temperature=0.0, max_tokens=m,
                                                              ignore_eos=True) for m in gens],
                     use_tqdm=False)
    res = {"tokens": [list(x.outputs[0].token_ids) for x in o],
           "prompt_tok": [len(x.prompt_token_ids) for x in o]}
    if B is not None:
        pool = next(iter(B._POOL.values()))
        res["slots"] = {"live": len(pool.key2slot), "freed": pool.n_freed,
                        "reclaimed": pool.n_reclaimed}
    print(f"[batchmix/{arm}] prompts {res['prompt_tok']} gen {[len(t) for t in res['tokens']]}", flush=True)
    return {**res, "ok": True}      # main() writes it to <out>.batchmix_<arm>.json


def check_batchmix(a):
    """Mixed lengths and lifetimes through one engine with CUDA graphs, then the same
    prompts through stock bf16: greedy token ids must agree."""
    for arm in ("sealkv", "bf16"):
        cmd = [sys.executable, __file__, "--gpu-id", str(a.gpu_id), "--model", a.model,
              "--check", f"batchmix_{arm}", "--out", a.out]
        if a.revision:
            cmd += ["--revision", a.revision]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout[-2000:])
        if r.returncode != 0:
            return {"ok": False, "arm": arm, "stderr": r.stderr[-2000:]}
    A = json.load(open(f"{a.out}.batchmix_sealkv.json"))
    Bf = json.load(open(f"{a.out}.batchmix_bf16.json"))
    ident = sum(1 for x, y in zip(A["tokens"], Bf["tokens"]) if x == y)
    frac = []
    for x, y in zip(A["tokens"], Bf["tokens"]):
        m = min(len(x), len(y))
        frac.append(sum(1 for i in range(m) if x[i] == y[i]) / max(m, 1))
    print(f"[batchmix] identical token streams vs bf16: {ident}/{len(A['tokens'])}; "
          f"agreement {[round(f, 3) for f in frac]}; slots {A.get('slots')}", flush=True)
    return {"identical": ident, "n": len(A["tokens"]), "agreement": frac,
            "slots": A.get("slots"), "ok": ident == len(A["tokens"])}


def _cfgpin_arm(a):
    """One process of check_cfgpin_repro. The caller sets SEALKV_CFG in this process's
    environment, so the live autotune does not run. Builds one engine and generates the fixed
    PROMPTS, greedy."""
    _plugin()      # registers the CUSTOM attention backend; LLM(attention_backend="CUSTOM")
                   # fails without it.
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=24)
    llm = _llm(True, 1024, 4, a.model, a.revision, gpu_memory_utilization=0.45)
    o = llm.generate(PROMPTS, sampling_params=sp, use_tqdm=False)
    return {"tokens": [list(x.outputs[0].token_ids) for x in o], "ok": True}


def check_cfgpin_repro(a):
    """Reproducibility of SEALKV_CFG, as a regression test. Two INDEPENDENT processes (not two
    engines in one process; that case is check_restart), each with SEALKV_CFG pinned to the same
    kernel config, must produce bitwise-identical greedy output on the same prompts. Pinning
    bypasses the live GPU-timing autotune (`_tune_kernel`), the one part of engine construction
    that is not reproducible across processes or under shared-GPU load. Every candidate config is
    numerically correct but they are not bitwise identical to each other, so an unpinned run can
    only be reproduced by pinning the config it chose. The env dict is built only for the two
    subprocesses, so the ambient SEALKV_CFG is not changed."""
    env = dict(os.environ, SEALKV_CFG="32,2,12")
    outs = []
    for run in range(2):
        out_run = f"{a.out}_cfgpinrun{run}"
        cmd = [sys.executable, __file__, "--gpu-id", str(a.gpu_id), "--model", a.model,
              "--check", "cfgpin_arm", "--out", out_run]
        if a.revision:
            cmd += ["--revision", a.revision]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            return {"ok": False, "run": run, "stderr": r.stderr[-2000:], "stdout": r.stdout[-2000:]}
        outs.append(json.load(open(f"{out_run}.cfgpin_arm.json")))
    same = outs[0]["tokens"] == outs[1]["tokens"]
    print(f"[cfgpin_repro] two independent processes pinned to SEALKV_CFG=32,2,12: "
          f"{'identical' if same else 'DIFFERENT'} tokens", flush=True)
    return {"ok": same, "identical": same}


CHECKS = {"restart": check_restart, "prefix": check_prefix, "chunked": check_chunked,
          "spec": check_spec,
          "batchmix": check_batchmix,
          "batchmix_sealkv": lambda a: _batchmix_arm(a, "sealkv"),
          "batchmix_bf16": lambda a: _batchmix_arm(a, "bf16"),
          "cfgpin_repro": check_cfgpin_repro, "cfgpin_arm": _cfgpin_arm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--check", required=True, choices=list(CHECKS) + ["all"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.check == "all":
        res = {}
        for name in ("restart", "prefix", "chunked", "spec", "batchmix", "cfgpin_repro"):
            # one subprocess each (cfgpin_repro launches two more)
            cmd = [sys.executable, __file__, "--gpu-id", str(a.gpu_id), "--model", a.model,
                  "--check", name, "--out", a.out]
            if a.revision:
                cmd += ["--revision", a.revision]
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(r.stdout[-4000:])
            f = f"{a.out}.{name}.json"
            res[name] = json.load(open(f)) if os.path.exists(f) else {"ok": False, "rc": r.returncode,
                                                                      "stderr": r.stderr[-2000:]}
            res[name]["rc"] = r.returncode
            print(f"[release-live] {name}: rc={r.returncode} ok={res[name].get('ok')}", flush=True)
        json.dump(res, open(f"{a.out}.all.json", "w"), indent=1)
        bad = [k for k, v in res.items() if not v.get("ok")]
        print(f"[release-live] {'PASS' if not bad else 'FAIL: ' + ','.join(bad)}", flush=True)
        sys.exit(0 if not bad else 1)
    _env(a.gpu_id)
    out = CHECKS[a.check](a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(f"{a.out}.{a.check}.json", "w"))
    sys.exit(0 if out.get("ok") else 1)


if __name__ == "__main__":
    main()
