"""Prefill time and end-to-end throughput, with prefill included.

The engine is built exactly as ``sweep_512.py`` builds it (same plugin install, CUDA graphs, chunked prefill
and prefix caching off, a whole-prompt token budget); only the timing differs.

* ``--mode prefill``: B identical prompts, one generated token each. The wall time of that ``generate`` call is
  the prefill time of the B prompts (chunked prefill is off, so vLLM prefills one prompt per step); at B = 1 it
  is the time to first token. Median over ``--reps`` after a warm-up call.
* ``--mode e2e``: B identical prompts, exactly ``--gen`` tokens each (ignore_eos, counts asserted). End-to-end
  throughput = B x gen / wall time from submission until every request has finished, prefill included.

For ``e2e`` the batch is the largest one whose memory fits ``--cap-gib`` (default 0.95 x device memory):
BF16 takes it from vLLM's KV block count, SealKV from the plugin's per-slot store size
(36 layers x 8 KV heads x (384 BF16 tokens x 512 B + the sealed rest x 141 / 109 / 77 B)). A SealKV point that
fails to build is retried at 90% of the batch.

Example::

    python efficiency/serving/e2e_prefill.py --arm k4v4 --mode prefill --prompt-tokens 64920 --yarn-factor 4 --n 8
    python efficiency/serving/e2e_prefill.py --arm bf16 --mode e2e --prompt-tokens 15768 --gen 16384 --yarn-factor 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from efficiency.serving import sweep_512 as S  # noqa: E402

SLOT_B = {"k4v4": 141, "k4v2": 109, "k2v2": 77}
BF16_TOK = S.LAYERS * S.HKV * S.D * 2 * 2          # bytes per token, all layers, K and V


def sealkv_seq_gib(arm: str, ctx: int) -> float:
    return S.LAYERS * S.HKV * (384 * 512 + max(ctx - 384, 0) * SLOT_B[arm]) / 2 ** 30


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=["bf16", "k4v4", "k4v2", "k2v2"])
    ap.add_argument("--mode", required=True, choices=["prefill", "e2e"])
    ap.add_argument("--prompt-tokens", type=int, required=True, help="tiling target, as in run_point.sh")
    ap.add_argument("--gen", type=int, default=1, help="e2e: generated tokens per request")
    ap.add_argument("--n", type=int, default=None, help="batch; e2e default: the largest that fits --cap-gib")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="prefill: concurrent slots (default min(n, 8))")
    ap.add_argument("--yarn-factor", type=float, default=None)
    ap.add_argument("--gpu-util", type=float, default=0.93)
    ap.add_argument("--cap-gib", type=float, default=None, help="memory cap (default 0.95 x device)")
    ap.add_argument("--act-gib", type=float, default=None,
                    help="memory outside weights and KV for the SealKV batch estimate (default 4 at <=32K, 8 above)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    a = ap.parse_args()

    plugin = a.arm != "bf16"
    if plugin:
        kb, vb = int(a.arm[1]), int(a.arm[3])
        os.environ["SEALKV_KBITS"], os.environ["SEALKV_VBITS"] = str(kb), str(vb)
        os.environ["SEALKV_POOL_BYTES_PER_TOK"] = "1"
        import sealkv_vllm.patch as _P
        _P.apply_sealkv_patches()
        import sealkv_vllm.backend as _B
        _B.register()
    import torch
    from vllm import LLM, SamplingParams

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    # Read the device size with nvidia-smi: touching CUDA here, before the engine exists, would make vLLM
    # start its engine process with spawn instead of fork, and the spawned process lacks the plugin's patches.
    import subprocess
    q = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    if gpu:
        q[1:1] = ["-i", gpu]
    dev_gib = int(subprocess.run(q, capture_output=True, text=True).stdout.split()[0]) / 1024
    cap = a.cap_gib or 0.95 * dev_gib
    G = a.gen
    mml = a.prompt_tokens + G + 64
    ctx_tokens = a.prompt_tokens + G
    if a.mode == "e2e":
        if a.n:
            n = a.n
        elif plugin:
            act = a.act_gib if a.act_gib is not None else (4.0 if a.prompt_tokens <= 32768 else 8.0)
            n = max(1, int((cap - 16.4 - act) / sealkv_seq_gib(a.arm, ctx_tokens)))
        else:
            n = 128                      # capped below from vLLM's block count
        mns = n
    else:
        n = a.n or 1
        mns = a.max_num_seqs or min(n, 8)

    def build(n_slots):
        kw = dict(model=a.model, enforce_eager=False, gpu_memory_utilization=a.gpu_util, max_model_len=mml,
                  dtype="bfloat16", max_num_seqs=n_slots, enable_prefix_caching=False, enable_chunked_prefill=False,
                  max_num_batched_tokens=mml + 64,
                  compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE",
                                      "cudagraph_capture_sizes": sorted({1, 2, 4, 8, 16, min(n_slots, 512)})})
        if a.yarn_factor:
            kw["hf_overrides"] = {"rope_parameters": {"rope_type": "yarn", "factor": a.yarn_factor, "rope_theta": 1000000.0,
                                                      "original_max_position_embeddings": 32768}}
        rev = S.pinned_revision(a.model, None)
        if rev:
            kw.update(revision=rev, tokenizer_revision=rev)
        if plugin:
            kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                      num_gpu_blocks_override=n_slots * math.ceil(mml / 16) + 256)
        return LLM(**kw)

    t_init = time.time()
    try:
        llm = build(mns)
    except Exception as e:  # noqa: BLE001 -- an OOM at init: retry once at 90% for SealKV e2e
        if not (plugin and a.mode == "e2e"):
            raise
        print(f"e2e_prefill: build at n={n} failed ({type(e).__name__}); retrying at {int(n * 0.9)}", flush=True)
        n = mns = int(n * 0.9)
        llm = build(mns)
    init_s = time.time() - t_init
    nb = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
    if a.mode == "e2e" and not plugin and not a.n:
        n = max(1, nb // math.ceil(mml / 16))
    tok = llm.get_tokenizer()
    prompt = (S.SENT * max(1, a.prompt_tokens // len(tok.encode(S.SENT)))).strip()
    nt = len(tok.encode(prompt))

    warm = SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True)
    llm.generate([" ".join(prompt.split()[:600])], warm, use_tqdm=False)
    mem_after_init = S.smi_mem(gpu)
    walls = []
    with S.ClockSampler(gpu) as clk:
        for _ in range(a.reps if a.mode == "prefill" else 1):
            sp = SamplingParams(max_tokens=(1 if a.mode == "prefill" else G), temperature=0.0, ignore_eos=True)
            torch.cuda.synchronize()
            t0 = time.time()
            outs = llm.generate([prompt] * n, sp, use_tqdm=False)
            walls.append(time.time() - t0)
            want = 1 if a.mode == "prefill" else G
            bad = [len(o.outputs[0].token_ids) for o in outs if len(o.outputs[0].token_ids) != want]
            assert not bad, f"token-count mismatch: wanted {want}, got {bad[:4]}"
    clk_min, clk_med = clk.stats()
    peak = S.smi_mem(gpu)
    wall = statistics.median(walls)
    rec = dict(arm=a.arm, mode=a.mode, n=n, max_num_seqs=mns, prompt=nt, gen=G, yarn=a.yarn_factor or 1.0,
               gpu=torch.cuda.get_device_name(0), wall_s=wall, walls_s=walls, init_s=init_s,
               per_prompt_s=wall / n if a.mode == "prefill" else None,
               e2e_tokps=(n * G / wall) if a.mode == "e2e" else None,
               num_gpu_blocks=nb, need_blocks=n * math.ceil(mml / 16),
               mem_after_init_MiB=mem_after_init, mem_peak_MiB=peak, cap_gib=cap,
               over_cap=bool(peak / 1024 > cap + 0.5), clk_min=clk_min, clk_med=clk_med,
               env={k: v for k, v in os.environ.items() if k.startswith("SEALKV_")})
    print("E2EPREFILL " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
