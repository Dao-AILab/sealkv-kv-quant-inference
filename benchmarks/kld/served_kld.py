"""KL divergence of the *served* SealKV path (vLLM 0.16 plugin, fused CUDA kernels) on WikiText-2.

``run_kld.py`` measures KL with the ``sealkv_hf`` quantizer in Hugging Face ``transformers``. This
script measures the same quantity through the served path: the ``sealkv_vllm`` plugin inside vLLM,
with CUDA graphs, the CUDA prefill encoder, decode-time sealing and the fused decode kernels.

Protocol (the same chunks, scored positions and statistics as ``run_kld.py``): WikiText-2-raw test,
non-overlapping 4,096-token chunks (``harness.load_wikitext2_tokens``), positions 2,048-4,094 of each
chunk scored, ``harness.KLDStats`` for every statistic. Each chunk is one vLLM request: its first
2,048 tokens are the prompt (prefill, sealed into the compressed cache), then 2,048 decode steps are
teacher-forced to the chunk's real tokens (``--prompt-len`` changes the split). Forcing is done by a hook on ``compute_logits`` that
records the model's log-probabilities and then masks the logits so greedy sampling emits the real
next token. Decode step ``s`` (``s >= 1``) yields the distribution at position ``2047 + s``, so the
2,047 recorded steps cover exactly positions 2,048-4,094.

Two passes:

* ``--arm bf16 --save-ref DIR``: the same vLLM build without the plugin; saves the reference
  log-probabilities (fp32, one file per batch of chunks).
* ``--arm k4v4|k4v2|k2v2 --ref DIR``: the plugin at that width; compares against the saved
  reference. ``--arm bf16 --ref DIR`` is the noise floor (BF16 against itself).

The engine runs in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) so the hook sees the model. All
chunks of a batch prefill in one step (``max_num_batched_tokens`` covers them), so every later step
has exactly one logits row per chunk, in request order; the hook checks this.

Example::

    python benchmarks/kld/served_kld.py --arm bf16 --save-ref outputs/served_kld/ref --out outputs/served_kld
    python benchmarks/kld/served_kld.py --arm k4v4 --ref outputs/served_kld/ref --out outputs/served_kld
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

N_CTX = 4096           # chunk length in tokens
FIRST = 2048           # first scored position in each chunk


class _Hook:
    """State shared with the patched ``compute_logits``."""
    armed = False
    n = 0
    step = 0
    targets = None      # (n, GEN) int64 on GPU: the token each step must emit
    rec = None          # (n, N_SCORED, V) fp32 on GPU: recorded log-probs
    rec_start = 1       # first step whose logits belong to a scored position
    calls_bad = 0


def _install_hook():
    import torch
    from vllm.model_executor.models import qwen3

    orig = qwen3.Qwen3ForCausalLM.compute_logits

    def compute_logits(self, hidden_states):
        logits = orig(self, hidden_states)
        H = _Hook
        if not H.armed or logits is None:
            return logits
        if logits.shape[0] != H.n:
            H.calls_bad += 1
            raise RuntimeError(f"served_kld: expected {H.n} logits rows at step {H.step}, got {logits.shape[0]}")
        s = H.step
        if s >= H.rec_start:
            H.rec[:, s - H.rec_start] = torch.log_softmax(logits.float(), dim=-1)
        tgt = H.targets[:, s]
        logits.fill_(float("-inf"))
        logits.scatter_(1, tgt.unsqueeze(1), 0.0)
        H.step = s + 1
        return logits

    qwen3.Qwen3ForCausalLM.compute_logits = compute_logits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=["bf16", "k4v4", "k4v2", "k2v2"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--wikitext", default=os.path.expanduser("~/.cache/sealkv/data/wikitext2/wiki.test.raw"))
    ap.add_argument("--n-chunks", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8, help="chunks per engine call (default 8)")
    ap.add_argument("--save-ref", default=None, metavar="DIR", help="bf16 only: write reference log-probs here")
    ap.add_argument("--ref", default=None, metavar="DIR", help="compare against reference log-probs in DIR")
    ap.add_argument("--prompt-len", type=int, default=128,
                    help="tokens of each chunk prefilled as the prompt; the rest is teacher-forced decode. "
                         "128 (default) prefills only the BF16 sink, so the whole context passes through the "
                         "compressed cache as in run_kld.py")
    ap.add_argument("--enforce-eager", action="store_true", help="Measure the eager serving path")
    ap.add_argument("--gpu-util", type=float, default=0.45)
    ap.add_argument("--out", default="outputs/served_kld")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.save_ref and a.arm != "bf16":
        ap.error("--save-ref needs --arm bf16")
    if not a.save_ref and not a.ref:
        ap.error("give --save-ref (bf16 reference pass) or --ref (comparison pass)")

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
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
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from benchmarks.kld import harness as H
    from benchmarks.qwen3_tasks.workers._engine import resolve_revision

    _install_hook()
    rev = resolve_revision(a.model, a.revision)
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    chunks = H.load_wikitext2_tokens(tok, a.wikitext, H.N_CTX, a.n_chunks)
    PROMPT = a.prompt_len
    GEN = N_CTX - PROMPT
    assert 1 <= PROMPT <= FIRST and all(c.numel() == N_CTX for c in chunks)
    # decode step s yields the distribution at position PROMPT - 1 + s; score positions FIRST .. N_CTX - 2
    rec_start = FIRST - PROMPT + 1
    n_scored = N_CTX - 1 - FIRST

    n = a.batch
    mml = N_CTX + 64
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=mml, max_num_seqs=n,
              gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=max(n * PROMPT, mml) + 64,
              enforce_eager=a.enforce_eager)
    if not a.enforce_eager:
        kw["compilation_config"] = {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                    "cudagraph_capture_sizes": sorted({1, 2, 4, n})}
    if rev:
        kw.update(revision=rev, tokenizer_revision=rev)
    if plugin:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=n * math.ceil(mml / 16) + 256)
    llm = LLM(**kw)
    V = None
    stats = H.KLDStats()
    per_chunk = []
    sp = SamplingParams(max_tokens=GEN, temperature=0.0, ignore_eos=True)
    t_all = time.time()
    if a.save_ref:
        os.makedirs(a.save_ref, exist_ok=True)
    for b0 in range(0, len(chunks), n):
        batch = chunks[b0:b0 + n]
        if len(batch) < n:
            break
        dev = torch.device("cuda")
        tgt = torch.stack([c[PROMPT:] for c in batch]).to(dev)                 # (n, GEN)
        if V is None:
            V = llm.llm_engine.model_config.get_vocab_size()
        _Hook.n, _Hook.step, _Hook.targets, _Hook.rec_start = n, 0, tgt, rec_start
        _Hook.rec = torch.empty((n, n_scored, V), dtype=torch.float32, device=dev)
        _Hook.armed = True
        t0 = time.time()
        outs = llm.generate([{"prompt_token_ids": c[:PROMPT].tolist()} for c in batch], sp, use_tqdm=False)
        _Hook.armed = False
        dt = time.time() - t0
        assert _Hook.step == GEN, f"hook saw {_Hook.step} steps, expected {GEN}"
        for i, o in enumerate(outs):
            got = list(o.outputs[0].token_ids)
            want = batch[i][PROMPT:].tolist()
            assert got == want, f"chunk {b0 + i}: forced tokens not emitted (first diff at {next(j for j in range(GEN) if got[j] != want[j])})"
        rec = _Hook.rec
        if a.save_ref:
            torch.save(rec.cpu(), os.path.join(a.save_ref, f"ref_b{b0:03d}.pt"))
        if a.ref:
            ref = torch.load(os.path.join(a.ref, f"ref_b{b0:03d}.pt"), map_location=dev)
            for i in range(n):
                before = len(stats.kld)
                stats.update(ref[i], rec[i], torch.stack([c for c in batch])[i, FIRST + 1:].to(dev))
                per_chunk.append(float(sum(stats.kld[before:]) / (len(stats.kld) - before)))
            del ref
        print(f"[served_kld] arm={a.arm} chunks {b0}-{b0 + n - 1} generate {dt:.1f}s"
              + (f" mean KL so far {sum(stats.kld) / len(stats.kld):.4e}" if a.ref else ""), flush=True)
        _Hook.rec = None
        del rec
        torch.cuda.empty_cache()

    os.makedirs(a.out, exist_ok=True)
    res = dict(arm=a.arm, model=a.model, revision=rev, n_chunks=len(per_chunk) if a.ref else a.n_chunks,
               batch=n, prompt=PROMPT, scored_positions=f"{FIRST}-{N_CTX - 2}", engine="vllm-0.16 in-process, " + ("eager" if a.enforce_eager else "graphs"),
               plugin=int(plugin), gpu=torch.cuda.get_device_name(0), wall_s=time.time() - t_all,
               env={k: v for k, v in os.environ.items() if k.startswith("SEALKV_")})
    if a.ref:
        res.update(stats.report())
        res["per_chunk_mean_kld"] = per_chunk
    name = f"served_kld_{a.arm}{('_' + a.tag) if a.tag else ''}{'_ref' if a.save_ref else ''}.json"
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(res, f, indent=1)
    print("SERVED_KLD " + json.dumps({k: v for k, v in res.items() if k != "per_chunk_mean_kld"}), flush=True)


if __name__ == "__main__":
    main()
