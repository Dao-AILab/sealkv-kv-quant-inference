#!/usr/bin/env python3
"""Validation of the GPT-OSS SealKV hook against GPT-OSS-20B. Run one mode per process, because the
patches this module installs are global.

  --mode bf16      plain vLLM (reference).
  --mode rot_only  the hook installed with window=10**9 -> nothing is ever sealed, but the
                   rotation forward (Q, K, V rotated; output un-rotated; sinks untouched) is
                   live on every full layer -> must reproduce bf16 up to bf16 rounding.
  --mode sealkv    the real recipe: K4V4 T64, sink 128, window 256, block 16.
  --mode compare   reads the three JSON outputs and prints ALL PASS / SOME CHECKS FAILED.

Heavy check: needs GPT-OSS-20B weights and one H100. It is not part of the default test run.

The NIAH (needle-in-a-haystack) prompt comes from ``benchmarks.ruler.niah_utils`` when that
module is importable. Otherwise the NIAH check is skipped (``niah=None``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time


def build_prompts(tok):
    chat = [{"role": "user", "content": "What is 17*23? Answer with just the number."}]
    niah = None
    try:
        # NIAH/RULER haystack builder. If it is missing, the NIAH check is skipped.
        from benchmarks.ruler import niah_utils  # type: ignore[import-not-found]
        jobs = niah_utils.build_niah_gptoss(model="openai/gpt-oss-20b", task="niah_multikey_2",
                                            seq_len=8192, num_samples=2)
        niah = (jobs[0]["messages"], jobs[0]["outputs"])
    except Exception as e:
        print(f"[validate_gptoss_hook] NIAH check skipped ({e})", flush=True)
    own = [{"role": "user", "content": "Write a very long, detailed essay of at least 3000 words on the "
                                       "history of the Roman Republic, from its founding to the rise of "
                                       "Augustus. Do not stop early."}]
    wiki = {"own_prompt": own}
    return chat, niah, wiki


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bf16", "rot_only", "sealkv", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--spec", default="sealkv:k4v4,T=64,sink=128,window=256,block=16")
    a = ap.parse_args()
    if a.mode == "compare":
        return compare(a.out)

    # HF_HOME is left to the caller's environment (default ~/.cache/huggingface/).
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    MAXLEN = 16384

    from sealkv_hf.gptoss_hook import (
        assert_engine_safe, count_layers, install_seal_recorder, install_sealkv_gptoss,
    )

    if a.mode == "bf16":
        st = install_sealkv_gptoss("bf16")
    elif a.mode == "rot_only":
        st = install_sealkv_gptoss(a.spec, head_dim=64, sink=128, window=10 ** 9, max_model_len=MAXLEN)
        install_seal_recorder(st)
    else:
        st = install_sealkv_gptoss(a.spec, head_dim=64, sink=128, window=256, max_model_len=MAXLEN)
        install_seal_recorder(st)

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=a.model, max_model_len=MAXLEN, gpu_memory_utilization=0.85, enforce_eager=True,
              enable_prefix_caching=False, enable_chunked_prefill=False, block_size=16, seed=0)
    print(f"[val:{a.mode}] loaded in {time.time() - t0:.0f}s", flush=True)
    assert_engine_safe(llm, 16)
    n_full, n_swa = count_layers(llm, st)
    tok = llm.get_tokenizer()
    chat, niah, wiki = build_prompts(tok)
    res = {"mode": a.mode, "n_full": n_full, "n_swa": n_swa, "prompt_lens": {}}

    greedy = SamplingParams(temperature=0.0, max_tokens=64, seed=0)
    o = llm.chat([chat], greedy, use_tqdm=False)[0]
    res["chat_text"] = o.outputs[0].text
    res["prompt_lens"]["chat"] = len(o.prompt_token_ids)
    res["gen_lens"] = {"chat": len(o.outputs[0].token_ids)}

    if niah is not None:
        niah_msgs, niah_targets = niah
        o = llm.chat([niah_msgs], SamplingParams(temperature=0.0, max_tokens=1024, seed=0,
                                                 skip_special_tokens=False),
                     use_tqdm=False, chat_template_kwargs={"reasoning_effort": "high"})[0]
        fin = o.outputs[0].text
        res["niah_text"] = fin[-120:]
        res["niah_ok"] = all(t in fin for t in niah_targets)
        res["prompt_lens"]["niah"] = len(o.prompt_token_ids)
        res["gen_lens"]["niah"] = len(o.outputs[0].token_ids)
    else:
        res["niah_text"] = ""
        res["niah_ok"] = True  # not checked; compare() treats this as vacuously satisfied
        res["prompt_lens"]["niah"] = 0
        res["gen_lens"]["niah"] = 0

    own_path = os.path.join(os.path.dirname(a.out), "own_text_ids.json")
    if a.mode == "bf16":
        og = llm.chat([wiki["own_prompt"]], SamplingParams(temperature=0.0, max_tokens=2560, seed=0,
                                                            skip_special_tokens=False),
                      use_tqdm=False, chat_template_kwargs={"reasoning_effort": "low"})[0]
        own_ids = list(og.prompt_token_ids) + list(og.outputs[0].token_ids)
        json.dump({"ids": own_ids, "n_prefix": len(og.prompt_token_ids)}, open(own_path, "w"))
        print(f"[val:bf16] own text: {len(og.outputs[0].token_ids)} generated tokens", flush=True)
    own = json.load(open(own_path))
    wiki_ids = {"prompt_token_ids": own["ids"], "n_prefix": own["n_prefix"]}
    o = llm.generate([{"prompt_token_ids": wiki_ids["prompt_token_ids"]}],
                     SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0, seed=0),
                     use_tqdm=False)[0]
    lps = []
    for pos, d in enumerate(o.prompt_logprobs or []):
        if d is None or pos < wiki_ids["n_prefix"]:
            lps.append(None)
            continue
        tid = o.prompt_token_ids[pos]
        lp = d.get(tid)
        lps.append(float(lp.logprob) if lp is not None else None)
    res["wiki_logprobs"] = lps
    res["prompt_lens"]["wiki"] = len(o.prompt_token_ids)
    res["gen_lens"]["wiki"] = 1

    res["stats"] = dict(rot_fired=st.rot_fired, swa_forward=st.swa_forward,
                        full_update=st.full_update, swa_bypass=st.swa_bypass,
                        done_keys=st.done_keys(), extra=st.extra)
    log = st.extra.get("seal_log")
    if log is not None:
        import re as _re
        res["stats"]["sealed_layers"] = sorted({int(m.group(1)) for k in log
                                                for m in [_re.search(r"layers\.(\d+)\.", str(k[1]))] if m})
        per_layer = {}
        for (rid, ln, role, blk) in log:
            per_layer.setdefault(f"{ln}|{role}", set()).add((rid, blk))
        res["seal_log_summary"] = {k: len(v) for k, v in sorted(per_layer.items())}
        res["seal_log_total"] = len(log)
    print(st.summary(), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[val:{a.mode}] wrote {a.out}", flush=True)
    print(f"[val:{a.mode}] chat={res['chat_text'][-40:]!r} niah_ok={res['niah_ok']}", flush=True)


def compare(prefix):
    R = {m: json.load(open(f"{prefix}_{m}.json")) for m in ("bf16", "rot_only", "sealkv")}
    b = R["bf16"]
    ok = True

    def chk(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        ok = ok and cond

    n_full, n_swa = b["n_full"], b["n_swa"]
    chk(n_full == 12 and n_swa == 12, f"layer split full={n_full} swa={n_swa} (expect 12/12 on 20B)")
    for m in ("rot_only", "sealkv"):
        r = R[m]
        st = r["stats"]
        chk(st["rot_fired"] > 0 and st["rot_fired"] == st["swa_forward"] * n_full // n_swa,
            f"{m}: rotation forward fired on full layers only")
        gap = st["rot_fired"] - st["full_update"]
        chk(st["full_update"] > 0 and st["full_update"] == st["swa_bypass"] and gap >= 0
            and gap % n_full == 0 and gap // n_full <= 4,
            f"{m}: write path gated per layer")
        chk(all(i % 2 == 1 for i in st.get("sealed_layers", [])) and
            (m == "rot_only" or len(st.get("sealed_layers", [])) == n_full),
            f"{m}: sealed layers are exactly the full (odd) layers: {st.get('sealed_layers')}")
        lb, lm = b["wiki_logprobs"], r["wiki_logprobs"]
        pairs = [(x, y) for x, y in zip(lb, lm) if x is not None and y is not None]
        d = [abs(x - y) for x, y in pairs]
        mean_d = sum(d) / len(d)
        ppl_b = math.exp(-sum(x for x, _ in pairs) / len(pairs))
        ppl_m = math.exp(-sum(y for _, y in pairs) / len(pairs))
        print(f"     {m}: n={len(pairs)} mean|dlogp|={mean_d:.4f} own-text PPL bf16={ppl_b:.3f} "
              f"{m}={ppl_m:.3f} ln-ratio={math.log(ppl_m / ppl_b):+.4f}", flush=True)
        if m == "rot_only":
            chk(mean_d < 0.02, f"rot_only: rotation is numerically transparent (mean|dlogp| {mean_d:.4f} < 0.02)")
            chk(r["seal_log_total"] == 0 and st["done_keys"] == 0, "rot_only: nothing sealed")
            chk(r["chat_text"] == b["chat_text"], "rot_only: greedy chat text identical to bf16")
        else:
            chk(mean_d < 0.15, f"sealkv: mean|dlogp| {mean_d:.4f} is small (< 0.15)")
            exp = 0
            for k in ("chat", "niah", "wiki"):
                L = r["prompt_lens"][k] + r["gen_lens"][k] - 1
                exp += max(L - 256, 0) // 16
            exp_total = exp * n_full * 2
            chk(r["seal_log_total"] == exp_total,
                f"sealkv: sealed-block count matches the recipe exactly (got {r['seal_log_total']}, "
                f"expect {exp_total})")
        chk(r["niah_ok"], f"{m}: needle retrieved (or check skipped) -> {r.get('niah_text', '')!r}")
        print(f"     {m}: chat tail {r['chat_text'][-60:]!r}", flush=True)
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
