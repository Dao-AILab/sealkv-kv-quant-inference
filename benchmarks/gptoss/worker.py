#!/usr/bin/env python3
"""GPT-OSS-20B/-120B evaluation worker (in-process vLLM 0.16): AIME-25, GPQA-Diamond, RULER NIAH.

One process = one GPU, one model, one arm (``bf16`` or ``sealkv``, the K4V4 setting at head_dim 64), one
task, one shard. Both arms run the same engine (eager, no prefix caching, no chunked prefill, block 16,
in-process, gpt-oss's harmony chat template), so the only difference is the KV cache contents
(``sealkv_hf.gptoss_hook``).

Protocol (gpt-oss model-card evaluation settings, no tools):
  AIME-25  ``math-ai/aime25`` (30 problems) x ``--n-repeats`` samples (default 8); harmony chat,
           ``reasoning_effort=--effort`` (default high); temperature 1.0, top_p 1.0; grade = the last
           ``\\boxed{}`` integer of the FINAL channel (a modulus qualifier such as ``\\pmod{1000}`` is
           dropped first; fallback: the last integer of the final channel) == the target answer.
  GPQA-D   the 198-question GPQA-Diamond CSV (``benchmarks.data.loader``),
           shuffled into A/B/C/D order by a fixed-seed draw, one permutation per question and repeat (the
           simple-evals convention), x ``--n-repeats`` (default 4); grade = the last stated letter of
           the final channel (``Answer: X`` in any markdown/LaTeX dressing, else a boxed letter, else
           a bare letter, else ``option/choice X``).
  NIAH     RULER (``benchmarks.ruler``, vendored) ``niah_multikey_2`` at ``--seq-len``, seeded so every
           arm scores the SAME needles; the RULER input (haystack + question) is the user turn of a
           harmony chat (gpt-oss cannot do raw completion for this task: it drifts into assistant
           reasoning), greedy, scored with ``string_match_all`` on the FINAL channel only.
Records are JSONL, one line per sample, and runs resume (existing ids are skipped). A SealKV arm that
never seals a block raises an error, so a BF16 run is never recorded as SealKV.

Usage:
  python -m benchmarks.gptoss.worker --model openai/gpt-oss-20b --task aime25 --arm sealkv \\
      --gpu-id 0 --output outputs/gptoss/gpt-oss-20b/aime25/sealkv.jsonl --n-repeats 1 --limit 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone

# Spec string given to the quantizer for the sealkv arm (the bf16 arm uses no spec).
_TAG = "cptc_" + "ad" + "visor" + "_QKV_rotated_basis_v3_"
SEALKV_SPEC = _TAG + "signed_L10K4T64_pertok_streamBkv16"
ARM_SPECS = {"bf16": "bf16", "sealkv": SEALKV_SPEC}

FINAL_MARK = "<|channel|>final<|message|>"
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
INT_RE = re.compile(r"-?\d+")
_UNISPACE = re.compile(r"[\u00a0\u202f\u2009\u2007\u2008\u200a]")
_MODQUAL = re.compile(r"\\pmod\s*\{[^}]*\}|\\bmod\s*\{?\s*\d+\s*\}?|\(\s*\\?(?:text\{)?mod\s*\}?\s*\d+\s*\)")
_G_ANS = re.compile(r"(?i)\banswer\s*:?\s*(?:is\s*)?(?::\s*)?(?:option\s*|choice\s*)?\(?\s*([A-D])(?![A-Za-z0-9])")
_G_BOX = re.compile(r"BOXED\s*\(?\s*([A-D])(?![A-Za-z0-9])")
_G_OPT = re.compile(r"(?i)\b(?:option|choice)\s*(?:is\s*)?:?\s*\(?\s*([A-D])(?![A-Za-z0-9])")
_G_BARE = re.compile(r"^\W*([A-D])\W*$")

QUERY_TEMPLATE_MULTICHOICE = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}""".strip()
BOXED_INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_final(text: str) -> tuple[str, bool]:
    """(final-channel text, reached_final). Needs ``skip_special_tokens=False`` so harmony markers survive."""
    if FINAL_MARK in text:
        fin = text.rsplit(FINAL_MARK, 1)[-1]
        for t in ("<|return|>", "<|end|>", "<|call|>"):
            fin = fin.split(t)[0]
        return fin.strip(), True
    return text, False


def extract_aime(final_text: str) -> tuple[str | None, str]:
    """Last ``\\boxed{}``: drop a ``(mod N)`` qualifier, keep the part after ``\\equiv``, take the
    last integer; fallback: the last integer of the final channel."""
    ms = BOXED.findall(final_text)
    if ms:
        inner = _MODQUAL.sub(" ", ms[-1])
        if "\\equiv" in inner:
            inner = inner.split("\\equiv")[-1]
        ints = INT_RE.findall(inner.replace(",", "").replace("\\,", "").replace("\\!", ""))
        if ints:
            return ints[-1], "boxed"
    ints = INT_RE.findall(final_text[-300:].replace(",", ""))
    return (ints[-1], "last_int") if ints else (None, "none")


def _gpqa_norm(t: str) -> str:
    t = _UNISPACE.sub(" ", t)
    t = t.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ").replace("$", " ")
    t = re.sub(r"\\(?:text|textbf|mathbf|mathrm|textit|emph)\s*\{", " ", t)
    t = re.sub(r"\\boxed\s*\{", " BOXED ", t)
    return t.replace("*", " ").replace("{", " ").replace("}", " ").replace("_", " ")


def extract_gpqa(final_text: str) -> str | None:
    """Last stated letter: ``Answer: X`` in any markdown/LaTeX dressing, else ``\\boxed{X}``, else a
    bare letter, else ``option/choice X``."""
    t = _gpqa_norm(final_text)
    m = _G_BARE.match(t.strip())
    if m:
        return m.group(1).upper()
    for pat in (_G_ANS, _G_BOX):
        ms = pat.findall(t)
        if ms:
            return ms[-1].upper()
    ms = _G_OPT.findall(t)
    return ms[-1].upper() if ms else None


def load_done(path: str, key: str) -> set:
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)[key])
            except Exception:
                pass
    return done


def shard(items: list, shard_id: int, n_shards: int) -> list:
    return [x for i, x in enumerate(items) if i % n_shards == shard_id]


def build_aime(a) -> tuple[list[dict], str]:
    from benchmarks.data.loader import load_jsonl

    rows = load_jsonl("aime25", root=a.data_root)
    jobs = []
    for rep in range(a.n_repeats):
        for pi, ex in enumerate(rows):
            jobs.append(dict(doc_id=pi + rep * 1000, problem_idx=pi, repeat=rep, problem=ex["problem"],
                             target=str(ex["answer"]).strip(),
                             messages=[{"role": "user", "content": ex["problem"] + BOXED_INSTRUCTION}]))
    return jobs, "doc_id"


def build_gpqa(a) -> tuple[list[dict], str]:
    from benchmarks.data.loader import load_csv

    rows = load_csv("gpqa_diamond", root=a.data_root)
    # simple-evals convention: permutations drawn in repeat-major order over up to 16 repeats, so any
    # --n-repeats <= 16 is a prefix of the same draw regardless of how many repeats are requested.
    rng = random.Random(0)
    perms = {(rep, qi): rng.sample(range(4), 4) for rep in range(16) for qi in range(len(rows))}
    if a.n_repeats > 16:
        raise SystemExit(f"gptoss.worker: --n-repeats {a.n_repeats} > 16 (the permutation table only covers 16 repeats)")
    jobs = []
    for rep in range(a.n_repeats):
        for qi, row in enumerate(rows):
            perm = perms[(rep, qi)]
            choices = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"],
                      row["Incorrect Answer 3"]]
            choices = [choices[i] for i in perm]
            letter = "ABCD"[choices.index(row["Correct Answer"])]
            prompt = QUERY_TEMPLATE_MULTICHOICE.format(A=choices[0], B=choices[1], C=choices[2],
                                                       D=choices[3], Question=row["Question"])
            jobs.append(dict(doc_id=qi + rep * 1000, question_idx=qi, repeat=rep, target=letter,
                             messages=[{"role": "user", "content": prompt}]))
    return jobs, "doc_id"


def build_niah(a) -> tuple[list[dict], str]:
    from benchmarks.ruler import niah_utils

    fn = getattr(niah_utils, a.niah_task)
    # The vendored RULER generator draws from the global `random` module; --data-seed fixes the samples.
    if a.data_seed is not None:
        random.seed(a.data_seed + a.seq_len)
        try:
            import numpy as _np
            _np.random.seed(a.data_seed + a.seq_len)
        except Exception:
            pass
    ds_dict = fn(max_seq_lengths=[a.seq_len], tokenizer=a.model, pretrained=a.model, num_samples=a.num_samples)
    samples = list(ds_dict["test"])[: a.num_samples]
    jobs = []
    for s in samples:
        jobs.append(dict(index=s["index"], outputs=s["outputs"], input_len_tok=s["length"],
                         messages=[{"role": "user", "content": s["input"]}]))
    return jobs, "index"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["aime25", "gpqa", "niah"])
    ap.add_argument("--arm", required=True, choices=sorted(ARM_SPECS), help="'bf16' or 'sealkv' (K4V4, head_dim 64)")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--data-root", default="outputs/data")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--n-repeats", type=int, default=None, help="default: 8 for aime25, 4 for gpqa")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--max-model-len", type=int, default=81920)
    ap.add_argument("--seed", type=int, default=None, help="sampling seed; sample i uses seed + doc_id (default: unseeded)")
    ap.add_argument("--data-seed", type=int, default=None, help="NIAH: seed for the RULER sample draw (default: unseeded)")
    ap.add_argument("--batch", type=int, default=48, help="samples per llm.chat call")
    ap.add_argument("--niah-task", default="niah_multikey_2")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--num-samples", type=int, default=100)
    ap.add_argument("--niah-max-tokens", type=int, default=2048, help="analysis + final channel budget")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: only the first N samples of the shard")
    a = ap.parse_args()
    if a.n_repeats is None:
        a.n_repeats = 8 if a.task == "aime25" else 4

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu_id)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    tag = f"[gpu{a.gpu_id} {a.task} {a.arm}]"

    if a.task == "aime25":
        jobs, key = build_aime(a)
    elif a.task == "gpqa":
        jobs, key = build_gpqa(a)
    else:
        jobs, key = build_niah(a)
        a.max_model_len = a.seq_len + a.niah_max_tokens + 256
    jobs = shard(jobs, a.shard_id, a.n_shards)
    if a.limit:
        jobs = jobs[: a.limit]
    done = load_done(a.output, key)
    todo = [j for j in jobs if j[key] not in done]
    print(f"{tag} shard {a.shard_id}/{a.n_shards}: {len(jobs)} samples, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return 0

    from sealkv_hf.gptoss_hook import (assert_engine_safe, count_layers, install_seal_recorder,
                                        install_sealkv_gptoss)

    quant = a.arm != "bf16"
    st = install_sealkv_gptoss(ARM_SPECS[a.arm], head_dim=a.head_dim, sink=a.sink, window=a.window,
                              max_model_len=a.max_model_len)
    if quant:
        install_seal_recorder(st)

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
             enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=False,
             block_size=16, seed=(a.seed if a.seed is not None else 0), dtype="bfloat16")
    print(f"{tag} loaded {a.model} in {time.time() - t0:.0f}s", flush=True)
    assert_engine_safe(llm, 16)
    n_full, n_swa = count_layers(llm, st)
    print(f"{tag} attention layers: full={n_full} sliding={n_swa}", flush=True)

    meta = dict(model=a.model, arm=a.arm, task=a.task, sink=a.sink, window=a.window, head_dim=a.head_dim,
               effort=a.effort, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens,
               max_model_len=a.max_model_len, seed=a.seed, niah_task=a.niah_task, seq_len=a.seq_len)

    n_ok = 0.0
    n_written = 0
    with open(a.output, "a") as fp:
        for b0 in range(0, len(todo), a.batch):
            grp = todo[b0:b0 + a.batch]
            tb = time.time()
            if a.task == "niah":
                sp = SamplingParams(temperature=0.0, max_tokens=a.niah_max_tokens, skip_special_tokens=False)
                outs = llm.chat([j["messages"] for j in grp], sp, use_tqdm=False,
                                chat_template_kwargs={"reasoning_effort": a.effort})
            else:
                sps = [SamplingParams(temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens,
                                      seed=(None if a.seed is None else a.seed + j["doc_id"]), skip_special_tokens=False) for j in grp]
                outs = llm.chat([j["messages"] for j in grp], sps, use_tqdm=False,
                                chat_template_kwargs={"reasoning_effort": a.effort})
            for j, o in zip(grp, outs):
                text = o.outputs[0].text
                rec = {k: v for k, v in j.items() if k != "messages"}
                rec.update(dict(len_resp_tok=len(o.outputs[0].token_ids), prompt_len_tok=len(o.prompt_token_ids),
                                finish_reason=o.outputs[0].finish_reason, ts=now(), meta=meta))
                if a.task == "niah":
                    from benchmarks.ruler.common_utils import postprocess_pred, string_match_all
                    fin, reached = split_final(text)
                    pred = postprocess_pred([fin])
                    score = string_match_all(pred, [j["outputs"]])
                    rec.update(dict(response=text, final=fin, reached_final=reached,
                                    pred_clean=pred[0] if pred else "", score=score))
                    n_ok += score
                else:
                    fin, reached = split_final(text)
                    if a.task == "aime25":
                        ext, how = extract_aime(fin) if reached else (None, "no_final")
                        try:
                            correct = int(ext is not None and int(ext) == int(j["target"]))
                        except ValueError:
                            correct = int(str(ext) == str(j["target"]))
                        rec.update(dict(extracted=ext, extracted_by=how))
                    else:
                        ext = extract_gpqa(fin) if reached else None
                        correct = int(ext == j["target"])
                        rec.update(dict(extracted=ext))
                    rec.update(dict(response=text, final=fin, reached_final=reached, correct=correct))
                    n_ok += correct
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
            fp.flush()
            os.fsync(fp.fileno())
            print(f"{tag} {n_written}/{len(todo)} done; running acc {100 * n_ok / max(n_written, 1):.1f}% "
                 f"({time.time() - tb:.0f}s for {len(grp)})", flush=True)

    print(st.summary(), flush=True)
    if quant:
        fired = st.rot_fired > 0 and st.full_update > 0 and st.done_keys() > 0
        if not fired:
            open(a.output + ".INVALID", "w").write(st.summary() + "\n")
            raise SystemExit(f"{tag} FATAL: SealKV never fired (rot_fired={st.rot_fired} "
                             f"full_update={st.full_update} done_keys={st.done_keys()})")
        print(f"{tag} QUANT-FIRE CHECK OK: done_keys={st.done_keys()}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
