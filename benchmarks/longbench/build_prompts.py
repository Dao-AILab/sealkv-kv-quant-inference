#!/usr/bin/env python3
"""Build frozen LongBench v1 prompts for the six QA tasks in ``arms.py::TASKS``. Prompt templates and
max generation lengths come from the vendored ``vendor/pred.py`` (see ``vendor/SOURCE.txt``), so every
arm and both engines read byte-identical text.

Per sample: ``prompt = dataset2prompt[task].format(**row)``. If the prompt has more than
``--max-length`` tokens (default 31,500, which leaves room for the generation budget in a 32K
context), keep the first and last ``max_length // 2`` tokens and cut the middle. Tasks not in
``arms.py::NO_CHAT_TASKS`` then use the model's chat template with thinking off. Thinking is off
because a thinking trace would use up ``max_new_tokens`` before an answer appears.

The default models (Qwen3-4B, 8B and 14B) share one tokenizer and chat template. The script checks
this before writing anything. A model with a different tokenizer (for example Qwen3-0.6B in a smoke
test) is not assumed to match, so pass ``--models`` with one model at a time.

Usage:
  # after `python benchmarks/data/fetch_data.py longbench_data --root outputs/data`:
  python -m benchmarks.longbench.build_prompts --data-root outputs/data --out benchmarks/longbench/prompts
  python -m benchmarks.longbench.build_prompts --models Qwen/Qwen3-0.6B --tasks qasper \\
      --data-root outputs/data --out outputs/longbench/prompts_smoke   # a small, fast prompt set
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile

from benchmarks.longbench.arms import NO_CHAT_TASKS, TASKS

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]
MAX_LENGTH = 31500


def _tok_fingerprint(tok) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(sorted(tok.get_vocab().items())).encode())
    h.update((tok.chat_template or "").encode())
    h.update(json.dumps(sorted(str(t) for t in tok.all_special_tokens)).encode())
    return h.hexdigest()[:16]


def extract_task_data(data_zip: str, task: str, out_dir: str, task_hashes: dict) -> str:
    """Extract ``data/<task>.jsonl`` from the fetched LongBench ``data.zip`` if not already present,
    verifying it against ``task_hashes.json`` (see ``datasets.json``). Returns the path to the extracted file."""
    out_path = os.path.join(out_dir, f"{task}.jsonl")
    want = task_hashes.get(task, {}).get("sha256")
    if os.path.exists(out_path):
        got = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
        if want is None or got == want:
            return out_path
        raise ValueError(f"{out_path} does not match task_hashes.json (got {got}, want {want}); delete it and re-extract")
    with zipfile.ZipFile(data_zip) as z:
        cand = [n for n in z.namelist() if n.split("/")[-1] == f"{task}.jsonl"]
        if len(cand) != 1:
            raise ValueError(f"expected exactly one {task}.jsonl in {data_zip}, found {cand}")
        raw = z.read(cand[0])
    got = hashlib.sha256(raw).hexdigest()
    if want is not None and got != want:
        raise ValueError(f"{task}.jsonl extracted from {data_zip} has sha256 {got}, expected {want} "
                          f"(task_hashes.json) -- data.zip may not be the pinned commit's copy")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)
    return out_path


def build_task(tok, task: str, data_path: str, prompt_fmt: str, max_gen: int, max_length: int) -> list[dict]:
    rows = [json.loads(line) for line in open(data_path) if line.strip()]
    chat = task not in NO_CHAT_TASKS
    out = []
    for i, obj in enumerate(rows):
        prompt = prompt_fmt.format(**obj)
        ids = tok(prompt, truncation=False).input_ids
        orig_tokens, truncated = len(ids), False
        if len(ids) > max_length:
            half = max_length // 2
            prompt = (tok.decode(ids[:half], skip_special_tokens=True)
                      + tok.decode(ids[-half:], skip_special_tokens=True))
            truncated = True
        if chat:
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        n = len(tok(prompt, truncation=False).input_ids)
        out.append(dict(index=i, _id=obj["_id"], task=task, prompt=prompt, max_gen=max_gen,
                        answers=obj["answers"], all_classes=obj["all_classes"], length=obj["length"],
                        orig_tokens=orig_tokens, truncated=truncated, prompt_tokens=n, chat=chat))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma-separated HF model ids that must share one tokenizer/chat template "
                         "(checked; default: Qwen3-4B, 8B and 14B)")
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated task names to build")
    ap.add_argument("--data-root", default="outputs/data",
                    help="a fetch_data.py --root; must contain longbench/data.zip (fetch_data.py longbench_data)")
    ap.add_argument("--out", default=os.path.join(HERE, "prompts"), help="output directory for prompts/<task>.jsonl")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH, help="truncate-in-the-middle threshold, in tokens")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    models = args.models.split(",")
    tasks = args.tasks.split(",")
    task_hashes = json.load(open(os.path.join(HERE, "task_hashes.json")))
    prompts_json = json.load(open(os.path.join(HERE, "vendor", "dataset2prompt.json")))
    maxlen_json = json.load(open(os.path.join(HERE, "vendor", "dataset2maxlen.json")))
    data_zip = os.path.join(args.data_root, "longbench", "data.zip")
    # Extracted task files are raw LongBench data. They go under --data-root, next to the fetched
    # data.zip, and never inside this package: the package ships no data, only datasets.json and
    # task_hashes.json.
    data_dir = os.path.join(args.data_root, "longbench", "data")

    fps = {}
    toks = {}
    for m in models:
        toks[m] = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
        fps[m] = _tok_fingerprint(toks[m])
    print("tokenizer fingerprints:", fps, flush=True)
    if len(set(fps.values())) != 1:
        raise SystemExit(f"build_prompts: {models} do not share one tokenizer/chat template ({fps}); "
                          "build prompts per model instead (pass one model at a time in --models)")
    tok = toks[models[0]]

    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for task in tasks:
        data_path = extract_task_data(data_zip, task, data_dir, task_hashes)
        rows = build_task(tok, task, data_path, prompts_json[task], maxlen_json[task], args.max_length)
        with open(os.path.join(args.out, f"{task}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tot = sum(r["prompt_tokens"] for r in rows)
        summary[task] = dict(n=len(rows), max_gen=rows[0]["max_gen"], chat=rows[0]["chat"],
                             prompt_tokens_total=tot, prompt_tokens_mean=round(tot / len(rows)),
                             prompt_tokens_max=max(r["prompt_tokens"] for r in rows),
                             truncated=sum(r["truncated"] for r in rows),
                             sha256=hashlib.sha256(open(os.path.join(args.out, f"{task}.jsonl"), "rb").read()).hexdigest())
        print(task, {k: v for k, v in summary[task].items() if k != "sha256"}, flush=True)
    summary["_meta"] = dict(max_length=args.max_length, tokenizer_fingerprint=fps[models[0]],
                            chat_template_kwargs={"enable_thinking": False}, no_chat=NO_CHAT_TASKS,
                            models=models)
    with open(os.path.join(args.out, "SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[build_prompts] wrote {len(tasks)} task file(s) to {args.out}")


if __name__ == "__main__":
    main()
