"""Slot-isolation test: run FOUR different long contexts concurrently, each with its OWN
needle, and require every row to answer its own. A store that mixed rows up -- a wrong slot
map, a stale CUDA-graph pointer, a ring that wrapped into the neighbour -- would show up as a
row answering someone else's code, which a single-sequence test cannot detect.

Usage: verify_slots.py --arm {bf16,k4v4,k4v2,k2v2} [--graphs] [--model Qwen/Qwen3-8B]
      [--revision REV]
"""
from __future__ import annotations
import argparse, json, math, os


def main():
    """Everything below runs inside main(), not at import time, so importing this module has no
    side effects. The vLLM engine-core child re-imports the module under the name __mp_main__,
    which is why the guard below accepts both names."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["bf16", "k4v4", "k4v2", "k2v2"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--tokens", type=int, default=9000)
    A = ap.parse_args()

    OWN = A.arm != "bf16"
    # In-process EngineCore: the script reads sealkv_vllm.backend._POOL after generate(), which
    # exists only in the process that ran attention.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if OWN:
        os.environ["SEALKV_KBITS"] = "2" if A.arm == "k2v2" else "4"
        os.environ["SEALKV_VBITS"] = "4" if A.arm == "k4v4" else "2"
        import sealkv_vllm
        sealkv_vllm.install()

    import torch                                                       # noqa: E402
    from vllm import LLM, SamplingParams                               # noqa: E402

    CODES = ["74-ALPHA-92", "31-BRAVO-58", "67-DELTA-15", "23-ECHO-80"]
    VAULTS = ["Zurich", "Geneva", "Basel", "Lugano"]
    CITIES = ["Oslo", "Lima", "Cairo", "Perth", "Dakar", "Kyoto", "Boston", "Vienna"]
    GOODS = ["bearings", "resistors", "pigments", "alloys", "gaskets", "ceramics"]

    N = len(CODES)
    mml = A.tokens + 512
    kw = dict(model=A.model, enforce_eager=not A.graphs, gpu_memory_utilization=0.93,
              max_model_len=mml, dtype="bfloat16", max_num_seqs=N,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_num_batched_tokens=mml + 64,
              **({"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                         "cudagraph_capture_sizes": [1, 2, 4]}} if A.graphs else {}))
    if A.revision:
        kw["revision"] = A.revision
    if OWN:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=N * math.ceil(mml / 16) + 256)
    llm = LLM(**kw)
    tok = llm.get_tokenizer()


    def build(r):
        """Row r: its own filler (different seed text), its own needle, at its own depth."""
        lines = [f"Entry {r}-{i:05d}: the {CITIES[(i + r) % len(CITIES)]} depot logged "
                 f"{1000 + (i * 37 + r * 911) % 8000} units of {GOODS[(i * 7 + r) % len(GOODS)]} "
                 f"in week {1 + (i * 13 + r) % 52}." for i in range(4000)]
        lo, hi = 0, len(lines)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(tok.encode("\n".join(lines[:mid]))) < A.tokens:
                lo = mid + 1
            else:
                hi = mid
        use = lines[:lo]
        cut = int(len(use) * (0.3 + 0.15 * r))              # different depth per row
        needle = f"The secret access code for the {VAULTS[r]} vault is {CODES[r]}."
        q = (f"\n\nQuestion: What is the secret access code for the {VAULTS[r]} vault? "
             f"Answer with the code only.\nAnswer:")
        return "\n".join(use[:cut] + [needle] + use[cut:]) + q


    prompts = [build(r) for r in range(N)]
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16, ignore_eos=True)


    def _rows(outs):
        rows = []
        for r, o in enumerate(outs):
            t = o.outputs[0].text
            own = CODES[r] in t
            others = [CODES[k] for k in range(N) if k != r and CODES[k] in t]
            rows.append({"row": r, "vault": VAULTS[r], "own_code_found": own,
                         "other_rows_codes_found": others, "text": t.strip()[:60]})
        return rows


    rows = _rows(llm.generate(prompts, sp, use_tqdm=False))
    # a SECOND generation over the SAME prompts: every slot from run 1 must have been freed and
    # is now reassigned (or reused) cleanly -- a leaked slot would corrupt this run instead.
    rows2 = _rows(llm.generate(prompts, sp, use_tqdm=False))

    res = {"arm": A.arm, "model": A.model, "graphs": bool(A.graphs), "rows": rows, "rows_run2": rows2,
           "all_rows_correct": all(x["own_code_found"] for x in rows),
           "all_rows_correct_run2": all(x["own_code_found"] for x in rows2),
           "any_cross_contamination": any(x["other_rows_codes_found"] for x in rows),
           "any_cross_contamination_run2": any(x["other_rows_codes_found"] for x in rows2)}
    if OWN:
        import sealkv_vllm.backend as _B
        pool = list(_B._POOL.values())[0]
        res["L"] = pool.b["L"][:N].tolist()
        res["sealed_rows"] = pool.b["s"][:N].tolist()
    print("SLOTS " + json.dumps(res))


if __name__ in ("__main__", "__mp_main__"):
    main()
