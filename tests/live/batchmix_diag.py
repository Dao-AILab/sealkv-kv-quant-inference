#!/usr/bin/env python3
"""Diagnostic for the batchmix check: compares SealKV and BF16 greedy outputs on the same prompts.

  run:      python batchmix_diag.py run --arm sealkv|bf16 --gpu-id G --out PREFIX
            (width from SEALKV_KBITS / SEALKV_VBITS). Builds the batchmix prompts and generation
            lengths, then (1) generates them together, as the check does, and (2) generates each
            prompt alone in the same engine. Greedy, top-5 logprobs at every generated position
            -> PREFIX.<arm>.json
  compare:  python batchmix_diag.py compare --out PREFIX
            per request: batched == solo for each arm (a slot or batch-composition bug would break
            this for SealKV only), first divergence of SealKV from BF16, and BF16's own logprob
            margin between its token and the token SealKV chose there (a near-tie means
            quantization noise, not corruption)."""
import argparse, json, os

TOK_N = [8, 40, 300, 900, 2000, 60, 1500, 20]          # = release_live_checks._batchmix_arm
GENS = [16, 64, 24, 100, 32, 200, 48, 12]


def _lp(o):
    return [{str(t): round(v.logprob, 5) for t, v in d.items()} for d in (o.logprobs or [])]


def run(a):
    import release_live_checks as R          # sibling module: tests/live/release_live_checks.py
    R._env(a.gpu_id)
    from vllm import SamplingParams
    B = R._plugin() if a.arm == "sealkv" else None
    llm = R._llm(a.arm == "sealkv", 3072, 8, a.model, a.revision)
    tk = llm.get_tokenizer()
    prompts = []
    for i, n in enumerate(TOK_N):
        base = f"Request {i}: " + R.LONG * (n // len(tk.encode(R.LONG)) + 1)
        prompts.append(tk.decode(tk.encode(base)[:n]))
    sps = [SamplingParams(temperature=0.0, max_tokens=m, ignore_eos=True, logprobs=5) for m in GENS]
    ob = llm.generate(prompts, sampling_params=sps, use_tqdm=False)
    res = {"arm": a.arm, "model": a.model, "kbits": os.environ.get("SEALKV_KBITS"),
           "vbits": os.environ.get("SEALKV_VBITS"),
           "prompt_tok": [len(x.prompt_token_ids) for x in ob],
           "batched": [list(x.outputs[0].token_ids) for x in ob], "batched_lp": [_lp(x.outputs[0]) for x in ob],
           "solo": [], "solo_lp": []}
    for p, sp in zip(prompts, sps):
        o = llm.generate([p], sampling_params=[sp], use_tqdm=False)[0]
        res["solo"].append(list(o.outputs[0].token_ids)); res["solo_lp"].append(_lp(o.outputs[0]))
    if B is not None:
        pool = next(iter(B._POOL.values()))
        res["slots"] = {"live": len(pool.key2slot), "freed": pool.n_freed, "reclaimed": pool.n_reclaimed}
    json.dump(res, open(f"{a.out}.{a.arm}.json", "w"))
    print(f"[diag/{a.arm}] prompts {res['prompt_tok']} batched==solo "
          f"{sum(x == y for x, y in zip(res['batched'], res['solo']))}/{len(prompts)}", flush=True)


def compare(a):
    S = json.load(open(f"{a.out}.sealkv.json")); F = json.load(open(f"{a.out}.bf16.json"))
    print(f"width K{S['kbits']}V{S['vbits']}  slots {S.get('slots')}")
    print("req prompt_tok sealed? | sealkv batched==solo | bf16 batched==solo | first div vs bf16 | "
          "bf16 margin (its token - sealkv token) | sealkv margin (its token - bf16 token)")
    rows = []
    for i, n in enumerate(S["prompt_tok"]):
        sb, ss, fb, fs = S["batched"][i], S["solo"][i], F["batched"][i], F["solo"][i]
        j = next((k for k in range(min(len(sb), len(fb))) if sb[k] != fb[k]), None)
        mf = ms = None
        if j is not None:
            lf, ls = F["batched_lp"][i][j], S["batched_lp"][i][j]
            ts, tf = str(sb[j]), str(fb[j])
            mf = lf[tf] - lf[ts] if ts in lf else f">{lf[tf] - min(lf.values()):.3f}"
            ms = ls[ts] - ls[tf] if tf in ls else f">{ls[ts] - min(ls.values()):.3f}"
        row = dict(req=i, prompt_tok=n, sealed=n > 384, sk_batched_eq_solo=sb == ss, bf_batched_eq_solo=fb == fs,
                   first_div=j, gen=len(sb), bf16_margin=mf, sealkv_margin=ms)
        rows.append(row)
        f = lambda m: "--" if m is None else (m if isinstance(m, str) else f"{m:.3f}")
        print(f"{i:3d} {n:6d} {'yes' if n > 384 else 'no ':3s} | {str(sb == ss):5s} | {str(fb == fs):5s} | "
              f"{'none' if j is None else f'{j}/{len(sb)}':>8s} | {f(mf):>8s} | {f(ms):>8s}")
    json.dump(rows, open(f"{a.out}.compare.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "compare"])
    ap.add_argument("--arm", choices=["sealkv", "bf16"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else compare(a)
