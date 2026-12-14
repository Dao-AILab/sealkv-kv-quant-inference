"""Time prefill and full-batch decode in a live, single-GPU eager Qwen3-8B engine.

Use one fresh process per arm. HIP events bracket the real attention and cache
operations. The uninstrumented steady window supplies full-model step times.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import functools
import json
import math
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

from efficiency.serving.radeon_qualify import make_prompts


class FourHeadMatrixLaunch:
    """Use the experimental partials kernel behind the existing decode wrapper and merge."""
    def __getitem__(self, grid):
        from efficiency.kernel_sweep.radeon_gqa_control import _grouped

        def launch(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, cb, lengths, slots,
                   partial, lse, out, scale, default_length, hq, hk, sm, kb, vb,
                   splits, has_lengths, has_slots, tile):
            assert (hq, hk, splits, has_lengths, has_slots, tile) == (32, 8, 16, True, True, 16)
            assert abs(scale - 128 ** -.5) < 1e-8
            _grouped[(grid[0], hk, splits)](
                q, kh, vh, kc, ks, vc, vs, kt, vt, mean, cb, lengths, slots,
                partial, lse, sm, kb, 4, True, vb)
        return launch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["bf16", "k4v4", "k4v2", "k2v2"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--matrix-control", action="store_true",
                   help="Alternate deployed and diagnostic matrix decode with identical forced tokens")
    p.add_argument("--fixed-token", action="store_true", help="Force token 42 throughout the timing run")
    opt = p.parse_args()
    if opt.matrix_control and opt.arm == "bf16":
        p.error("--matrix-control requires a SealKV arm")
    if opt.matrix_control:
        os.environ["SEALKV_RADEON_BACKEND"] = "reference"
    plugin = opt.arm != "bf16"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if plugin:
        os.environ.update(SEALKV_KBITS=opt.arm[1], SEALKV_VBITS=opt.arm[3],
                          SEALKV_POOL_BYTES_PER_TOK="1")
        import sealkv_vllm
        sealkv_vllm.install()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.attention.backends import triton_attn

    batch, length, gen = 4, 16384, 64
    kw = dict(model=opt.model, dtype="bfloat16", enforce_eager=True, block_size=16,
              max_model_len=length + gen, max_num_seqs=8, max_num_batched_tokens=length + gen,
              gpu_memory_utilization=.90, enable_prefix_caching=False, enable_chunked_prefill=False)
    if plugin:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=8 * math.ceil((length + gen) / 16) + 256)
    llm = LLM(**kw)
    engine = llm.llm_engine
    prompts = make_prompts(llm.get_tokenizer(), length, batch)
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=2, ignore_eos=True), use_tqdm=False)

    targets = [(triton_attn, "unified_attention", "bf16_attention")]
    if plugin:
        from sealkv_vllm import backend as b
        from sealkv.kernels import encoders, native_hip
        targets = [(b.F, "scaled_dot_product_attention", "prefill_sdpa"),
                   (b.SealKVPool, "prefill_store", "prefill_store"),
                   (encoders, "seal_encode_kv", "prefill_encoder"),
                   (encoders, "seal2_encode_into", "prefill_encoder"),
                   (b.SealKVPool, "attend", "packed_attention"),
                   (b.SealKVPool, "seal_all", "decode_seal_all")]
        if native_hip.enabled():
            targets.append((native_hip, "encode", "native_encoder"))
        else:
            targets.append((encoders, "seal_encode_into", "prefill_encoder"))
    if opt.matrix_control:
        from sealkv.kernels import radeon
        matrix_launch = FourHeadMatrixLaunch()
    counts = {str(i): 0 for i in range(batch)}
    records = []
    sp = SamplingParams(temperature=0, max_tokens=gen, ignore_eos=True,
                        allowed_token_ids=[42] if opt.matrix_control or opt.fixed_token else None)
    for rid, prompt in zip(counts, prompts):
        engine.add_request(rid, prompt, sp)

    def timed(fn, name):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            events[name].append((start, end))
            return out
        return wrapped

    while engine.has_unfinished_requests():
        least, most = min(counts.values()), max(counts.values())
        phase = ("ramp" if least == 0 else "steady_timed" if 20 <= least < 28
                 else "steady_wall" if 8 <= least < 20 and most < gen else "other")
        if opt.matrix_control and (least == 7 or 30 <= least < 54):
            phase = "matrix_warmup" if least == 7 else ("matrix" if least % 4 in (0, 3) else "deployed")
        events = defaultdict(list)
        with ExitStack() as stack:
            if phase in ("matrix", "matrix_warmup"):
                stack.enter_context(patch.object(radeon, "_attention", matrix_launch))
            if phase in ("ramp", "steady_timed"):
                for obj, attr, name in targets:
                    stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), name)))
            start = time.perf_counter()
            outputs = engine.step()
            torch.cuda.synchronize()
            wall = (time.perf_counter() - start) * 1000
        before = list(counts.values())
        for msg in outputs:
            ids = msg.outputs[0].token_ids
            if opt.matrix_control or opt.fixed_token:
                assert all(token == 42 for token in ids)
            counts[msg.request_id] = len(ids)
        records.append(dict(phase=phase, wall_ms=wall, tokens_before=before, tokens_after=list(counts.values()),
                            events={k: [s.elapsed_time(e) for s, e in pairs] for k, pairs in events.items()}))
    assert list(counts.values()) == [gen] * batch
    steady = [r for r in records if r["phase"] == "steady_timed"]
    wall = [r["wall_ms"] for r in records if r["phase"] == "steady_wall"]
    assert len(steady) == 8 and len(wall) == 12
    attn = "packed_attention" if plugin else "bf16_attention"
    for r in steady:
        assert all(b - a == 1 for a, b in zip(r["tokens_before"], r["tokens_after"]))
        assert len(r["events"][attn]) == 36
    ramp = [r for r in records if r["phase"] == "ramp"]
    assert not plugin or sum(len(r["events"].get("prefill_store", [])) for r in ramp) == batch * 36
    summary = dict(steady_step_median_ms=statistics.median(wall),
                   steady_group_median_ms={k: statistics.median(sum(r["events"][k]) for r in steady)
                                           for k in steady[0]["events"]},
                   ramp_wall_s=sum(r["wall_ms"] for r in ramp) / 1000,
                   ramp_group_s={k: sum(sum(r["events"].get(k, [])) for r in ramp) / 1000
                                 for k in sorted(set().union(*(r["events"] for r in ramp)))})
    if opt.matrix_control:
        summary["forced_token"] = 42
        for name in ("matrix", "deployed"):
            steps = [r for r in records if r["phase"] == name]
            assert len(steps) == 12
            assert all(b - a == 1 for r in steps for a, b in zip(r["tokens_before"], r["tokens_after"]))
            summary[name + "_step_median_ms"] = statistics.median(r["wall_ms"] for r in steps)
    result = dict(arm=opt.arm, radeon_backend=native_hip.backend() if plugin else "vllm",
                  fixed_token=42 if opt.matrix_control or opt.fixed_token else None, model=opt.model, batch=batch, prompt_tokens=length, generated=gen,
                  image=os.environ.get("DEEPINFER_IMAGE_ID"), visible=os.environ.get("HIP_VISIBLE_DEVICES"),
                  torch=str(torch.__version__), hip=torch.version.hip, summary=summary, steps=records)
    opt.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
