"""Measure SealKV/BF16 on a fixed token schedule with vLLM 0.16's in-process engine.

Run each width in a fresh process. A JSONL record is flushed after every shape.
"""
import argparse
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--arm", required=True, choices=["bf16", "k4v4", "k4v2", "k2v2"])
    p.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 16384])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--quality-only", action="store_true", help="Run only teacher-forced logits comparisons")
    p.add_argument("--memory-only", action="store_true", help="Skip per-shape warmups and sample memory during generation")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--mixed", action="store_true", help="Check slot reuse with staggered lengths")
    p.add_argument("--gpu-util", type=float, default=.90)
    p.add_argument("--matched-reuse", action="store_true", help="Check graph slot reuse at a fixed batch size and report single-batch logit differences")
    p.add_argument("--graphs", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--kl-dir", type=Path, help="Store BF16 or compare paired teacher-forced logits")
    p.add_argument("--save-quality-reference", help="Save this arm's teacher-forced log probabilities under this label")
    p.add_argument("--quality-reference", default="bf16", help="Label of the teacher-forced comparison run")
    args = p.parse_args()
    if min(args.batches + args.lengths + [args.tp]) < 1 or args.output_tokens < 2:
        p.error("positive input sizes and at least two output tokens are required")
    if args.quality_only and (not args.kl_dir or args.mixed or args.memory_only):
        p.error("--quality-only requires --kl-dir and a dedicated quality run")
    if (args.mixed or args.matched_reuse) and (max(args.batches) < 2 or max(args.lengths) < 384):
        p.error("--mixed needs at least two slots and a context of at least 384")
    return args


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f, flush=True)
    print("MEASUREMENT", json.dumps(record), flush=True)


def make_prompts(tok, length, batch):
    result = []
    for row in range(batch):
        lines = [f"Record {i}: sensor {row + 1} sampled {i * 17 % 97} degrees at station {i % 23}."
                 for i in range(length // 8 + 8)]
        ids = tok.encode("\n".join(lines), add_special_tokens=False)[:length]
        assert len(ids) == length
        result.append({"prompt_token_ids": ids})
    return result


def measure(engine, prompts, sp, prefix):
    import numpy as np
    starts = {}
    arrivals = {}
    last_ids = {}
    for row, prompt in enumerate(prompts):
        rid = f"{prefix}-{row}"
        starts[rid] = time.perf_counter()
        arrivals[rid] = []
        last_ids[rid] = []
        engine.add_request(rid, prompt, sp)
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = time.perf_counter()
        for msg in outputs:
            ids = list(msg.outputs[0].token_ids)
            count = len(ids) - len(last_ids[msg.request_id])
            if count:
                assert count == 1, "latency measurement needs one token per decode step"
                arrivals[msg.request_id].append(now)
                last_ids[msg.request_id] = ids
    end = max(t[-1] for t in arrivals.values())
    intervals = [1000 * (b - a) for times in arrivals.values() for a, b in zip(times, times[1:])]
    assert all(len(t) == sp.max_tokens for t in arrivals.values())
    return dict(ttft_ms=[1000 * (t[0] - starts[r]) for r, t in arrivals.items()],
                tpot_p50_ms=float(np.percentile(intervals, 50)),
                tpot_p95_ms=float(np.percentile(intervals, 95)),
                generated_ids=list(last_ids.values()),
                output_tokens_s=sum(map(len, arrivals.values())) / (end - min(starts.values())))


def store_stats():
    from sealkv_vllm import backend
    from sealkv.kernels import native_hip
    pool, = backend._POOL.values()
    if pool.n_impls != pool.nL:
        raise RuntimeError(f"SealKV bound {pool.n_impls} of {pool.nL} attention layers")
    b = pool.b
    mid = sum(t.nbytes for k, t in b.items() if k.startswith("mid_"))
    capacity = pool.nL * pool.nslot * pool.nkh * pool.SM
    assert mid == backend.SLOT_B * capacity
    return dict(radeon_backend=native_hip.backend() if b["L"].is_cuda and backend.torch.version.hip else None,
                native_library=str(native_hip.module().__file__) if native_hip.enabled() else None,
                codes_address=b["mid_kc"].data_ptr(), device=str(b["mid_kc"].device), layers=pool.n_impls, slots=pool.nslot, kv_heads=pool.nkh, mid_capacity=pool.SM,
                mid_bytes=mid, mid_bytes_per_token_head=mid // capacity,
                lengths=b["L"].tolist(), sealed=b["s"].tolist(), freed=pool.n_freed,
                pool_tensors_bytes=sum(t.nbytes for t in b.values()) + pool.ident.nbytes + pool.slot_lut.nbytes,
                scratch_bytes=sum(t.nbytes for s in backend._SCRATCH.values() for t in s if t is not None))


class ProcessVram:
    """Peak resident bytes by PCI address, sampled from this worker's AMD DRM clients."""
    def __init__(self):
        clients = {}
        for fd in Path("/proc/self/fdinfo").glob("*"):
            try:
                fields = dict(line.split(":", 1) for line in fd.read_text().splitlines() if ":" in line)
            except OSError:
                continue
            if "drm-resident-vram" in fields and "drm-pdev" in fields:
                pci = fields["drm-pdev"].strip()
                clients[pci, fields["drm-client-id"].strip()] = fd
        self.clients = clients
        self.peaks = {}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while True:
            totals = {}
            for (pci, _), fd in self.clients.items():
                try:
                    lines = fd.read_text().splitlines()
                except OSError:
                    continue
                for line in lines:
                    if line.startswith("drm-resident-vram:"):
                        _, number, unit = line.split()
                        totals[pci] = totals.get(pci, 0) + int(number) * {"KiB": 1024, "MiB": 1 << 20, "B": 1}[unit]
                        break
            for pci, value in totals.items():
                self.peaks[pci] = max(self.peaks.get(pci, 0), value)
            if self.done.wait(.05):
                return

    def finish(self):
        self.done.set()
        self.thread.join()
        return self.peaks


def worker_stats(worker, plugin, reset=False):
    import torch
    if reset:
        torch.cuda.reset_peak_memory_stats()
        worker._sealkv_vram = ProcessVram()
        return
    runner = worker.model_runner
    layers = runner.vllm_config.compilation_config.static_forward_context.values()
    impls = {type(layer.impl).__name__ for layer in layers if hasattr(layer, "impl")}
    return dict(rank=worker.rank, resident_peak_by_pci=worker._sealkv_vram.finish(), impls=sorted(impls), store=store_stats() if plugin else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def check_mixed(llm, tok, max_len):
    from vllm import SamplingParams
    lengths = [96, min(1024, max_len - 16)]
    prompts = [make_prompts(tok, length, 1)[0] for length in lengths]
    sp = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for n in (4, 16)]
    baseline = [llm.generate([p], s, use_tqdm=False)[0].outputs[0].token_ids for p, s in zip(prompts, sp)]
    def run(order):
        outs = llm.generate([prompts[i] for i in order], [sp[i] for i in order], use_tqdm=False)
        for i, out in zip(order, outs):
            assert list(out.outputs[0].token_ids) == list(baseline[i]), (i, out.outputs[0].token_ids, baseline[i])
    run([0, 1])
    run([1, 0])
    return dict(lengths=lengths, generated=[list(x) for x in baseline], orders=[[0, 1], [1, 0]])


def matched_reuse(llm, tok, max_len):
    """Isolate slot order from the model's batch-dependent compiled GEMMs."""
    from vllm import SamplingParams
    lengths = [96, min(1024, max_len - 16)]
    prompts = [make_prompts(tok, length, 1)[0] for length in lengths]
    params = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, logprobs=2) for n in (4, 16)]
    def run(order):
        outputs = llm.generate([prompts[i] for i in order], [params[i] for i in order], use_tqdm=False)
        return {i: out.outputs[0] for i, out in zip(order, outputs)}
    solo = {i: run([i])[i] for i in range(2)}
    from sealkv_vllm import backend
    pool, = backend._POOL.values()
    def drain_retirements():
        # Offline LLM.generate returns the final token before the worker receives
        # the next scheduler output containing finished_req_ids.
        engine = llm.llm_engine
        scheduler = engine.engine_core.engine_core.scheduler
        if scheduler.has_unfinished_requests():
            raise AssertionError("Unexpected live request after offline generate")
        if scheduler.has_finished_requests():
            assert not engine.step()
        if pool.key2slot or len(pool.free) != pool.N:
            raise AssertionError("The worker retained a slot after processing retirements")
    drain_retirements()
    transitions = []
    results = []
    for order in ([0, 1], [1, 0]):
        pair = []
        for reverse in (True, False):
            pool.free.sort(reverse=reverse)
            before = list(reversed(pool.free))
            freed = pool.n_freed
            pair.append(run(order))
            drain_retirements()
            transitions.append(dict(order=order, allocation_order=before, freed=pool.n_freed-freed))
            assert pool.n_freed-freed == 2 and not pool.key2slot
        for i in order:
            if list(pair[0][i].token_ids) != list(pair[1][i].token_ids):
                raise AssertionError(f"Changing only physical slots changed row {i}")
        results.append(pair[0])

    def differences(first, second):
        mismatches = []
        for i in range(2):
            for step, (a, b) in enumerate(zip(first[i].token_ids, second[i].token_ids)):
                if a != b:
                    def scores(output):
                        return {str(k): v.logprob for k, v in output.logprobs[step].items()}
                    mismatches.append(dict(row=i, step=step+1, first_token=a, second_token=b,
                                           first_logprobs=scores(first[i]), second_logprobs=scores(second[i])))
                    break
        return mismatches

    return dict(lengths=lengths, transitions=transitions,
                batch_ids=[list(results[0][i].token_ids) for i in range(2)],
                single_batch_differences=differences(solo, results[0]),
                scheduling_order_differences=differences(*results))


def quality(llm, args, tok, prompt_len):
    import torch
    from benchmarks.kld.served_kld import _Hook
    from vllm import SamplingParams
    count = min(32, args.output_tokens)
    sequence = make_prompts(tok, prompt_len + count, 1)[0]["prompt_token_ids"]
    _Hook.n, _Hook.step, _Hook.rec_start = 1, 0, 0
    _Hook.targets = torch.tensor([sequence[prompt_len:]], device="cuda")
    _Hook.rec = torch.empty((1, count, llm.llm_engine.model_config.get_vocab_size()), device="cuda")
    _Hook.armed = True
    try:
        out = llm.generate([{"prompt_token_ids": sequence[:prompt_len]}],
                           SamplingParams(max_tokens=count, temperature=0, ignore_eos=True), use_tqdm=False)
        assert list(out[0].outputs[0].token_ids) == sequence[prompt_len:] and _Hook.step == count
    finally:
        _Hook.armed = False
    logp = _Hook.rec[0, 1:].cpu().double()
    label = args.save_quality_reference or args.quality_reference
    path = args.kl_dir / f"{label}-{prompt_len}.pt"
    if args.arm == "bf16" or args.save_quality_reference:
        args.kl_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"ids": sequence, "model": args.model, "logp": logp}, path)
        return {"reference": str(path), "positions": len(logp)}
    ref = torch.load(path, weights_only=True)
    assert ref["ids"] == sequence and ref["model"] == args.model
    # The hook stores FP32 log-softmax. Normalize again in FP64 so
    # differences in normalization rounding do not dominate small KLs.
    p = torch.log_softmax(ref["logp"], dim=-1)
    q = torch.log_softmax(logp, dim=-1)
    kl = (p.exp() * (p - q)).sum(-1)
    return {"reference_label": label, "positions": len(kl), "kl_mean": kl.mean().item(),
            "kl_p95": kl.quantile(.95).item(), "kl_by_position": kl.tolist(),
            "max_logp_delta": (q-p).abs().max().item(), "top1_agreement": (p.argmax(-1)==q.argmax(-1)).double().mean().item()}


def main():
    args = parse_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    plugin = args.arm != "bf16"
    if plugin:
        os.environ.update(SEALKV_QUALIFY_PLUGIN="1", SEALKV_KBITS=args.arm[1], SEALKV_VBITS=args.arm[3], SEALKV_POOL_BYTES_PER_TOK="1")
        import sealkv_vllm
        sealkv_vllm.install()
    import torch
    import triton
    import vllm
    from vllm import LLM, SamplingParams
    if args.kl_dir and args.tp != 1:
        raise ValueError("Teacher-forced capture requires TP=1")
    n = max(args.batches)
    mml = max(args.lengths) + args.output_tokens
    kw = dict(model=args.model, tensor_parallel_size=args.tp, disable_custom_all_reduce=args.tp > 1, dtype="bfloat16", enforce_eager=not args.graphs, block_size=16,
              max_model_len=mml, max_num_seqs=n, max_num_batched_tokens=mml,
              gpu_memory_utilization=args.gpu_util, enable_prefix_caching=False, enable_chunked_prefill=False)
    if plugin:
        kw.update(attention_backend="CUSTOM", kv_cache_dtype="sealkv",
                  num_gpu_blocks_override=n * math.ceil(mml / 16) + 256)
    if args.graphs:
        kw["compilation_config"] = dict(cudagraph_mode="FULL_AND_PIECEWISE",
                                         cudagraph_capture_sizes=sorted(set(args.batches)))
    start = time.perf_counter()
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=args.output_tokens, temperature=0, ignore_eos=True)
    base = dict(tp=args.tp, arm=args.arm, model=args.model, graphs=args.graphs, torch=str(torch.__version__),
                hip=torch.version.hip, triton=triton.__version__, vllm=vllm.__version__)
    append(args.output, dict(base, event="startup", seconds=time.perf_counter() - start))
    timed_lengths = [] if args.quality_only else args.lengths
    for length in timed_lengths:
        for batch in args.batches:
            prompts = make_prompts(tok, length, batch)
            short = SamplingParams(max_tokens=2, temperature=0, ignore_eos=True)
            warm = time.perf_counter()
            if not args.memory_only:
                llm.generate(prompts, short, use_tqdm=False)
            warm_s = time.perf_counter() - warm
            llm.collective_rpc(worker_stats, args=(plugin, True))
            result = measure(llm.llm_engine, prompts, sp, f"{length}-{batch}")
            ranks = llm.collective_rpc(worker_stats, args=(plugin,))
            append(args.output, dict(base, event="memory" if args.memory_only else "generation", input_tokens=length, batch=batch,
                                     output_tokens=args.output_tokens, warm_s=warm_s,
                                     peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in ranks),
                                     peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in ranks),
                                     ttft_p50_ms=statistics.median(result["ttft_ms"]),
                                     ranks=ranks, store=ranks[0]["store"], **result))
    if args.mixed:
        append(args.output, dict(base, event="slot_reuse", **check_mixed(llm, tok, mml)))
    if args.matched_reuse:
        append(args.output, dict(base, event="matched_reuse", **matched_reuse(llm, tok, mml)))
    if args.kl_dir:
        from benchmarks.kld.served_kld import _install_hook
        _install_hook()
        for length in args.lengths:
            append(args.output, dict(base, event="quality", input_tokens=length, **quality(llm, args, tok, length)))


if __name__ == "__mp_main__" and os.environ.get("SEALKV_QUALIFY_PLUGIN") == "1":
    import sealkv_vllm
    sealkv_vllm.install()


if __name__ == "__main__":
    main()
