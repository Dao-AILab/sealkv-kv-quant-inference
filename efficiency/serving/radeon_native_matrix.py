"""Find the resident batch limit and remeasure candidate peaks using paired short/long generations."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


def mlp_fault_at_zero_free_memory(log):
    """Identify the observed vLLM MLP fault at the allocator limit separately from a clean OOM."""
    if "HSA_STATUS_ERROR_MEMORY_FAULT" not in log or not re.search(
            r"memory mapping failed with OOM[^\n]*\(free: 0,", log):
        return None
    fault = re.search(r"faulting addr: [^,\n]+, kernel: (triton_[^\]\n]*unquantized_gemm_silu[^\]\n]*)\]", log)
    return fault[1] if fault else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["bf16", "k4v4", "k4v2", "k2v2"], required=True)
    parser.add_argument("--context", choices=["16k", "64k"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--survey-only", action="store_true", help="Explore steady throughput using real 64-token generations")
    parser.add_argument("--survey", type=Path, help="Use a matching survey to prioritize candidate batches on this board")
    parser.add_argument("--b1-bf16-blocks", type=int, help="Replay a previous BF16 B1 cache budget, leaving larger batches on automatic profiling")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, VLLM_ALLOW_LONG_MAX_MODEL_LEN="1", SEALKV_POOL_BYTES_PER_TOK="1",
               SEALKV_RADEON_BACKEND="hip", PYTORCH_ALLOC_CONF="expandable_segments:True")
    base = [sys.executable, "-m", "efficiency.serving.sweep_512", "--model", args.model,
            "--gpu-util", ".99", "--audit-residency"]
    if args.context == "64k":
        base += ["--prompt-tokens", "64920", "--yarn-factor", "4"]
    else:
        base += ["--prompt-tokens", "15768"]
    if args.arm == "bf16":
        base += ["--no-plugin"]
    else:
        env.update(SEALKV_KBITS=args.arm[1], SEALKV_VBITS=args.arm[3])
        base += ["--plugin", "--kbits", args.arm[1], "--vbits", args.arm[3]]

    def run(batch, paired, repeat_e2e=False, e2e_blocks=None):
        tag = "e2e" if repeat_e2e else ("paired" if paired else "screen")
        if e2e_blocks is not None:
            tag = f"e2e-blocks{e2e_blocks}"
        path = args.output / f"{args.context}-{args.arm}-b{batch}-{tag}.log"
        flags = ["--reps", "3"] if paired else ["--capacity-only"]
        if repeat_e2e:
            flags += ["--e2e-reps", "3"]
        block_override = e2e_blocks
        if block_override is None and args.arm == "bf16" and batch == 1:
            block_override = args.b1_bf16_blocks
        if block_override is not None:
            flags += ["--bf16-cache-blocks", str(block_override)]
            if path.exists():
                previous = path.read_text(errors="replace")
                expected = f"num_gpu_blocks_override={block_override}"
                if expected not in previous:
                    path.rename(path.with_suffix(f".other-budget-{time.time_ns()}.log"))
        prefix = "SWEEP " if paired else "CAPACITY "
        first_fault = path.with_suffix(".first-mlp-fault.log")
        def read():
            if not path.exists():
                return None
            data = path.read_text(errors="replace")
            for line in reversed(data.splitlines()):
                if line.startswith(prefix):
                    return json.loads(line[len(prefix):])
            if any(msg in data for msg in ("RESIDENCY_LIMIT", "torch.OutOfMemoryError:",
                                           "No available memory for the cache blocks",
                                           "larger than the available KV cache memory",
                                           "No memory available for the cache blocks")):
                return False
            kernel = mlp_fault_at_zero_free_memory(data)
            if kernel and first_fault.is_file() and mlp_fault_at_zero_free_memory(first_fault.read_text()) == kernel:
                return False
            return None
        value = read()
        if value is None:
            for attempt in range(6):
                if path.is_file() and mlp_fault_at_zero_free_memory(path.read_text(errors="replace")):
                    if first_fault.exists():
                        raise RuntimeError(f"Different GPU faults during capacity testing. See {path}.")
                    path.rename(first_fault)
                child_env = env if not first_fault.is_file() else dict(env, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1")
                with path.open("w") as log:
                    call = subprocess.run(base + ["--n", str(batch)] + flags, stdout=log,
                                          stderr=subprocess.STDOUT, env=child_env)
                value = read()
                if value is not None:
                    break
                diagnostics = path.read_text(errors="replace")
                if mlp_fault_at_zero_free_memory(diagnostics) and not first_fault.is_file():
                    continue
                if "on startup is less than desired GPU memory utilization" not in diagnostics:
                    break
                # An occupied board is an invalid experiment, not a cache capacity measurement.
                path.rename(path.with_suffix(f".startup-{attempt}.log"))
                time.sleep(20)

            if value is None:
                raise RuntimeError(f"Unexpected exit {call.returncode}. See {path}.")
        print(args.context, args.arm, batch, tag, "resident" if value else "capacity limit", flush=True)
        return value

    if args.survey_only:
        points = {}
        batch = 1
        while record := run(batch, False):
            points[batch] = record
            batch += 1
        result = dict(arm=args.arm, context=args.context, model=args.model, visible=env.get("HIP_VISIBLE_DEVICES"),
                      image=env.get("DEEPINFER_IMAGE_ID"), first_excluded=batch, screening=points)
        (args.output / f"survey-{args.context}-{args.arm}.json").write_text(json.dumps(result, indent=2) + "\n")
        return

    one = run(1, True)
    if not one:
        raise RuntimeError("B1 cannot run under the stated memory and graph settings")
    screened = {1: one}
    # A survey explicitly placed in this run directory has the same resume
    # semantics as saved point logs. Only measurements on this board enter ratios.
    local_survey = args.output / f"survey-{args.context}-{args.arm}.json"
    if args.survey is None and local_survey.is_file():
        args.survey = local_survey
    if args.survey:
        survey = json.loads(args.survey.read_text())
        if (survey["arm"], survey["context"], survey["model"], survey["image"]) != (
                args.arm, args.context, args.model, env.get("DEEPINFER_IMAGE_ID")):
            raise ValueError("Survey does not match the requested workload")
        prior = {int(b):r["audit"]["screen_tokps"] for b,r in survey["screening"].items()}
        near = {b for b in prior if prior[b] >= .90 * max(prior.values())}
        targets = {2, 4, 8, 16, 32, *near, max(prior)-1, max(prior), max(prior)+1}
        targets.update({n for b in near for n in (b-1,b+1)})
        for batch in sorted(n for n in targets if 1 < n <= max(prior)+1):
            record = run(batch, False)
            if not record:
                break
            screened[batch] = record
        batch = max(screened) + 1
    else:
        batch = 2
    while result := run(batch, False):
        screened[batch] = result
        batch += 1
    def screen_rate(b):
        return screened[b]["audit"].get("screen_tokps") or screened[b]["tokps"]
    peak = max(screened, key=screen_rate)
    # Resolve close points using the observed variation of three consecutive
    # full-batch windows. A fixed percentage band ignores the stability of a
    # measurement and can treat many distinguishable rates as tied.
    def windows(b):
        timings = screened[b]["audit"]["screen_steady_ms"]
        n = len(timings)
        if n < 3:
            return [screen_rate(b)]
        return [1000*b / statistics.median(timings[i*n//3:(i+1)*n//3]) for i in range(3)]
    envelopes = {b: windows(b) for b in screened}
    floor = max(min(rates) for rates in envelopes.values())
    candidates = {b for b, rates in envelopes.items() if max(rates) >= floor}
    candidates.add(peak)
    for b in (peak-1, peak+1):
        if 1 < b < batch and b not in screened:
            screened[b] = run(b, False)
            if not screened[b]:
                raise RuntimeError(f"Unexpected capacity hole at B{b}")
    candidates.update({1, max(screened), peak-1, peak+1} & screened.keys())
    for path in args.output.glob(f"{args.context}-{args.arm}-b*-paired.log"):
        prior_batch = int(re.search(r"-b(\d+)-paired", path.name)[1])
        if prior_batch < batch and any(l.startswith("SWEEP ") for l in path.read_text().splitlines()):
            candidates.add(prior_batch)
    measured = {b: run(b, True) for b in sorted(candidates)}
    # The 616-token leg can exhaust memory even where 64 output tokens succeed.
    # Recheck the next smaller batch until the last long generation is resident.
    upper = min((b for b, record in measured.items() if not record), default=batch)
    while upper > 1:
        b = upper - 1
        if b not in measured:
            measured[b] = run(b, True)
        if measured[b]:
            break
        upper -= 1
    if not measured[1]:
        raise RuntimeError("No resident 616-token generation")
    if any(r for b, r in measured.items() if b >= upper):
        raise RuntimeError("Observed a nonmonotone capacity result. Recheck the conflicting points.")
    measured = {b: r for b, r in measured.items() if b < upper and r}
    def rate(b):
        return 1000 * b / measured[b]["decode_ms_paired"]
    while True:
        fastest = max(measured, key=rate)
        neighbors = ({fastest - 1, fastest + 1} & set(range(1, upper))) - measured.keys()
        if not neighbors:
            break
        for b in sorted(neighbors):
            record = run(b, True)
            if not record:
                raise RuntimeError(f"Unexpected capacity hole at B{b} below verified B{upper-1}")
            measured[b] = record
    # Older recorded pairs may contain only a single 64-token trial. Supplement
    # them and the best short-generation screening point with three hot trials.
    def e2e_rate(b):
        r = screened[b]
        return 64 * b / statistics.median(r.get("seconds_64") or r["seconds"])
    e2e_peak = max((b for b in screened if b < upper), key=e2e_rate)
    hot64 = {}
    supplements = {}
    for b in sorted(set(measured) | {e2e_peak}):
        if b in measured and len(measured[b]["seconds_64"]) >= 3:
            hot64[b] = measured[b]["seconds_64"]
        else:
            extra = run(b, False, True)
            tag = "e2e"
            if not extra and args.arm == "bf16":
                log = args.output / f"{args.context}-{args.arm}-b{b}-e2e.log"
                first = log.with_suffix(".first-failure.log")
                if not first.is_file():
                    log.rename(first)
                    extra = run(b, False, True)
                if not extra:
                    # This batch completed full paired runs. Keep their timings and fit
                    # the supplementary prefill using exactly the long leg's KV budget.
                    blocks = b * ((measured[1]["S"] + 15) // 16)
                    tag = f"e2e-blocks{blocks}"
                    extra = run(b, False, True, e2e_blocks=blocks)
            if not extra:
                raise RuntimeError(f"Could not repeat hot 64-token generation at B{b}; see {args.output}")
            hot64[b] = extra["seconds"]
            supplements[b] = dict(tag=tag, blocks=extra["num_gpu_blocks"], needed_blocks=extra["need_blocks"])
    result = dict(arm=args.arm, context=args.context, visible=env.get("HIP_VISIBLE_DEVICES"),
                  image=env.get("DEEPINFER_IMAGE_ID"), max_resident=upper-1, first_excluded=upper,
                  survey=str(args.survey) if args.survey else None, max_resident_64_outputs=batch-1,
                  screen_window_tokps=envelopes, paired=measured, screening=screened, hot_seconds_64=hot64,
                  hot_supplements=supplements)
    path = args.output / f"{args.context}-{args.arm}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
