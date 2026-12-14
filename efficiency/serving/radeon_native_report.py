"""Summarize resident 104/616 pairs and 64-token end-to-end runs with same-board BF16 denominators."""
import argparse
import json
from pathlib import Path
import re
import statistics

from efficiency.serving.radeon_native_matrix import mlp_fault_at_zero_free_memory


def samples(values):
    return dict(median=statistics.median(values), low=min(values), high=max(values), samples=values)


def ratio(quant, base):
    return dict(median=quant["median"] / base["median"], low=quant["low"] / base["high"],
                high=quant["high"] / base["low"])


def arm_record(path):
    d = json.loads(path.read_text())
    batches = {}
    for key, row in d["paired"].items():
        b = int(key)
        pairs = [(long-short) * 1000 / row["gen"] for short,long in zip(row["t_base_s"],row["t_long_s"])]
        assert len(pairs) >= 3 and min(pairs) > 0 and row["N"] == b
        audit = row["audit"]
        assert audit["max_active"] == b and audit["full_steps"] > 0 and audit["preemptions"] == 0
        if d["arm"] != "bf16" and b > 1:
            assert len(set(audit["live_slots"])) == b
        e2e = d.get("hot_seconds_64", {}).get(key, row["seconds_64"])
        assert len(e2e) >= 3, f"Need hot 64-token repeats for {path.name} B{b}"
        log = path.with_name(f"{path.stem}-b{b}-paired.log").read_text(errors="replace")
        budget = re.search(r"Available KV cache memory: ([-.\d]+) GiB", log)
        capture = re.search(r"Graph capturing finished in .*?took ([.\d]+) GiB", log)
        memory = row
        mem_workload = "104/616 outputs"
        extra = d.get("hot_supplements", {}).get(key, {})
        if row.get("peak_allocated_bytes") is None:
            supplement = path.with_name(f"{path.stem}-b{b}-{extra.get('tag', 'e2e')}.log")
            if supplement.exists():
                memory = next(json.loads(l[9:]) for l in supplement.read_text().splitlines() if l.startswith("CAPACITY "))
                mem_workload = "64 outputs"
        if d["arm"] == "bf16":
            kv_layout_bytes = row["num_gpu_blocks"] * 16 * 36 * 8 * 128 * 2 * 2
        else:
            middle = audit.get("pool_capacity") or memory.get("audit", {}).get("pool_capacity")
            per_head = {"k4v4": 141, "k4v2": 109, "k2v2": 77}[d["arm"]]
            kv_layout_bytes = (b+1)*36*8*(384*128*2*2 + middle*per_head) if middle is not None else None
        batches[key] = dict(batch=b, prompt=row["prompt"], final_context=row["S"],
                            paired_ms=pairs, decode_tokps=samples([b*1000/t for t in pairs]),
                            tokps_from_median_leg_durations=row["tokps"],
                            hot_e2e64_tokps=samples([64*b/t for t in e2e]), hot_seconds_64=e2e,
                            hot_supplement=extra or None,
                            full_steps=audit["full_steps"], live_slots=audit.get("live_slots"),
                            available_kv_gib=float(budget[1]) if budget else None,
                            reported_graph_gib=float(capture[1]) if capture else None,
                            peak_allocated_bytes=memory.get("peak_allocated_bytes"),
                            peak_reserved_bytes=memory.get("peak_reserved_bytes"), memory_workload=mem_workload,
                            blocks=row["num_gpu_blocks"], mem_frac=row["mem_frac"],
                            bf16_blocks_override=row.get("bf16_blocks_override"), kv_layout_bytes=kv_layout_bytes)
    peak = max(batches, key=lambda k:batches[k]["decode_tokps"]["median"])
    leg_peak = max(batches, key=lambda k: batches[k]["tokps_from_median_leg_durations"])
    excluded = d["first_excluded"]
    paths = [path.with_name(f"{path.stem}-b{excluded}-{suffix}.log") for suffix in ("paired","screen")]
    reason = next((line.strip() for file in paths if file.exists() for line in reversed(file.read_text().splitlines())
                   if any(x in line for x in ("RuntimeError: RESIDENCY_LIMIT","torch.OutOfMemoryError:",
                                              "ValueError: No", "larger than the available KV cache memory"))), None)
    if reason is None:
        for file in paths:
            first = file.with_suffix(".first-mlp-fault.log")
            if file.exists() and first.exists():
                kernel = mlp_fault_at_zero_free_memory(file.read_text(errors="replace"))
                if kernel and kernel == mlp_fault_at_zero_free_memory(first.read_text(errors="replace")):
                    reason = f"Repeated HSA_STATUS_ERROR_MEMORY_FAULT in {kernel} with allocator free=0"
                    break
    if reason is None:
        raise ValueError(f"Missing exclusion diagnostic for {path.name} B{excluded}")
    hot = {b: samples([int(b)*64/t for t in times]) for b,times in d["hot_seconds_64"].items()}
    best_e2e = max(hot, key=lambda b: hot[b]["median"])
    return dict(arm=d["arm"], context=d["context"], visible=d["visible"], image=d["image"],
                peak_batch=int(peak), max_resident=d["max_resident"], first_excluded=excluded,
                median_leg_peak_batch=int(leg_peak),
                capacity_reason=reason, batches=batches, hot_e2e64_by_batch=hot, e2e_peak_batch=int(best_e2e))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    contexts = {}
    for path in args.inputs:
        arm = arm_record(path)
        contexts.setdefault(arm["context"], {})[arm["arm"]] = arm
    for arms in contexts.values():
        base = arms["bf16"]
        assert len({(r["visible"],r["image"]) for r in arms.values()}) == 1
        bf = base["batches"]
        for record in arms.values():
            rows = record["batches"]
            peak, bf_peak = rows[str(record["peak_batch"])], bf[str(base["peak_batch"])]
            for row in rows.values():
                assert row["prompt"] == bf["1"]["prompt"] and row["final_context"] == bf["1"]["final_context"]
            record["ratios"] = dict(
                same_batch_decode={b:ratio(rows[b]["decode_tokps"], bf[b]["decode_tokps"]) for b in rows if b in bf},
                peak_decode=ratio(peak["decode_tokps"], bf_peak["decode_tokps"]),
                median_leg_b1=rows["1"]["tokps_from_median_leg_durations"] / bf["1"]["tokps_from_median_leg_durations"],
                median_leg_peak=rows[str(record["median_leg_peak_batch"])]["tokps_from_median_leg_durations"] /
                                bf[str(base["median_leg_peak_batch"])]["tokps_from_median_leg_durations"],
                peak_e2e64=ratio(record["hot_e2e64_by_batch"][str(record["e2e_peak_batch"])],
                                 base["hot_e2e64_by_batch"][str(base["e2e_peak_batch"])]),
                same_batch_e2e64={b:ratio(rows[b]["hot_e2e64_tokps"], bf[b]["hot_e2e64_tokps"]) for b in rows if b in bf},
                e2e64_at_decode_peaks=ratio(peak["hot_e2e64_tokps"], bf_peak["hot_e2e64_tokps"]))
    args.output.write_text(json.dumps(contexts, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
