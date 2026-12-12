"""Write a per-shape CSV from the paired single-card Radeon qualification JSONL."""
import argparse
import csv
import json
from pathlib import Path


def records(paths):
    for path in paths:
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def key(row):
    return row["arm"], row["input_tokens"], row["batch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", nargs="+", type=Path)
    parser.add_argument("--memory", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    quality = {}
    startup = {}
    shapes = list(records(args.measurements))
    if len({(r["model"], r["tp"], r["graphs"]) for r in shapes}) != 1:
        parser.error("all input files must describe the same model and execution mode")
    for r in shapes:
        if r["event"] == "generation":
            if key(r) in runs:
                parser.error(f"duplicate measurement {key(r)}")
            runs[key(r)] = r
        elif r["event"] == "quality":
            quality[r["arm"], r["input_tokens"]] = r
        elif r["event"] == "startup":
            startup[r["arm"]] = r["seconds"]
    memory = {key(r): r for r in records(args.memory) if r["event"] == "memory"}
    rows = []
    for (arm, length, batch), r in runs.items():
        baseline = runs["bf16", length, batch]
        sequence = r["generated_ids"]
        ref_ids = baseline["generated_ids"]
        assert len(sequence) == len(ref_ids) == batch
        n = r["output_tokens"]
        assert all(len(t) == n for t in sequence + ref_ids)
        agreement = sum(sum(x == y for x, y in zip(a, b)) for a, b in zip(sequence, ref_ids)) / (batch * n)
        m = memory.get(key(r), r)
        assert (m["model"], m["tp"], m["graphs"], m["output_tokens"]) == (r["model"], r["tp"], r["graphs"], n)
        vram = m["ranks"][0].get("resident_peak_by_pci", {})
        pci = max(vram, key=vram.get) if vram else ""
        store = r["store"] or {}
        kl = quality.get((arm, length), {})
        rows.append(dict(arm=arm, prompt_tokens=length, batch=batch, output_tokens_per_request=n,
                         startup_s=startup[arm], shape_warmup_s=r["warm_s"], ttft_p50_ms=r["ttft_p50_ms"],
                         tpot_p50_ms=r["tpot_p50_ms"], tpot_p95_ms=r["tpot_p95_ms"],
                         output_tokens_s=r["output_tokens_s"], throughput_vs_bf16=r["output_tokens_s"] / baseline["output_tokens_s"],
                         torch_peak_allocated_bytes=r["peak_allocated_bytes"], torch_peak_reserved_bytes=r["peak_reserved_bytes"],
                         sampled_process_resident_bytes=vram.get(pci, ""), resident_measurement_pci=pci,
                         mid_bytes_per_token_head=store.get("mid_bytes_per_token_head", 512),
                         sealkv_pool_bytes=store.get("pool_tensors_bytes", ""), workspace_bytes=store.get("scratch_bytes", ""),
                         greedy_token_agreement=agreement, paired_single_request_kl=kl.get("kl_mean", 0 if arm == "bf16" else "")))
    if not rows:
        parser.error("no generation records")
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
