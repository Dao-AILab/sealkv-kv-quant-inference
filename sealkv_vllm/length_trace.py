"""Optional vLLM 0.16 host-side length snapshots for the capacity replay tool."""
import json
import os


def record_lengths(prefix, batch, scheduled):
    """Record scheduled context sizes after _update_states has reordered the batch.

    Each worker appends to its own file. Keep prompts, token IDs and request
    identifiers out of the trace. No device tensors or graph callbacks are needed.
    """
    if not scheduled:
        return
    lengths = [int(batch.num_computed_tokens_cpu[batch.req_id_to_index[rid]]) + int(count)
               for rid, count in scheduled.items()]
    with open(f"{prefix}.{os.getpid()}.jsonl", "a", encoding="utf-8") as out:
        out.write(json.dumps(lengths, separators=(",", ":")) + "\n")
