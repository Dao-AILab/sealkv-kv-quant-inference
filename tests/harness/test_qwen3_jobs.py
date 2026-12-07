"""CPU checks for make_jobs.py: job counts and shards match the evaluation protocol.
"""
from __future__ import annotations

import pytest

from benchmarks.qwen3_tasks.make_jobs import ARMS, MODELS, NUM_ITEMS, PASSES, TASKS, build_jobs

pytestmark = pytest.mark.cpu


def test_default_counts_per_task():
    assert PASSES == {"aime25": 8, "aime26": 8, "gpqa": 4, "math500": 4, "humaneval": 4, "niah": 1}
    assert NUM_ITEMS == {"aime25": 30, "aime26": 30, "gpqa": 198, "math500": 500, "humaneval": 164,
                        "niah": 100}


def test_job_counts_one_model_one_arm():
    jobs = build_jobs(["8B"], ["bf16"], TASKS)
    by_task = {}
    for j in jobs:
        by_task.setdefault(j["task"], []).append(j)

    assert len(by_task["aime25"]) == 8       # one job per pass, all 30 items per job
    assert all(j["num_items"] == 30 for j in by_task["aime25"])
    assert len(by_task["gpqa"]) == 4
    assert all(j["num_items"] == 198 for j in by_task["gpqa"])
    assert len(by_task["math500"]) == 4 * 5  # one job per (pass, shard) of 100 items
    assert all(j["shard_hi"] - j["shard_lo"] == 100 for j in by_task["math500"])
    assert len(by_task["humaneval"]) == 4
    assert all(j["num_tasks"] == 164 for j in by_task["humaneval"])
    assert len(by_task["niah"]) == 1
    assert by_task["niah"][0]["num_samples"] == 100


def test_math500_shards_cover_all_500_with_no_overlap():
    jobs = build_jobs(["8B"], ["bf16"], ["math500"])
    by_pass: dict[int, list[tuple[int, int]]] = {}
    for j in jobs:
        by_pass.setdefault(j["pass"], []).append((j["shard_lo"], j["shard_hi"]))
    assert set(by_pass) == set(range(4))
    for spans in by_pass.values():
        spans = sorted(spans)
        assert spans[0][0] == 0
        assert spans[-1][1] == 500
        for (lo0, hi0), (lo1, hi1) in zip(spans, spans[1:]):
            assert hi0 == lo1  # contiguous, no gap or overlap


def test_full_campaign_job_count():
    jobs = build_jobs(MODELS, ARMS, TASKS)
    # models x arms x jobs per (model, arm), summed over tasks
    per_model_arm = 8 + 8 + 4 + 20 + 4 + 1
    assert len(jobs) == len(MODELS) * len(ARMS) * per_model_arm


def test_unknown_arm_raises():
    with pytest.raises(ValueError):
        build_jobs(["8B"], ["not-a-real-arm"], ["aime25"])
