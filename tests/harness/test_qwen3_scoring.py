"""CPU checks for score.py: the scorer's mean/sd arithmetic, synthetic per-item records
scored into the expected cell, and dedup and incomplete-pass handling.
"""
from __future__ import annotations

import json
import os
import statistics

import pytest

from benchmarks.qwen3_tasks import score as st4

pytestmark = pytest.mark.cpu

def _write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def test_synthetic_gpqa_cell(tmp_path):
    results = tmp_path / "results"
    d = results / "gpqa" / "8B" / "bf16"
    _write_jsonl(d / "pass0_seed1.jsonl", [
        {"doc_id": 0, "correct": 1}, {"doc_id": 1, "correct": 0}, {"doc_id": 2, "correct": 1},
        {"doc_id": 3, "correct": 1},
    ])
    _write_jsonl(d / "pass1_seed2.jsonl", [
        {"doc_id": 1000, "correct": 0}, {"doc_id": 1001, "correct": 0}, {"doc_id": 1002, "correct": 1},
        {"doc_id": 1003, "correct": 1},
    ])
    cell = st4.score_cell(str(results), "gpqa", "8B", "bf16")
    assert cell["n"] == [4, 4]
    assert cell["accs"] == [75.0, 50.0]
    assert cell["mean"] == pytest.approx(62.5)
    assert cell["sd"] == pytest.approx(statistics.stdev([75.0, 50.0]))


def test_synthetic_niah_cell_uses_score_field(tmp_path):
    results = tmp_path / "results"
    d = results / "niah" / "4B" / "k4v4"
    _write_jsonl(d / "samples.jsonl", [
        {"doc_id": 0, "score": 1.0}, {"doc_id": 1, "score": 0.5}, {"doc_id": 2, "score": 0.0},
        {"doc_id": 3, "score": 1.0},
    ])
    cell = st4.score_cell(str(results), "niah", "4B", "k4v4")
    assert cell["n"] == [4]
    assert cell["accs"] == [pytest.approx(62.5)]
    assert cell["sd"] == 0.0  # a single pass has no spread


def test_dedup_by_doc_id_first_record_wins(tmp_path):
    results = tmp_path / "results"
    d = results / "gpqa" / "8B" / "bf16"
    # Same doc id appears twice in a pass (a resumed-and-rerun job); the FIRST record wins, so this
    # does not silently double-count or overwrite with a later, possibly-different answer.
    _write_jsonl(d / "pass0_seed1.jsonl", [
        {"doc_id": 0, "correct": 1}, {"doc_id": 0, "correct": 0}, {"doc_id": 1, "correct": 0},
    ])
    cell = st4.score_cell(str(results), "gpqa", "8B", "bf16")
    assert cell["n"] == [2]
    assert cell["accs"] == [50.0]


def test_missing_cell_returns_none(tmp_path):
    results = tmp_path / "results"
    os.makedirs(results, exist_ok=True)
    assert st4.score_cell(str(results), "gpqa", "8B", "bf16") is None


def test_math500_needs_math_eq_grader(tmp_path):
    """math500 cells are graded by extracted/target equivalence (needs latex2sympy2, listed in
    requirements/core.txt), not by an inline 'correct' field."""
    results = tmp_path / "results"
    d = results / "math500" / "8B" / "bf16"
    _write_jsonl(d / "pass0_seed1_s0.jsonl", [
        {"doc_id": 0, "extracted": "\\frac{1}{2}", "target": "0.5"},
        {"doc_id": 1, "extracted": "3", "target": "4"},
    ])
    cell = st4.score_cell(str(results), "math500", "8B", "bf16")
    assert cell["n"] == [2]
    assert cell["accs"] == [50.0]
