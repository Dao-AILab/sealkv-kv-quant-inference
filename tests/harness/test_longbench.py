"""CPU checks for the LongBench harness: the official metrics and the prompt truncation logic."""
from __future__ import annotations

import json
import os

import pytest

from benchmarks.longbench import arms as arms_mod
from benchmarks.longbench.vendor.metrics import qa_f1_score

pytestmark = pytest.mark.cpu

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


# ============================================================================= official metrics
def test_qa_f1_score_normalisation():
    """qa_f1_score (vendored from the official LongBench metrics) lower-cases, drops
    articles and punctuation, and normalises whitespace before token-level F1."""
    assert qa_f1_score("The Grand Coulee Dam", "grand coulee dam") == pytest.approx(1.0)
    assert qa_f1_score("Paris, France.", "Paris France") == pytest.approx(1.0)
    assert qa_f1_score("completely unrelated text", "Grand Coulee Dam") == pytest.approx(0.0)


def test_triviaqa_first_line_convention():
    """TriviaQA (and the other FIRST_LINE_TASKS) score only the first line of a prediction, as
    the official scorer does."""
    from benchmarks.longbench.score import sample_score

    assert "triviaqa" in arms_mod.FIRST_LINE_TASKS
    rec = {"pred": "Grand Coulee Dam\n\n(explanation the model kept generating after the answer)",
          "answers": ["Grand Coulee Dam"], "all_classes": []}
    assert sample_score("triviaqa", rec) == pytest.approx(1.0)


# ============================================================================= build_prompts truncation
class _FakeTokenizer:
    """A minimal stand-in for a HF tokenizer: one token per character (so lengths are predictable and
    no network or model download is needed), with a trivial chat template."""

    def __call__(self, text, truncation=False):
        class _Enc:
            input_ids = list(text)
        return _Enc()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<chat>" + messages[0]["content"] + "</chat>"


def test_build_prompts_truncates_in_the_middle(tmp_path):
    from benchmarks.longbench.build_prompts import build_task

    max_length = 20
    long_text = "".join(f"{i:02d}" for i in range(30))  # 60 "tokens" (chars), well past max_length
    row = {"_id": "x1", "answers": ["a"], "all_classes": [], "length": 1, "context": long_text}
    data_path = tmp_path / "task.jsonl"
    data_path.write_text(json.dumps(row) + "\n")

    rows = build_task(_FakeTokenizer(), "triviaqa", str(data_path), "{context}", max_gen=8, max_length=max_length)
    assert len(rows) == 1
    r = rows[0]
    assert r["truncated"] is True
    half = max_length // 2
    assert r["prompt"] == long_text[:half] + long_text[-half:]
    assert r["chat"] is False  # triviaqa is a NO_CHAT_TASKS task
    assert r["orig_tokens"] == len(long_text)


def test_build_prompts_keeps_short_prompts_untouched(tmp_path):
    from benchmarks.longbench.build_prompts import build_task

    row = {"_id": "x2", "answers": ["a"], "all_classes": [], "length": 1, "context": "short"}
    data_path = tmp_path / "task.jsonl"
    data_path.write_text(json.dumps(row) + "\n")
    rows = build_task(_FakeTokenizer(), "qasper", str(data_path), "{context}", max_gen=8, max_length=31500)
    assert rows[0]["truncated"] is False
    assert rows[0]["chat"] is True                    # qasper goes through the chat template
    assert rows[0]["prompt"] == "<chat>short</chat>"
