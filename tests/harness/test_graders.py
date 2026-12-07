"""CPU checks for the six-task graders: GPQA letter extraction, AIME boxed-integer extraction,
MATH-500 equivalence and its order-independence, and the HumanEval sandbox.
"""
from __future__ import annotations

import pytest

from benchmarks.graders.aime import extract_aime_answer, grade_aime
from benchmarks.graders.gpqa import extract_gpqa_letter
from benchmarks.graders.humaneval_exec import extract_code, grade_humaneval
from benchmarks.graders.math_eq import math_equal

pytestmark = pytest.mark.cpu


# --------------------------------------------------------------------------------------------- GPQA
@pytest.mark.parametrize("text,expected", [
    ("Some reasoning about B first, then more.\n**Answer:** C", "C"),
    ("I think it's B, but actually the answer is (D).", "D"),
    ("Considering A and B... the answer is A.", "A"),
    ("Final: \\boxed{B}", "B"),
    ("Answer: $C$", "C"),
    ("This response trails off with no letter anywhere", None),
    ("", None),
    (None, None),
])
def test_gpqa_extract(text, expected):
    assert extract_gpqa_letter(text) == expected


def test_gpqa_extract_last_match_not_first():
    # Two lines both match the same pattern ("Answer: <letter>" at the start of a line); extraction
    # must return the LAST of them, not the first.
    text = "Maybe B? No wait, let me reconsider.\nAnswer: B\nAnswer: D"
    assert extract_gpqa_letter(text) == "D"


def test_gpqa_extract_later_pattern_overrides_earlier_looser_match():
    # Extraction returns the match that starts latest in the text, whichever pattern produced
    # it. A looser pattern must not beat a later, stricter match.
    text = "I initially thought the answer is A, but on reflection, \\boxed{B}."
    assert extract_gpqa_letter(text) == "B"

    # The reverse order also returns the later match, so the rule depends on text position,
    # not on the pattern.
    text2 = "\\boxed{B} -- wait, thinking again, the answer is C."
    assert extract_gpqa_letter(text2) == "C"


# --------------------------------------------------------------------------------------------- AIME
def test_aime_last_boxed_wins():
    text = "First I get \\boxed{12}, but revising, \\boxed{042}."
    assert extract_aime_answer(text) == "042"
    assert grade_aime("042", "42") == 1


def test_aime_answer_line_fallback():
    # The fallback pattern only fires for an "Answer:" line that names "boxed" (e.g. a response
    # that writes "Answer: \boxed{7}" without a \boxed{} environment). A bare "Answer: 7" does
    # not match and is treated as unextractable.
    text = "No \\boxed{} environment here.\nAnswer: boxed 7"
    assert extract_aime_answer(text) == "7"
    assert extract_aime_answer("No boxed environment here.\nAnswer: 7") is None


def test_aime_no_extraction_scores_incorrect():
    assert extract_aime_answer("nothing extractable") is None
    assert grade_aime(None, "5") == 0


# --------------------------------------------------------------------------------------------- MATH
@pytest.mark.parametrize("pred,gt", [
    ("\\frac{1}{2}", "0.5"),
    ("1/2", "\\frac{1}{2}"),
    ("(0, 1)", "(0,1)"),
    ("45^\\circ", "45"),
    ("3 \\text{ miles}", "3"),
    ("\\dfrac{3}{4}", "\\tfrac{3}{4}"),
])
def test_math_equal_pairs(pred, gt):
    assert math_equal(pred, gt) is True


def test_math_equal_rejects_different_values():
    assert math_equal("3", "4") is False


def test_math_equal_none_prediction():
    assert math_equal(None, "5") is False


def test_math_equal_order_independent():
    """latex2sympy2 keeps module-level parser state across calls; grading an unrelated batch in
    between two gradings of the same probe batch must not change the probe's results."""
    probe = [("\\frac{1}{2}", "0.5"), ("\\sqrt{4}", "2"), ("3", "3")]
    poison = [("\\frac{a}{b}", "\\frac{c}{d}"), ("x=5", "5")]

    fresh = [math_equal(p, g) for p, g in probe]
    for p, g in poison:
        math_equal(p, g)  # deliberately grade something else in between
    after_poison = [math_equal(p, g) for p, g in probe]
    assert after_poison == fresh


# ---------------------------------------------------------------------------------------- HumanEval
_CANONICAL_ADD = "def add(a, b):\n    return a + b\n"
_WRONG_ADD = "def add(a, b):\n    return a - b\n"
_TEST_ADD = (
    "def check(candidate):\n"
    "    assert candidate(2, 3) == 5\n"
    "    assert candidate(-1, 1) == 0\n"
)


def test_humaneval_canonical_solution_passes():
    assert grade_humaneval(_CANONICAL_ADD, _TEST_ADD, "add", timeout=15.0) is True


def test_humaneval_wrong_solution_fails():
    assert grade_humaneval(_WRONG_ADD, _TEST_ADD, "add", timeout=15.0) is False


def test_humaneval_extract_code_prefers_block_with_entry_point():
    response = (
        "Here's an unrelated snippet:\n```python\ndef helper():\n    pass\n```\n"
        "And the real answer:\n```python\n" + _CANONICAL_ADD + "```\n"
    )
    code = extract_code(response, "add")
    assert "def add" in code
