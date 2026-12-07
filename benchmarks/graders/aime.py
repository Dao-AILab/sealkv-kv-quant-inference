"""AIME-25/26: extract the last ``\\boxed{int}`` (or an ``Answer: <int>`` line) and grade integers.
AIME answers are always 000-999."""
from __future__ import annotations

import re

_BOXED_INT = re.compile(r"\\boxed\s*\{\s*(\d+)\s*\}")
_ANSWER_LINE = re.compile(r"(?i)Answer\s*:\s*\$?\\?boxed?\{?\s*([0-9]+)")


def extract_aime_answer(text: str | None) -> str | None:
    """Last ``\\boxed{int}`` in the response; if none, the last ``Answer: <int>`` line; else
    ``None`` (scored incorrect, never guessed)."""
    if not text:
        return None
    matches = _BOXED_INT.findall(text)
    if matches:
        return matches[-1]
    matches = _ANSWER_LINE.findall(text)
    return matches[-1] if matches else None


def grade_aime(extracted: str | None, target) -> int:
    """1 if the extracted integer equals the target (also int-normalized), else 0."""
    if extracted is None:
        return 0
    try:
        return 1 if int(extracted) == int(target) else 0
    except (ValueError, TypeError):
        return 1 if str(extracted) == str(target) else 0
