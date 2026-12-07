"""GPQA-Diamond: multiple-choice prompt template and answer-letter extraction.

The prompt template is OpenAI's simple-evals GPQA template (github.com/openai/simple-evals, MIT
licence). Two rules suit Qwen3, which writes a long thinking trace before its final answer line:

1. Every pattern is tried on the whole response, and the letter whose match starts latest wins. A
   stricter final commitment (e.g. a closing ``\\boxed{}``) therefore beats an earlier loose mention.
2. If nothing matches, extraction returns ``None`` and the answer scores as incorrect. It never falls
   back to the first character, which would score degenerate output as a guess.
"""
from __future__ import annotations

import re

QUERY_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. "
    "Think step by step before answering.\n\n"
    "{Question}\n\n"
    "A) {A}\n"
    "B) {B}\n"
    "C) {C}\n"
    "D) {D}"
)

# Patterns, strictest first. The order does not decide the result; see `extract_gpqa_letter`.
_PATTERNS = [
    re.compile(r'(?ix)(?:\*{1,2}|_{1,2})Answer[s]?\s*[:\-–]?(?:\*{1,2}|_{1,2})\s*([ABCD])\b'),
    re.compile(r'(?im)^\s*(?:\*{1,2}|_{1,2})?Answer:?(?:\*{1,2}|_{1,2})?\s*:?\s*(?:\*{1,2}|_{1,2})?([ABCD])(?:\*{1,2}|_{1,2})?\s*'),
    re.compile(r'(?ix)\bAnswer[s]?\b\s*[:\-–]?\s*\(\s*([ABCD])\s*\)'),
    re.compile(r'(?ix)\bAnswer[s]?\b\s*[:\-–]?\s*\$?([ABCD])\b'),
    re.compile(r'(?ix)\bthe\s+(?:correct\s+)?answer\s+is\s*:?\s*(?:option\s+)?\$?\(?([ABCD])\b'),
    re.compile(r'(?ix)\b(?:Option|Choice)\b\s*[:\-–]?\s*([ABCD])\b'),
    re.compile(r'(?x)\\boxed\{[^}]*?([ABCD])[^}]*\}'),
    re.compile(r'(?x)\\textbf\{[^}]*?([ABCD])[^}]*\}'),
]


def extract_gpqa_letter(text: str | None) -> str | None:
    """Return the final ``A``/``B``/``C``/``D`` the response commits to, or ``None`` if no pattern
    matches. The match that starts latest in the text wins, across all patterns."""
    if not text:
        return None
    best_start = -1
    best_letter = None
    for pat in _PATTERNS:
        for m in pat.finditer(text):
            letter = m.group(1).upper()
            if letter not in "ABCD":
                continue
            if m.start() > best_start:
                best_start = m.start()
                best_letter = letter
    return best_letter


def build_prompt(question: str, choices_abcd: tuple[str, str, str, str]) -> str:
    """Fill the simple-evals template. ``choices_abcd`` is already permuted into the A/B/C/D order
    the caller wants (the worker does the permutation; see ``workers/gpqa.py``)."""
    a, b, c, d = choices_abcd
    return QUERY_TEMPLATE.format(Question=question, A=a, B=b, C=c, D=d)
