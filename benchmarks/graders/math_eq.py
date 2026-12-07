"""MATH-500 equivalence grading that does not depend on grading order.

``latex2sympy2`` keeps module-level state (a variance/assignment table, ``frac_type``, ``is_real``)
across calls. Parsing one answer can therefore change how a later, unrelated answer parses, so the
order of grading can change the score. ``math_equal`` resets that state before and after every
comparison.
"""
from __future__ import annotations

from .math_answer import extract_answer, strip_string


def _reset_latex2sympy2_state() -> None:
    try:
        import latex2sympy2 as l2s
    except ImportError:
        return
    if hasattr(l2s, "set_variances"):
        l2s.set_variances({})
    if hasattr(l2s, "VARIABLE_VALUES"):
        l2s.VARIABLE_VALUES = {}
    if hasattr(l2s, "frac_type"):
        l2s.frac_type = r"\frac"
    if hasattr(l2s, "is_real"):
        l2s.is_real = None


def math_equal(pred, gt) -> bool:
    """True if the (already-extracted, un-normalized) prediction and the gold answer are
    equivalent after :func:`strip_string` normalization, or, failing a literal match, after
    parsing both with ``latex2sympy2`` and comparing numerically to 1e-5."""
    if pred is None:
        return False
    _reset_latex2sympy2_state()
    try:
        p, g = strip_string(pred), strip_string(gt)
        if p == g:
            return True
        try:
            from latex2sympy2 import latex2sympy
            from sympy import N as sym_n

            return bool(abs(sym_n(latex2sympy(p)) - sym_n(latex2sympy(g))) <= 1e-5)
        except Exception:
            return False
    finally:
        _reset_latex2sympy2_state()


__all__ = ["math_equal", "extract_answer", "strip_string"]
