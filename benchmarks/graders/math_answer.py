"""MATH-500 answer extracting and normalization.

Derived from Qwen2.5-Math's ``evaluation/parser.py`` (github.com/QwenLM/Qwen2.5-Math, MIT licence),
itself adapted from ToRA (github.com/microsoft/ToRA) and math-evaluation-harness
(github.com/ZubinGou/math-evaluation-harness), both MIT.

Differences from the upstream signatures:

  - ``extract_answer`` has no ``data_name`` parameter and does not call ``strip_string`` on its
    result. Callers must call ``strip_string`` themselves.
  - ``strip_string`` has no ``skip_unit`` parameter. Unit words are always stripped.

``math_eq.py`` wraps ``strip_string`` and resets ``latex2sympy2``'s parser state around each comparison.
"""
from __future__ import annotations

import re

from word2number import w2n

# Units mainly from MathQA-style word problems; stripped from a normalized answer when they appear as
# a whole word (matched between non-alphanumeric boundaries) so "3 miles" and "3" compare equal.
_UNIT_TEXTS = [
    "east", "degree", "mph", "kmph", "ft", "m sqaure", " m east", "sq m", "deg", "mile", "q .",
    "monkey", "prime", "ratio", "profit of rs", "rd", "o", "gm", "p . m", "lb", "tile", "per", "dm",
    "lt", "gain", "ab", "way", "west", "a .", "b .", "c .", "d .", "e .", "f .", "g .", "h .", "t", "a",
    "h", "no change", "men", "soldier", "pie", "bc", "excess", "st", "inches", "noon", "percent", "by",
    "gal", "kmh", "c", "acre", "rise", "a . m", "th", "\u03c0 r 2", "sq", "mark", "l", "toy", "coin",
    "sq . m", "gallon", "\u00b0 f", "profit", "minw", "yr", "women", "feet", "am", "pm", "hr", "cu cm",
    "square", "are", "rupee", "rounds", "cubic", "cc", "mtr", "s", "ohm", "number", "kmph", "day",
    "hour", "minute", "min", "second", "man", "woman", "sec", "cube", "mt", "sq inch", "mp", "hectare",
    "more", "sec", "unit", "cu . m", "cm 2", "rs .", "rs", "kg", "g", "month", "km", "m", "cm", "mm",
    "apple", "liter", "loss", "yard", "pure", "year", "increase", "decrease", "d", "less", "Surface",
    "litre", "pi sq m", "s .", "metre", "meter", "inch",
]
_UNIT_TEXTS = _UNIT_TEXTS + [t + "s" for t in _UNIT_TEXTS]

_MONTHS_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.IGNORECASE,
)


def _fix_fracs(string: str) -> str:
    """``\\frac1b`` / ``\\frac12`` -> ``\\frac{1}{b}`` / ``\\frac{1}{2}``; also ``\\frac1{72}``."""
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
                continue
            if len(substr) < 2:
                return string
            a, b = substr[0], substr[1]
            if b != "{":
                post = substr[2:] if len(substr) > 2 else ""
                new_str += "{" + a + "}{" + b + "}" + post
            else:
                post = substr[2:] if len(substr) > 2 else ""
                new_str += "{" + a + "}" + b + post
    return new_str


def _fix_a_slash_b(string: str) -> str:
    """``a/b`` -> ``\\frac{a}{b}`` for simple integer (or ``sqrt``-containing) numerator/denominator."""
    parts = string.split("/")
    if len(parts) != 2:
        return string
    a, b = parts
    try:
        a_val = a if "sqrt" in a else int(a)
        b_val = b if "sqrt" in b else int(b)
        if string != f"{a_val}/{b_val}":
            return string
        return "\\frac{" + str(a_val) + "}{" + str(b_val) + "}"
    except (ValueError, TypeError):
        return string


def _fix_sqrt(string: str) -> str:
    return re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)


def _convert_word_number(text: str) -> str:
    try:
        return str(w2n.word_to_num(text))
    except Exception:
        return text


def strip_string(string) -> str:
    """Normalize a boxed MATH answer so that equivalent forms (fractions, decimals, units, degrees,
    ``\\text{}`` wrappers, matrix environments, word numbers) compare equal as plain strings."""
    string = str(string).strip()
    string = string.replace("\n", "")
    string = string.rstrip(".")
    string = string.replace("\\!", "")

    string = re.sub(r"\\begin\{array\}\{.*?\}", r"\\begin{pmatrix}", string)
    string = re.sub(r"\\end\{array\}", r"\\end{pmatrix}", string)
    string = string.replace("bmatrix", "pmatrix")

    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\neq", "\\ne").replace("\\leq", "\\le").replace("\\geq", "\\ge")

    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("\\{", "{").replace("\\}", "}")

    # Trailing "\text{unit}" (e.g. "3\text{ miles}") is dropped outright.
    stripped = re.sub(r"\\text{.*?}$", "", string).strip()
    if stripped != "" and stripped != string:
        string = stripped

    for unit in _UNIT_TEXTS:
        candidate = re.sub(r"(^|\W)" + re.escape(unit) + r"($|\W)", r"\1\2", string)
        if candidate != "":
            string = candidate

    string = string.replace("^{\\circ}", "").replace("^\\circ", "")

    string = string.replace("\\$", "").replace("$", "")
    string = string.replace("\\(", "").replace("\\)", "")

    string = _convert_word_number(string)

    string = re.sub(r"\\text\{(.*?)\}", r"\1", string)
    for key in ("x=", "y=", "z=", "x\\in", "y\\in", "z\\in", "x\\to", "y\\to", "z\\to"):
        string = string.replace(key, "")
    string = string.replace("\\emptyset", "{}")
    string = string.replace("(-\\infty,\\infty)", "\\mathbb{R}")

    string = string.replace("\\%", "").replace("\\%", "").replace("%", "")
    string = _MONTHS_RE.sub("", string)

    # " 0." <-> " ." and "{0." <-> "{." (a bare leading "." reads as "0.").
    string = string.replace(" .", " 0.").replace("{.", "{0.")

    if (
        (string.startswith("{") and string.endswith("}") and string.isalnum())
        or (string.startswith("(") and string.endswith(")") and string.isalnum())
        or (string.startswith("[") and string.endswith("]") and string.isalnum())
    ):
        string = string[1:-1]

    string = string.replace("infinity", "\\infty")
    if "\\infty" not in string:
        string = string.replace("inf", "\\infty")
    string = string.replace("+\\inity", "\\infty")

    string = string.replace("and", "")
    string = string.replace("\\mathbf", "")
    string = re.sub(r"\\mbox{.*?}", "", string)

    if "j" in string and "i" not in string:
        string = string.replace("j", "i")

    # "a.000b" -> "ab" (trailing zeros after a decimal point, when not itself the whole number).
    string = re.sub(r"(\d+)\.0*([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0*$", r"\1", string)

    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # Drop a short "k = " / "q = " prefix.
    parts = string.split("=")
    if len(parts) == 2 and len(parts[0]) <= 2:
        string = parts[1]

    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    string = _fix_a_slash_b(string)
    return string


def extract_answer(pred_str: str, use_last_number: bool = True) -> str:
    """Return the content of the last ``\\boxed{...}`` in ``pred_str`` (balanced-brace aware), or the
    empty string if none. ``use_last_number`` is unused; it is kept so the signature matches upstream.
    Does not call :func:`strip_string`; callers normalize the result themselves."""
    del use_last_number
    pred_str = pred_str.replace("\u043a\u0438", "")
    pred = ""
    if "boxed" in pred_str:
        ans = pred_str.split("boxed")[-1]
        if len(ans) == 0:
            return ""
        if ans[0] == "{":
            stack = 1
            out = []
            for c in ans[1:]:
                if c == "{":
                    stack += 1
                    out.append(c)
                elif c == "}":
                    stack -= 1
                    if stack == 0:
                        break
                    out.append(c)
                else:
                    out.append(c)
            pred = "".join(out)
        else:
            pred = ans.split("$")[0].strip()

    pred = re.sub(r"\n\s*", "", pred)
    if pred != "" and pred[0] == ":":
        pred = pred[1:]
    if pred != "" and pred[-1] == ".":
        pred = pred[:-1]
    if pred != "" and pred[-1] == "/":
        pred = pred[:-1]
    return pred
