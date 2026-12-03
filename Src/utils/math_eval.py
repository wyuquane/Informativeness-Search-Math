"""Small helpers for evaluating free-response math predictions.

The search code in ``informative_search.py`` was written for MMLU-Pro, where
answers are single option letters.  These helpers only add answer extraction
and equivalence checking for AIME/MATH-style benchmarks; they do not touch the
search procedure itself.
"""
import re

try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
except Exception:  # math-verify is optional; a normalisation fallback is used
    _mv_parse = None
    _mv_verify = None

try:
    from sympy import simplify, N
    from sympy.parsing.latex import parse_latex as _sympy_parse_latex
except Exception:
    _sympy_parse_latex = None


def extract_answer(text: str) -> str:
    """Return the final answer string from a generated rationale."""
    if text is None:
        return ""
    text = str(text)

    # Prefer the explicitly requested final line.  Use the last occurrence so
    # that a repeated / corrected final line wins.
    if "so the answer is" in text.lower():
        idx = text.lower().rfind("so the answer is")
        ans = text[idx + len("so the answer is"):]
        ans = ans.lstrip(":").strip()
        for stop in ("\n", "<|eot_id|>", "<|end_of_text|>"):
            ans = ans.split(stop)[0]
        if ans:
            return _strip_boxed_and_period(ans)

    # Reasoning models often ignore the requested final line and end with
    # \boxed{...}; fall back to the last boxed expression, then to the last
    # non-empty line.
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxed:
        return _strip_boxed_and_period(boxed[-1])

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    ans = lines[-1] if lines else text.strip()
    return _strip_boxed_and_period(ans)


def _strip_boxed_and_period(ans: str) -> str:
    ans = ans.strip()
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    if boxed:
        ans = boxed[-1]
    ans = ans.strip()
    if ans.endswith("."):
        ans = ans[:-1].strip()
    return ans


def _normalise(s: str) -> str:
    s = str(s).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace(" ", "").replace("\n", "")
    s = s.rstrip(".")
    return s.lower()


def _numeric_equal(a: str, b: str) -> bool:
    try:
        a = float(_normalise(a).replace(",", ""))
        b = float(_normalise(b).replace(",", ""))
        return abs(a - b) <= 1e-8 * max(1.0, abs(a), abs(b))
    except Exception:
        return False


def _sympy_equal(a: str, b: str) -> bool:
    if _sympy_parse_latex is None:
        return False
    try:
        aa = a.replace("\\left", "").replace("\\right", "")
        bb = b.replace("\\left", "").replace("\\right", "")
        if "=" in aa and "=" not in bb:
            aa = aa.split("=")[-1]
        pa = _sympy_parse_latex(aa)
        pb = _sympy_parse_latex(bb)
        if simplify(pa - pb) == 0:
            return True
        return abs(complex(N(pa - pb))) <= 1e-8
    except Exception:
        return False


def is_correct(pred: str, ref: str, answer_type: str = "math") -> bool:
    """Check a predicted answer against the reference answer.

    ``answer_type`` is ``"integer"`` for AIME and ``"math"`` for MATH-500.
    """
    pred = (pred or "").strip()
    ref = (ref or "").strip()
    if not pred:
        return False

    if answer_type == "integer":
        a = re.findall(r"-?\d+", pred.replace(",", ""))
        b = re.findall(r"-?\d+", ref.replace(",", ""))
        if not a or not b:
            return False
        return int(a[-1]) == int(b[-1])

    if _normalise(pred) == _normalise(ref):
        return True
    if _numeric_equal(pred, ref):
        return True

    if _mv_parse is not None:
        try:
            gold = _mv_parse("$" + ref + "$")
            cand = _mv_parse("$" + pred + "$")
            if len(gold) > 0 and len(cand) > 0 and _mv_verify(gold, cand):
                return True
        except Exception:
            pass

    if _sympy_equal(pred, ref):
        return True

    return False
