"""Numeric normalization, answer extraction (CoT & Python stdout), and domain checks.

Hardened per Phase 0 cross-harness audit:
- Supports leading-dot decimals (e.g. `.5`, `-.25`)
- Rejects malformed comma groups (`"1,2"` -> None) while parsing valid thousands (`"1,234.50"`)
- Tight relative tolerance (`rel_tol=1e-7, abs_tol=1e-4`) so large integers match exact integer values
- Consistent extraction rules across CoT and Python stdout
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Optional

# Matches valid comma-grouped numbers, plain numbers, leading-dot decimals, scientific notation, and simple fractions
_NUM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:/[+-]?\d+)?%?)"
)
_VALID_COMMA_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_HASH_ANS_PATTERN = re.compile(r"####\s*([^\n\r]+)")
_BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
_LATEX_FRAC_RE = re.compile(r"\\d?frac\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\{\s*([+-]?\d+(?:\.\d+)?)\s*\}")
_FINAL_ANS_PATTERN = re.compile(
    r"(?:the\s+final\s+answer\s+is|final\s+answer\s*[:=]|answer\s+is)\s*\$?\s*([^\n\r]+)",
    re.IGNORECASE,
)


def normalize_number(val: Any) -> Optional[float]:
    """Normalize a Python value or numeric string into a finite float.

    Explicitly rejects booleans, None, NaN, Inf, and malformed comma strings (e.g. '1,2').
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, (Decimal, Fraction)):
        f = float(val)
        return f if math.isfinite(f) else None
    if not isinstance(val, str):
        return None

    s = val.strip()
    if not s:
        return None
    if s.lower() in {"true", "false", "none", "nan", "inf", "-inf", "+inf", "null"}:
        return None

    if s.startswith("$"):
        s = s[1:].strip()
    elif s.startswith("-$") or s.startswith("+$"):
        s = s[0] + s[2:].strip()

    if s.endswith(".") and len(s) > 1 and s[-2].isdigit():
        s = s[:-1].strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    if s.endswith("$"):
        s = s[:-1].strip()

    if "," in s:
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                return None
            clean_parts: list[str] = []
            for pt in parts:
                pt_s = pt.strip()
                if "," in pt_s and not _VALID_COMMA_NUM_RE.match(pt_s):
                    return None
                clean_parts.append(pt_s.replace(",", ""))
            s = f"{clean_parts[0]}/{clean_parts[1]}"
        else:
            if not _VALID_COMMA_NUM_RE.match(s):
                return None
            s = s.replace(",", "")

    if "/" in s and not any(c.isalpha() for c in s):
        parts = s.split("/")
        if len(parts) == 2:
            try:
                num = Decimal(parts[0].strip())
                den = Decimal(parts[1].strip())
                if den == 0:
                    return None
                f = float(num / den)
                return f if math.isfinite(f) else None
            except (InvalidOperation, ValueError, ZeroDivisionError, OverflowError):
                return None

    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except (ValueError, OverflowError):
        return None


def _extract_from_fragment(fragment: str, take_first: bool = True) -> Optional[float]:
    fragment = _LATEX_FRAC_RE.sub(r"\1/\2", fragment)
    cand = normalize_number(fragment)
    if cand is not None:
        return cand
    toks = _NUM_PATTERN.findall(fragment)
    ordered = toks if take_first else list(reversed(toks))
    for tok in ordered:
        cand = normalize_number(tok)
        if cand is not None:
            return cand
    return None


def extract_gold_answer(gsm_answer_text: str) -> tuple[str, float]:
    """Extract ONLY the final numeric answer after '####' from GSM8K / GSM-Symbolic."""
    if not isinstance(gsm_answer_text, str):
        raise ValueError("Expected string answer field")
    m = _HASH_ANS_PATTERN.search(gsm_answer_text)
    if not m:
        raise ValueError(f"Missing '#### <answer>' marker in dataset record: {gsm_answer_text[-60:]!r}")
    raw_str = m.group(1).strip()
    val = _extract_from_fragment(raw_str, take_first=True)
    if val is None:
        raise ValueError(f"Could not parse numeric gold answer from: {raw_str!r}")
    return raw_str, val


def extract_answer_from_cot(text: str) -> Optional[float]:
    """Extract numeric prediction from CoT natural-language output."""
    if not text or not isinstance(text, str):
        return None
    # If Qwen3 thinking mode output is present:
    # - if `</think>` closed, parse strictly after `</think>`
    # - if `<think>` opened and hit max_tokens without closing `</think>`, try `####` or `\boxed` only
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        # Unfinished thinking trace: only accept explicit #### or \boxed answer, not random intermediate numbers
        m_hash = _HASH_ANS_PATTERN.search(text)
        if m_hash:
            return _extract_from_fragment(m_hash.group(1), take_first=True)
        boxed_unfinished = _BOXED_PATTERN.findall(text)
        if boxed_unfinished:
            return _extract_from_fragment(boxed_unfinished[-1], take_first=True)
        return None

    m = _HASH_ANS_PATTERN.search(text)
    if m:
        cand = _extract_from_fragment(m.group(1), take_first=True)
        if cand is not None:
            return cand

    boxed = _BOXED_PATTERN.findall(text)
    if boxed:
        cand = _extract_from_fragment(boxed[-1], take_first=True)
        if cand is not None:
            return cand

    m_final = list(_FINAL_ANS_PATTERN.finditer(text))
    if m_final:
        cand = _extract_from_fragment(m_final[-1].group(1), take_first=True)
        if cand is not None:
            return cand

    # Fallback: last valid number in response (Apple GSM-Symbolic standard heuristic)
    return _extract_from_fragment(text, take_first=False)


def extract_answer_from_stdout(stdout: str) -> Optional[float]:
    """Extract numeric answer printed by a Python program or function call."""
    if not stdout or not isinstance(stdout, str):
        return None
    lines = [ln.strip() for ln in stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    if last_line.lower() in {"true", "false", "none", "nan", "inf", "-inf", "+inf"}:
        return None
    return _extract_from_fragment(last_line, take_first=False)


def answers_match(
    pred: Optional[float],
    gold: Optional[float],
    rel_tol: float = 1e-7,
    abs_tol: float = 1e-4,
) -> bool:
    """Compare predicted and gold numeric answers with tight relative and absolute tolerance."""
    if pred is None or gold is None:
        return False
    if isinstance(pred, bool) or isinstance(gold, bool):
        return False
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return False
    return math.isclose(pred, gold, rel_tol=rel_tol, abs_tol=abs_tol)


_DISCRETE_COUNT_RE = re.compile(
    r"how many\s+(?:more\s+|fewer\s+|additional\s+|total\s+)?"
    r"(people|students|children|kids|friends|men|women|boys|girls|players|workers|customers|passengers|"
    r"books|apples|eggs|chairs|tables|cars|buses|trucks|shirts|jackets|dresses|shoes|hats|bags|boxes|"
    r"packs|tickets|cards|coins|marbles|balls|slices|cookies|cupcakes|muffins|pizzas|flowers|trees|"
    r"dogs|cats|birds|chickens|cows|sheep|horses|fish|rooms|floors|flights|pages|letters|emails|"
    r"games|matches|songs|movies|pictures|photos|toys|candies|chocolates|pencils|pens|notebooks)\b",
    re.IGNORECASE,
)


def check_domain_constraints(val: Optional[float], question: str = "") -> tuple[bool, str]:
    """Verify domain plausibility for Plan-PAL function-call execution before accepting."""
    if val is None:
        return False, "null_or_unparseable"
    if isinstance(val, bool):
        return False, "boolean_output"
    if not math.isfinite(val):
        return False, "non_finite"
    if abs(val) > 1e15:
        return False, "implausible_magnitude"
    q_low = question.lower()
    non_neg_cues = ("how many", "how old", "what percentage", "how much did", "how long")
    neg_allowed_cues = ("lose", "loss", "difference", "change", "temperature", "debt", "owe", "decrease", "drop")
    if val < -1e-9 and any(c in q_low for c in non_neg_cues) and not any(c in q_low for c in neg_allowed_cues):
        return False, "negative_for_nonnegative_question"
    if question and _DISCRETE_COUNT_RE.search(question):
        if abs(val - round(val)) > 1e-5:
            return False, "non_integer_for_discrete_count"
    return True, "ok"
