"""Unit tests for numeric answer normalization, CoT/stdout extraction, and domain checks."""

from plan_pal.checker import (
    answers_match,
    check_domain_constraints,
    extract_answer_from_cot,
    extract_answer_from_stdout,
    extract_gold_answer,
    normalize_number,
)


def test_normalize_number_rejects_booleans_nonfinite_and_bad_commas():
    assert normalize_number(True) is None
    assert normalize_number(False) is None
    assert normalize_number("True") is None
    assert normalize_number("nan") is None
    assert normalize_number("inf") is None
    assert normalize_number(float("inf")) is None
    assert normalize_number(None) is None
    assert normalize_number("1,2") is None
    assert normalize_number("12,34") is None


def test_normalize_number_formats_including_leading_dot():
    assert answers_match(normalize_number("$1,234.50"), 1234.5)
    assert answers_match(normalize_number("20%"), 20.0)
    assert answers_match(normalize_number("3/4"), 0.75)
    assert answers_match(normalize_number(".5"), 0.5)
    assert answers_match(normalize_number("-.25"), -0.25)
    assert answers_match(normalize_number("-42."), -42.0)
    assert answers_match(normalize_number("1.5e3"), 1500.0)


def test_tight_large_integer_tolerance():
    assert answers_match(1_000_000.0, 1_000_000.0)
    assert not answers_match(1_000_100.0, 1_000_000.0)
    assert not answers_match(1_000_001.0, 1_000_000.0)


def test_extract_gold_answer():
    raw, val = extract_gold_answer("Step 1: 6*2=12\n#### 1,250")
    assert raw == "1,250"
    assert answers_match(val, 1250.0)


def test_extract_answer_from_cot_and_think_strip():
    txt = "<think>long internal trace with 9999</think>First 10 + 5 = 15. #### 15"
    assert answers_match(extract_answer_from_cot(txt), 15.0)
    # Unclosed <think> trace without #### or \boxed must NOT return intermediate numbers
    assert extract_answer_from_cot("<think>Step 1: 10 + 20 = 30, wait let me check 45") is None
    assert answers_match(extract_answer_from_cot("The final answer is $.50."), 0.5)
    assert answers_match(extract_answer_from_cot("Result: \\boxed{72}"), 72.0)


def test_extract_answer_from_stdout():
    assert answers_match(extract_answer_from_stdout("debug 10\n.75\n"), 0.75)
    assert extract_answer_from_stdout("True\n") is None
    assert extract_answer_from_stdout("") is None


def test_domain_constraints():
    ok, _ = check_domain_constraints(25.0, "How many apples does Alice have?")
    assert ok
    ok_neg, reason = check_domain_constraints(-5.0, "How many apples does Alice have?")
    assert not ok_neg and reason == "negative_for_nonnegative_question"
    ok_temp, _ = check_domain_constraints(-5.0, "What was the temperature drop?")
    assert ok_temp


def test_latex_frac_extraction():
    assert answers_match(extract_answer_from_cot("#### $\\frac{5}{4}$"), 1.25)
    assert answers_match(extract_answer_from_cot("#### \\dfrac{-3}{2}"), -1.5)
