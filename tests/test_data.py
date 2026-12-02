"""Unit tests for data governance: banned synthetic dataset rejection and test-split gating."""

import pytest

from plan_pal.data import MathProblem, assert_allowed_dataset, load_final_test_splits


def test_banned_datasets_rejected():
    for bad in ["TinyGSM", "nvidia/OpenMathInstruct-2", "meta-math/MetaMathQA", "microsoft/orca-math-word-problems-200k"]:
        with pytest.raises(PermissionError):
            assert_allowed_dataset(bad)
    assert_allowed_dataset("openai/gsm8k")
    assert_allowed_dataset("apple/GSM-Symbolic")


def test_final_test_locked_by_default():
    with pytest.raises(PermissionError):
        load_final_test_splits(allow_test=False)


def test_math_problem_schema_excludes_rationale():
    p = MathProblem(
        uid="u1",
        dataset="openai/gsm8k",
        split="train_bootstrap",
        question="What is 2 + 3?",
        gold_answer_str="5",
        gold_answer=5.0,
    )
    d = p.to_dict()
    assert "rationale" not in d and "solution" not in d and "####" not in d["gold_answer_str"]
