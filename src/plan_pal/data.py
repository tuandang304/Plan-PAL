"""Strict zero-CoT-leakage dataset loaders and split protocol verification.

Enforces Hard Constraints 1 & 2 and Playbook Stage 2 / Stage 5:
- Rejects any LLM-distilled datasets (TinyGSM, OpenMathInstruct, MetaMath, etc.)
- Strips ALL written CoT solutions immediately upon loading GSM8K / GSM-Symbolic;
  only `(uid, question, gold_answer_str, gold_answer)` and template/instance metadata survive.
- Verifies exact published split counts on load (GSM8K train=7473, test=1319;
  GSM-Symbolic main=5000, p1=5000, p2=2500).
- Locks test splits behind `allow_test=True` so Phases 0-4 never touch held-out test evaluations.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from datasets import load_dataset

from plan_pal.checker import extract_gold_answer

BANNED_DATASET_SUBSTRINGS = (
    "tinygsm",
    "openmathinstruct",
    "metamath",
    "orca-math",
    "numinamath",
    "mathcode",
    "dart-math",
    "mammoth",
)

PUBLISHED_COUNTS = {
    ("openai/gsm8k", "main", "train"): 7473,
    ("openai/gsm8k", "main", "test"): 1319,
    ("apple/GSM-Symbolic", "main", "test"): 5000,
    ("apple/GSM-Symbolic", "p1", "test"): 5000,
    ("apple/GSM-Symbolic", "p2", "test"): 2500,
}


@dataclass(frozen=True)
class MathProblem:
    uid: str
    dataset: str
    split: str
    question: str
    gold_answer_str: str
    gold_answer: float
    template_id: Optional[int] = None
    instance_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_allowed_dataset(dataset_name: str) -> None:
    low = dataset_name.strip().lower()
    for banned in BANNED_DATASET_SUBSTRINGS:
        if banned in low:
            raise PermissionError(
                f"Dataset {dataset_name!r} violates Hard Constraint 2 (banned LLM-synthetic dataset: {banned})"
            )


def compute_split_sha256(problems: list[MathProblem]) -> str:
    h = hashlib.sha256()
    for p in problems:
        rec = f"{p.uid}\t{p.question}\t{p.gold_answer_str}\n"
        h.update(rec.encode("utf-8"))
    return h.hexdigest()


def _verify_count(dataset_name: str, config_name: str, split_name: str, actual_len: int) -> None:
    expected = PUBLISHED_COUNTS.get((dataset_name, config_name, split_name))
    if expected is not None and actual_len != expected:
        raise RuntimeError(
            f"Dataset count mismatch for {dataset_name} ({config_name}/{split_name}): "
            f"expected {expected}, got {actual_len}"
        )


def load_gsm8k_train_bootstrap(
    subsample_size: int = 1500,
    seed: int = 42,
    dataset_name: str = "openai/gsm8k",
    config_name: str = "main",
) -> tuple[list[MathProblem], dict[str, Any]]:
    """Load deterministic 1.5k GSM8K training questions with ONLY numeric answers (zero CoT)."""
    assert_allowed_dataset(dataset_name)
    ds = load_dataset(dataset_name, config_name, split="train")
    _verify_count(dataset_name, config_name, "train", len(ds))

    total_n = len(ds)
    indices = list(range(total_n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    chosen = sorted(indices[: min(subsample_size, total_n)])

    problems: list[MathProblem] = []
    for idx in chosen:
        row = ds[int(idx)]
        ans_str, ans_val = extract_gold_answer(row["answer"])
        # Immediately discard row["answer"] rationale; store only question + numeric target
        problems.append(
            MathProblem(
                uid=f"gsm8k_train_{idx:04d}",
                dataset=dataset_name,
                split="train_bootstrap",
                question=str(row["question"]).strip(),
                gold_answer_str=ans_str,
                gold_answer=ans_val,
                template_id=int(idx),
                instance_id=0,
            )
        )

    meta = {
        "dataset": dataset_name,
        "config": config_name,
        "raw_train_count": total_n,
        "subsample_size": len(problems),
        "subsample_seed": seed,
        "sha256": compute_split_sha256(problems),
    }
    return problems, meta


def load_gsm_symbolic_dev(
    num_sets: int = 10,
    dataset_name: str = "apple/GSM-Symbolic",
    config_name: str = "main",
) -> tuple[list[MathProblem], dict[str, Any]]:
    """Load Dev split: first `num_sets` (instances 0..num_sets-1) of GSM-Symbolic main (1,000 questions)."""
    assert_allowed_dataset(dataset_name)
    if not (1 <= num_sets <= 50):
        raise ValueError(f"num_sets must be between 1 and 50, got {num_sets}")

    ds = load_dataset(dataset_name, config_name, split="test")
    _verify_count(dataset_name, config_name, "test", len(ds))

    allowed_instances = set(range(num_sets))
    raw_items: list[tuple[int, int, str, str, float]] = []
    for row in ds:
        inst = int(row["instance"])
        if inst in allowed_instances:
            tmpl_id = int(row["id"])
            ans_str, ans_val = extract_gold_answer(row["answer"])
            raw_items.append((inst, tmpl_id, str(row["question"]).strip(), ans_str, ans_val))

    raw_items.sort(key=lambda x: (x[0], x[1]))
    problems = [
        MathProblem(
            uid=f"gsmsym_main_s{inst:02d}_t{tmpl_id:03d}",
            dataset=dataset_name,
            split=f"dev_s0_{num_sets - 1}",
            question=q,
            gold_answer_str=ans_str,
            gold_answer=ans_val,
            template_id=tmpl_id,
            instance_id=inst,
        )
        for inst, tmpl_id, q, ans_str, ans_val in raw_items
    ]

    expected_dev = num_sets * 100
    if len(problems) != expected_dev:
        raise RuntimeError(f"Expected {expected_dev} GSM-Symbolic dev items, got {len(problems)}")

    meta = {
        "dataset": dataset_name,
        "config": config_name,
        "raw_total_count": len(ds),
        "dev_sets": list(range(num_sets)),
        "dev_count": len(problems),
        "sha256": compute_split_sha256(problems),
    }
    return problems, meta


def verify_test_dataset_counts_without_opening() -> dict[str, int]:
    """Verify published row counts of held-out test splits without returning examples to training/dev code."""
    counts: dict[str, int] = {}
    for ds_name, cfg, split in [
        ("openai/gsm8k", "main", "test"),
        ("apple/GSM-Symbolic", "main", "test"),
        ("apple/GSM-Symbolic", "p1", "test"),
        ("apple/GSM-Symbolic", "p2", "test"),
    ]:
        ds = load_dataset(ds_name, cfg, split=split)
        _verify_count(ds_name, cfg, split, len(ds))
        counts[f"{ds_name}:{cfg}:{split}"] = len(ds)
    return counts


def load_final_test_splits(allow_test: bool = False, dev_num_sets: int = 10) -> dict[str, list[MathProblem]]:
    """Load Final Test splits (Evaluation ONLY). Raises PermissionError when allow_test is False."""
    if not allow_test:
        raise PermissionError(
            "Final test splits (GSM-Symbolic full/heldout, P1, P2, GSM8K test) are locked until Evaluation. "
            "Pass allow_test=True only after all design decisions and ablations are frozen."
        )

    out: dict[str, list[MathProblem]] = {}

    # 1. GSM-Symbolic main (full 50 sets = 5000, plus held-out 40 sets = 4000)
    ds_main = load_dataset("apple/GSM-Symbolic", "main", split="test")
    _verify_count("apple/GSM-Symbolic", "main", "test", len(ds_main))
    main_full: list[MathProblem] = []
    main_heldout: list[MathProblem] = []
    for row in ds_main:
        inst = int(row["instance"])
        tmpl = int(row["id"])
        ans_str, ans_val = extract_gold_answer(row["answer"])
        prob = MathProblem(
            uid=f"gsmsym_main_s{inst:02d}_t{tmpl:03d}",
            dataset="apple/GSM-Symbolic",
            split="test_main",
            question=str(row["question"]).strip(),
            gold_answer_str=ans_str,
            gold_answer=ans_val,
            template_id=tmpl,
            instance_id=inst,
        )
        main_full.append(prob)
        if inst >= dev_num_sets:
            main_heldout.append(prob)
    main_full.sort(key=lambda p: (p.instance_id or 0, p.template_id or 0))
    main_heldout.sort(key=lambda p: (p.instance_id or 0, p.template_id or 0))
    out["gsm_symbolic_main_full"] = main_full
    out["gsm_symbolic_main_heldout"] = main_heldout

    # 2. GSM-Symbolic P1 and P2
    for cfg in ("p1", "p2"):
        ds_p = load_dataset("apple/GSM-Symbolic", cfg, split="test")
        _verify_count("apple/GSM-Symbolic", cfg, "test", len(ds_p))
        items: list[MathProblem] = []
        for row in ds_p:
            inst = int(row["instance"])
            tmpl = int(row["id"])
            ans_str, ans_val = extract_gold_answer(row["answer"])
            items.append(
                MathProblem(
                    uid=f"gsmsym_{cfg}_s{inst:02d}_t{tmpl:03d}",
                    dataset="apple/GSM-Symbolic",
                    split=f"test_{cfg}",
                    question=str(row["question"]).strip(),
                    gold_answer_str=ans_str,
                    gold_answer=ans_val,
                    template_id=tmpl,
                    instance_id=inst,
                )
            )
        items.sort(key=lambda p: (p.instance_id or 0, p.template_id or 0))
        out[f"gsm_symbolic_{cfg}"] = items

    # 3. GSM8K test (1,319 questions)
    ds_gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    _verify_count("openai/gsm8k", "main", "test", len(ds_gsm_test))
    gsm_test: list[MathProblem] = []
    for idx, row in enumerate(ds_gsm_test):
        ans_str, ans_val = extract_gold_answer(row["answer"])
        gsm_test.append(
            MathProblem(
                uid=f"gsm8k_test_{idx:04d}",
                dataset="openai/gsm8k",
                split="test",
                question=str(row["question"]).strip(),
                gold_answer_str=ans_str,
                gold_answer=ans_val,
                template_id=idx,
                instance_id=0,
            )
        )
    out["gsm8k_test"] = gsm_test
    return out


def save_splits_manifest(path: Path, train_meta: dict[str, Any], dev_meta: dict[str, Any], test_counts: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "train_bootstrap": train_meta,
        "dev": dev_meta,
        "verified_published_test_counts": test_counts,
        "zero_cot_leakage_enforced": True,
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
