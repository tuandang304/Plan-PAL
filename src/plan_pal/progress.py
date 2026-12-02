"""Lightweight progress and metric reporting helpers for stdout logging."""

from __future__ import annotations

import json
import sys
import time
from typing import Any, Optional


class ProgressTracker:
    def __init__(self, total: Optional[int] = None, unit: str = "steps", phase: str = "run") -> None:
        self.total = total
        self.unit = unit
        self.phase = phase
        self.t0 = time.monotonic()

    def update(self, step: int, metrics: Optional[dict[str, Any]] = None) -> None:
        rec: dict[str, Any] = {
            "phase": self.phase,
            "step": int(step),
            "total": self.total,
            "unit": self.unit,
            "elapsed_s": round(time.monotonic() - self.t0, 2),
        }
        if metrics:
            rec["metrics"] = metrics
        print("[progress] " + json.dumps(rec, separators=(",", ":")), flush=True)

    def advance(self, step: int, **kwargs: Any) -> None:
        self.update(step, kwargs or None)

    def finish(self, metrics: Optional[dict[str, Any]] = None) -> None:
        self.update(self.total or 0, metrics)


def progress(total: Optional[int] = None, unit: str = "steps", phase: str = "run", **_: Any) -> ProgressTracker:
    return ProgressTracker(total=total, unit=unit, phase=phase)


def plan(phases: list[str]) -> None:
    print("[plan] " + json.dumps({"phases": list(phases)}), flush=True)


def row(table: str, metrics: dict[str, Any]) -> None:
    print(f"[row:{table}] " + json.dumps(metrics, separators=(",", ":")), flush=True)


def metric(metrics: dict[str, Any]) -> None:
    print("[metric] " + json.dumps(metrics, separators=(",", ":")), flush=True)


def step(n: int, total: Optional[int] = None) -> None:
    print("[step] " + json.dumps({"step": int(n), "total": total}), flush=True)
