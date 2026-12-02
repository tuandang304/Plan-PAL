"""Compact structured logger (structured stdout), JSONL writer, summary tables, and GPU-hour ledger."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional


_GIT_ARCHIVE_COMMIT = "$Format:%h$"


def _git_commit() -> str:
    env_c = os.environ.get("PLAN_PAL_COMMIT")
    if env_c:
        return env_c
    if _GIT_ARCHIVE_COMMIT and not _GIT_ARCHIVE_COMMIT.startswith("$Format:"):
        return _GIT_ARCHIVE_COMMIT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class RunLogger:
    """Compact grep-friendly stdout logger + JSONL prediction archive + GPU budget ledger."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        budget_limit_gpu_hours: float = 25.0,
    ) -> None:
        self.t0 = time.monotonic()
        self._last_heartbeat = self.t0
        self._anomalies_seen: set[str] = set()
        self.budget_limit_gpu_hours = float(budget_limit_gpu_hours)

        run_id = os.environ.get("PLAN_PAL_RUN_ID", f"local_{int(time.time())}")
        env_out = os.environ.get("PLAN_PAL_OUTPUT_DIR")
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        elif env_out:
            self.output_dir = Path(env_out)
        else:
            self.output_dir = Path("outputs") / run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.has_gpu = False
        self.gpu_count = 0
        self.gpu_name = "cpu"
        self._trackio: Any = None

    def log_env(self) -> dict[str, Any]:
        torch_ver = "not_installed"
        cuda_ver = "none"
        vllm_ver = "not_installed"
        tf_ver = "not_installed"
        try:
            import torch  # type: ignore

            torch_ver = torch.__version__
            if torch.cuda.is_available():
                self.has_gpu = True
                self.gpu_count = torch.cuda.device_count()
                self.gpu_name = torch.cuda.get_device_name(0)
                cuda_ver = str(torch.version.cuda)
        except Exception:
            pass
        try:
            import transformers  # type: ignore

            tf_ver = transformers.__version__
        except Exception:
            pass
        try:
            import vllm  # type: ignore

            vllm_ver = vllm.__version__
        except Exception:
            pass

        info = {
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch_ver,
            "cuda": cuda_ver,
            "gpu_name": self.gpu_name,
            "gpu_count": self.gpu_count,
            "transformers": tf_ver,
            "vllm": vllm_ver,
            "cpu_count": os.cpu_count() or 1,
        }
        print(f"[env] {json.dumps(info, sort_keys=True)}", flush=True)
        return info

    def log_config(self, resolved_config: dict[str, Any]) -> None:
        est_gpu_h = float(resolved_config.get("budget", {}).get("estimated_gpu_hours", 0.0))
        used_so_far = self.read_cumulative_gpu_hours()
        if est_gpu_h > 1.0:
            print(
                f"[budget] estimated_gpu_hours={est_gpu_h:.2f} cumulative_used_h={used_so_far:.3f} "
                f"limit_h={self.budget_limit_gpu_hours:.1f}",
                flush=True,
            )
        if used_so_far + est_gpu_h > self.budget_limit_gpu_hours:
            raise RuntimeError(
                f"Projected GPU usage ({used_so_far + est_gpu_h:.2f}h) exceeds budget limit "
                f"({self.budget_limit_gpu_hours:.1f}h). Stopping per Working Rules."
            )
        print(f"[config] {json.dumps(resolved_config, sort_keys=True)}", flush=True)

        # Optional Trackio initialization when available in GPU runs
        try:
            import trackio  # type: ignore

            if os.environ.get("PLAN_PAL_RUN_ID"):
                trackio.init(
                    project=os.environ.get("TRACKIO_PROJECT", "SLM-Python-Reasoning"),
                    name=os.environ.get("PLAN_PAL_RUN_ID"),
                    group=os.environ.get("PLAN_PAL_EXPERIMENT"),
                    config={
                        "hypothesis": os.environ.get("PLAN_PAL_TITLE"),
                        "parent": os.environ.get("PLAN_PAL_PARENT"),
                        "commit": _git_commit(),
                        **resolved_config,
                    },
                )
                self._trackio = trackio
        except Exception:
            self._trackio = None

    def log_model(self, name: str, total_params: int, trainable_params: int, dtype: str) -> None:
        info = {
            "name": name,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
            "dtype": dtype,
        }
        print(f"[model] {json.dumps(info)}", flush=True)

    def log_epoch(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        lr: float,
        elapsed_s: float,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        eta_s = (elapsed_s / max(epoch, 1)) * max(total_epochs - epoch, 0)
        extra_str = ""
        if extra:
            extra_str = " | " + " ".join(f"{k}={v}" for k, v in extra.items())
        print(
            f"[epoch {epoch}/{total_epochs}] loss={train_loss:.4f} | lr={lr:.2e}{extra_str} "
            f"| {elapsed_s:.1f}s eta={eta_s:.1f}s",
            flush=True,
        )
        if self._trackio is not None:
            try:
                self._trackio.log({"sft_loss": train_loss, "lr": lr, "epoch": epoch})
            except Exception:
                pass

    def heartbeat(self, stage: str, done: int, total: int, min_interval_s: float = 120.0) -> None:
        now = time.monotonic()
        if now - self._last_heartbeat < min_interval_s and done < total:
            return
        self._last_heartbeat = now
        elapsed = max(now - self.t0, 1e-6)
        pct = 100.0 * done / max(total, 1)
        rate = done / elapsed
        eta = (total - done) / max(rate, 1e-9)
        print(
            f"[heartbeat] stage={stage} {done}/{total} ({pct:.1f}%) rate={rate:.2f}/s eta={eta:.1f}s",
            flush=True,
        )

    def anomaly(self, kind: str, detail: str) -> None:
        if kind in self._anomalies_seen:
            return
        self._anomalies_seen.add(kind)
        print(f"[anomaly] kind={kind} detail={detail}", flush=True)

    def append_jsonl(self, filename: str, record: dict[str, Any]) -> Path:
        p = self.output_dir / filename
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return p

    def write_jsonl_batch(self, filename: str, records: list[dict[str, Any]]) -> Path:
        p = self.output_dir / filename
        with p.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return p

    @staticmethod
    def format_markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
        if not rows or not columns:
            return ""
        widths = {c: len(c) for c in columns}
        formatted_rows: list[dict[str, str]] = []
        for r in rows:
            fr: dict[str, str] = {}
            for c in columns:
                v = r.get(c, "—")
                s = f"{v:.2f}" if isinstance(v, float) else str(v)
                fr[c] = s
                widths[c] = max(widths[c], len(s))
            formatted_rows.append(fr)

        header = "| " + " | ".join(c.ljust(widths[c]) for c in columns) + " |"
        sep = "| " + " | ".join("-" * widths[c] for c in columns) + " |"
        body = [
            "| " + " | ".join(fr[c].ljust(widths[c]) for c in columns) + " |"
            for fr in formatted_rows
        ]
        return "\n".join([header, sep, *body])

    def save_summary_table(self, name: str, rows: list[dict[str, Any]], columns: list[str]) -> Path:
        md = self.format_markdown_table(rows, columns)
        path = self.output_dir / f"{name}.md"
        path.write_text(md + "\n", encoding="utf-8")
        return path

    def read_cumulative_gpu_hours(self, ledger_path: Path = Path("outputs/gpu_hours_ledger.jsonl")) -> float:
        if not ledger_path.exists():
            return 0.0
        total = 0.0
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    total += float(json.loads(ln).get("gpu_hours", 0.0))
                except Exception:
                    pass
        return total

    def log_result(self, headline_metrics: dict[str, Any], phase: str, checkpoint_path: Optional[str] = None) -> Path:
        elapsed_s = time.monotonic() - self.t0
        gpu_hours = (elapsed_s / 3600.0) * max(1, self.gpu_count) if self.has_gpu else 0.0

        ledger_entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_id": self.run_id,
            "phase": phase,
            "gpu_name": self.gpu_name,
            "elapsed_s": round(elapsed_s, 2),
            "gpu_hours": round(gpu_hours, 5),
        }
        ledger_file = Path("outputs/gpu_hours_ledger.jsonl")
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        with ledger_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ledger_entry) + "\n")

        summary = {
            "run_id": self.run_id,
            "git_commit": _git_commit(),
            "phase": phase,
            "checkpoint": checkpoint_path,
            "elapsed_s": round(elapsed_s, 2),
            "gpu_hours": round(gpu_hours, 5),
            "output_dir": str(self.output_dir),
            **headline_metrics,
        }
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[result] {json.dumps(summary, sort_keys=True)}", flush=True)

        if self._trackio is not None:
            try:
                numeric_only = {k: v for k, v in headline_metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if numeric_only:
                    self._trackio.log(numeric_only)
                self._trackio.finish()
            except Exception:
                pass
        return summary_path

    def log_fail(self, stage: str, exc: BaseException, epoch: Optional[int] = None) -> None:
        ep_str = str(epoch) if epoch is not None else "na"
        print(
            f"[fail] stage={stage} epoch={ep_str} error={type(exc).__name__}: {exc}",
            file=sys.stdout,
            flush=True,
        )
