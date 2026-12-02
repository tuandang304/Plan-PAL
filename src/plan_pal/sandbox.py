"""Isolated subprocess Python sandbox with multiprocessing batch execution.

Hardened per Phase 0 cross-harness audit:
- Dedicated subprocess (`python -I -S`) per snippet in its own process group
- Strict wall-clock timeout (default 5.0s) with SIGKILL to the process group + RLIMIT_CPU
- OS virtual memory cap (RLIMIT_AS, default 512 MB) and file size cap (RLIMIT_FSIZE, 1 MB)
- Child stdout/stderr redirected to bounded files (capped by RLIMIT_FSIZE) instead of unbounded OS pipes
- Unremovable CPython sys.addaudithook blocking:
  * All network/socket operations (`socket.*`)
  * All file writes/mutations outside `tmpdir` (including `mkfifo`, `mknod`, `setxattr`, `removexattr`, `chflags`)
  * Per-snippet cap of 32 write-opened files inside `tmpdir` to prevent multi-file disk exhaustion
  * All nested subprocess / `_posixsubprocess` / `pty` / `ctypes` / `resource` imports and escapes
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

from plan_pal.checker import extract_answer_from_stdout

_CHILD_HARNESS = r'''
import ast
import builtins
import json
import math
import os
import resource
import sys

def _main():
    payload_path = sys.argv[1]
    with open(payload_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    os.unlink(payload_path)

    tmpdir_real = os.path.realpath(payload["tmpdir"])
    mem_bytes = int(payload["mem_bytes"])
    cpu_sec = max(1, int(math.ceil(float(payload["timeout_sec"]))) + 1)
    fsize_bytes = 1024 * 1024  # 1 MiB max file size (also bounds stdout/stderr files)
    max_write_opens = 32

    # 1. OS resource limits
    for lim, val in (
        (resource.RLIMIT_AS, (mem_bytes, mem_bytes)),
        (resource.RLIMIT_CPU, (cpu_sec, cpu_sec)),
        (resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes)),
    ):
        try:
            resource.setrlimit(lim, val)
        except (ValueError, OSError):
            pass

    os.chdir(tmpdir_real)

    # Poison low-level escape modules and unaudited POSIX syscalls before installing audit hook
    def _blocked_os_call(*_a, **_kw):
        raise PermissionError("Sandbox blocked restricted OS operation")

    import posix as _posix_mod
    for _fn_name in (
        "mkfifo", "mknod", "setxattr", "removexattr", "listxattr",
        "chown", "fchown", "lchown", "fchmod", "chflags", "lchflags",
        "fork", "forkpty", "kill", "killpg", "system", "popen",
        "execv", "execve", "execvp", "execvpe", "posix_spawn", "posix_spawnp",
    ):
        for _target_mod in (os, _posix_mod):
            if hasattr(_target_mod, _fn_name):
                try:
                    setattr(_target_mod, _fn_name, _blocked_os_call)
                except Exception:
                    pass

    for _mod in (
        "_posixsubprocess", "subprocess", "socket", "_socket", "ssl", "_ssl",
        "ctypes", "_ctypes", "pty", "fcntl", "termios", "syslog", "mmap",
        "urllib", "http", "ftplib", "smtplib", "poplib", "imaplib", "multiprocessing",
    ):
        sys.modules[_mod] = None

    _realpath = os.path.realpath
    _sep = os.sep
    _prefix = tmpdir_real if tmpdir_real.endswith(_sep) else (tmpdir_real + _sep)
    _WRITE_FLAGS = (
        os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    )
    _write_counter = [0]

    def _inside_tmp(p):
        if isinstance(p, int):
            return False
        try:
            rp = _realpath(os.fsdecode(p))
        except Exception:
            return False
        return rp == tmpdir_real or rp.startswith(_prefix)

    _MUTATING_FS_EVENTS = frozenset({
        "os.remove", "os.unlink", "os.rmdir", "os.mkdir", "os.makedirs",
        "os.mkfifo", "os.mknod", "os.chmod", "os.chown", "os.lchown",
        "os.chflags", "os.lchflags", "os.truncate", "os.utime",
        "os.setxattr", "os.removexattr", "shutil.rmtree",
    })
    _DUAL_PATH_FS_EVENTS = frozenset({
        "os.rename", "os.replace", "os.symlink", "os.link",
        "shutil.copyfile", "shutil.copy", "shutil.copy2", "shutil.move",
    })
    _BLOCKED_PREFIXES = (
        "socket.", "subprocess.", "ctypes.", "multiprocessing.",
        "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "telnetlib.",
        "pty.", "syslog.", "mmap.",
    )
    _BLOCKED_EXACT = frozenset({
        "os.system", "os.fork", "os.forkpty", "os.kill", "os.killpg",
        "os.exec", "os.execv", "os.execve", "os.execvp", "os.execvpe",
        "os.posix_spawn", "os.posix_spawnp", "os.popen", "os.startfile",
        "pty.spawn", "webbrowser.open",
    })
    _BLOCKED_IMPORTS = frozenset({
        "_posixsubprocess", "subprocess", "socket", "_socket", "ssl", "_ssl",
        "ctypes", "_ctypes", "pty", "fcntl", "resource", "multiprocessing",
        "urllib", "http", "ftplib", "smtplib", "poplib", "imaplib",
    })

    # 2. Unremovable CPython audit hook
    def _sandbox_audit_hook(event, args):
        if event == "import" and args:
            mod_root = str(args[0]).split(".", 1)[0]
            if mod_root in _BLOCKED_IMPORTS:
                raise PermissionError(f"Sandbox blocked restricted import: {args[0]}")
        if event in _BLOCKED_EXACT or event.startswith(_BLOCKED_PREFIXES):
            raise PermissionError(f"Sandbox blocked restricted operation: {event}")
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            is_write = False
            if isinstance(mode, str) and any(c in mode for c in ("w", "a", "x", "+")):
                is_write = True
            if isinstance(flags, int) and (flags & _WRITE_FLAGS):
                is_write = True
            if is_write:
                if not _inside_tmp(path):
                    raise PermissionError(f"Sandbox blocked file write outside temp dir: {path!r}")
                _write_counter[0] += 1
                if _write_counter[0] > max_write_opens:
                    raise PermissionError("Sandbox write file count limit exceeded")
        elif event in _MUTATING_FS_EVENTS:
            if not args or not _inside_tmp(args[0]):
                raise PermissionError(f"Sandbox blocked filesystem mutation outside temp dir: {event}")
            _write_counter[0] += 1
            if _write_counter[0] > max_write_opens:
                raise PermissionError("Sandbox filesystem mutation limit exceeded")
        elif event in _DUAL_PATH_FS_EVENTS:
            if len(args) < 2 or not (_inside_tmp(args[0]) and _inside_tmp(args[1])):
                raise PermissionError(f"Sandbox blocked dual-path mutation outside temp dir: {event}")

    sys.addaudithook(_sandbox_audit_hook)

    prelude = payload.get("prelude_code") or ""
    code = payload.get("code") or ""

    _printed = [False]
    _orig_print = builtins.print
    def _tracked_print(*a, **kw):
        _printed[0] = True
        return _orig_print(*a, **kw)
    builtins.print = _tracked_print

    ns = {"__name__": "__main__", "__builtins__": builtins}
    if prelude.strip():
        exec(compile(prelude, "<library>", "exec"), ns, ns)

    tree = ast.parse(code, filename="<snippet>", mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(tree.body.pop().value)
        if tree.body:
            exec(compile(tree, "<snippet>", "exec"), ns, ns)
        val = eval(compile(last_expr, "<snippet>", "eval"), ns, ns)
        if not _printed[0] and val is not None and not isinstance(val, bool):
            _orig_print(val)
    else:
        exec(compile(tree, "<snippet>", "exec"), ns, ns)
        if not _printed[0] and "solution" in ns and callable(ns["solution"]):
            res = ns["solution"]()
            if res is not None and not isinstance(res, bool):
                _orig_print(res)

_main()
'''


@dataclass
class SandboxResult:
    ok: bool
    answer: Optional[float]
    stdout: str
    stderr: str
    error_type: Optional[str]
    timed_out: bool
    runtime_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_bounded(path: str, max_bytes: int = 4096) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            data = f.read(max_bytes)
        return data.decode("utf-8", errors="replace")
    except Exception:
        return ""


def run_single_snippet(
    code: str,
    prelude_code: str = "",
    timeout_sec: float = 5.0,
    mem_limit_mb: int = 512,
    python_executable: Optional[str] = None,
) -> SandboxResult:
    """Execute one Python snippet inside an isolated subprocess + bounded temp directory."""
    py_exe = python_executable or sys.executable
    t0 = time.perf_counter()

    if not isinstance(code, str) or not code.strip():
        return SandboxResult(
            ok=False,
            answer=None,
            stdout="",
            stderr="Empty code snippet",
            error_type="EmptyCodeError",
            timed_out=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    with tempfile.TemporaryDirectory(prefix="slm_sbx_") as outer_dir:
        work_dir = os.path.join(outer_dir, "work")
        os.mkdir(work_dir)
        payload_path = os.path.join(outer_dir, "_payload.json")
        out_path = os.path.join(outer_dir, "_stdout.log")
        err_path = os.path.join(outer_dir, "_stderr.log")

        payload = {
            "code": code,
            "prelude_code": prelude_code,
            "tmpdir": work_dir,
            "timeout_sec": float(timeout_sec),
            "mem_bytes": int(mem_limit_mb) * 1024 * 1024,
        }
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        clean_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": work_dir,
            "TMPDIR": work_dir,
            "TEMP": work_dir,
            "TMP": work_dir,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        with open(out_path, "wb") as out_f, open(err_path, "wb") as err_f:
            proc = subprocess.Popen(
                [py_exe, "-I", "-S", "-c", _CHILD_HARNESS, payload_path],
                cwd=work_dir,
                env=clean_env,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=timeout_sec)
                timed_out = False
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                timed_out = True

        stdout_clipped = _read_bounded(out_path, 4096)
        stderr_clipped = _read_bounded(err_path, 4096)

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    if timed_out:
        return SandboxResult(
            ok=False,
            answer=None,
            stdout=stdout_clipped,
            stderr=stderr_clipped or f"Execution exceeded {timeout_sec}s timeout",
            error_type="TimeoutError",
            timed_out=True,
            runtime_ms=runtime_ms,
        )

    if proc.returncode != 0:
        err_type = "RuntimeError"
        if proc.returncode < 0:
            sig = -proc.returncode
            if sig == signal.SIGXFSZ:
                err_type = "OutputOrFileSizeLimitExceeded"
            elif sig in (signal.SIGXCPU, signal.SIGKILL):
                err_type = "TimeoutOrCpuLimit"
            else:
                err_type = f"Signal_{sig}"
        else:
            for ln in reversed(stderr_clipped.strip().splitlines()):
                if ":" in ln and not ln.startswith(" "):
                    err_type = ln.split(":", 1)[0].strip().split(".")[-1]
                    break
                if ln.strip() in {"MemoryError", "SyntaxError"}:
                    err_type = ln.strip()
                    break
        return SandboxResult(
            ok=False,
            answer=None,
            stdout=stdout_clipped,
            stderr=stderr_clipped,
            error_type=err_type,
            timed_out=False,
            runtime_ms=runtime_ms,
        )

    ans = extract_answer_from_stdout(stdout_clipped)
    return SandboxResult(
        ok=True,
        answer=ans,
        stdout=stdout_clipped,
        stderr=stderr_clipped,
        error_type=None,
        timed_out=False,
        runtime_ms=runtime_ms,
    )


def _worker_entry(task: tuple[str, str, float, int, str]) -> SandboxResult:
    code, prelude, timeout_sec, mem_limit_mb, py_exe = task
    return run_single_snippet(
        code=code,
        prelude_code=prelude,
        timeout_sec=timeout_sec,
        mem_limit_mb=mem_limit_mb,
        python_executable=py_exe,
    )


class ParallelSandboxExecutor:
    """Multiprocessing batch executor running isolated subprocess sandboxes in parallel."""

    def __init__(
        self,
        num_workers: int = 0,
        timeout_sec: float = 5.0,
        mem_limit_mb: int = 512,
        python_executable: Optional[str] = None,
    ) -> None:
        cpu_cnt = os.cpu_count() or 4
        self.num_workers = num_workers if num_workers > 0 else min(cpu_cnt, 16)
        self.timeout_sec = float(timeout_sec)
        self.mem_limit_mb = int(mem_limit_mb)
        self.python_executable = python_executable or sys.executable

    def run_batch(
        self,
        snippets: list[str],
        prelude_code: str = "",
        progress_callback: Optional[Any] = None,
    ) -> tuple[list[SandboxResult], dict[str, Any]]:
        if not snippets:
            return [], {"total": 0, "wall_time_s": 0.0, "throughput_qps": 0.0, "ok_rate": 0.0}

        tasks = [
            (code, prelude_code, self.timeout_sec, self.mem_limit_mb, self.python_executable)
            for code in snippets
        ]
        chunksize = max(1, min(32, len(tasks) // (self.num_workers * 4 or 1)))

        t0 = time.perf_counter()
        results: list[SandboxResult] = []
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=self.num_workers) as pool:
            for idx, res in enumerate(pool.imap(_worker_entry, tasks, chunksize=chunksize), 1):
                results.append(res)
                if progress_callback is not None and (idx % 100 == 0 or idx == len(tasks)):
                    progress_callback(idx, len(tasks))

        wall_s = time.perf_counter() - t0
        ok_cnt = sum(1 for r in results if r.ok)
        timeout_cnt = sum(1 for r in results if r.timed_out)
        error_counts: dict[str, int] = {}
        for r in results:
            if not r.ok and r.error_type:
                error_counts[r.error_type] = error_counts.get(r.error_type, 0) + 1

        stats = {
            "total": len(results),
            "num_workers": self.num_workers,
            "wall_time_s": round(wall_s, 4),
            "throughput_qps": round(len(results) / max(wall_s, 1e-9), 2),
            "ok_count": ok_cnt,
            "ok_rate": round(100.0 * ok_cnt / len(results), 2),
            "timeout_count": timeout_cnt,
            "error_counts": error_counts,
        }
        return results, stats
