"""Unit and security isolation tests for the hardened subprocess + multiprocessing sandbox."""

import os
import tempfile

from plan_pal.checker import answers_match
from plan_pal.sandbox import ParallelSandboxExecutor, run_single_snippet


def test_single_snippet_modes():
    r1 = run_single_snippet("a = 12\nb = 5\nprint(a * b)")
    assert r1.ok and answers_match(r1.answer, 60.0)

    prelude = "def discount_total(price, pct, qty):\n    return qty * price * (1 - pct / 100)\n"
    r2 = run_single_snippet("discount_total(price=120, pct=15, qty=3)", prelude_code=prelude)
    assert r2.ok and answers_match(r2.answer, 306.0)

    r3 = run_single_snippet("def solution():\n    return 7 * 8 + 4\n")
    assert r3.ok and answers_match(r3.answer, 60.0)


def test_sandbox_blocks_network_outside_writes_mkfifo_and_file_flood():
    with tempfile.TemporaryDirectory() as ext_dir:
        ext_file = os.path.join(ext_dir, "pwn.txt")
        r_write = run_single_snippet(f"open({ext_file!r}, 'w').write('x')\nprint(1)")
        assert not r_write.ok
        assert not os.path.exists(ext_file)

        ext_fifo = os.path.join(ext_dir, "pwn.fifo")
        r_fifo = run_single_snippet(f"import os\nos.mkfifo({ext_fifo!r})\nprint(1)")
        assert not r_fifo.ok
        assert not os.path.exists(ext_fifo)

    # Multi-file creation flood (>32 files) inside tmpdir blocked
    r_flood = run_single_snippet("for i in range(60):\n    open(f'f_{i}.txt', 'w').write('x')\nprint(1)")
    assert not r_flood.ok

    # _posixsubprocess and socket blocked
    r_psub = run_single_snippet("import _posixsubprocess\nprint(1)")
    assert not r_psub.ok

    r_net = run_single_snippet("import socket\nsocket.socket().connect(('1.1.1.1', 80))\nprint(1)")
    assert not r_net.ok


def test_sandbox_timeout_and_parallel_pool():
    r_to = run_single_snippet("while True:\n    pass", timeout_sec=0.6)
    assert not r_to.ok and r_to.timed_out

    exec_pool = ParallelSandboxExecutor(num_workers=4, timeout_sec=5.0, mem_limit_mb=512)
    snippets = [f"print({i} * 2 + 1)" for i in range(40)]
    results, stats = exec_pool.run_batch(snippets)
    assert stats["ok_count"] == 40
    assert all(answers_match(results[i].answer, float(i * 2 + 1)) for i in range(40))
