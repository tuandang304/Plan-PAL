"""Unit tests for Jetson Edge Jetson telemetry parsing, energy integration, and paired stats."""

from __future__ import annotations

import numpy as np

from plan_pal.evaluate_jetson import (
    compute_energy_metrics,
    compute_paired_comparison,
    exact_mcnemar_pvalue,
    format_qwen3_messages_exact,
    parse_tegrastats_line,
)
from plan_pal.prompts import (
    build_cot_messages,
    build_pal_messages,
    build_pal_zeroshot_messages,
    build_plan_gated_library_messages,
    build_plan_pal_no_library_messages,
    build_thinking_cot_messages,
)


def test_parse_tegrastats_orin_line() -> None:
    line = (
        "11-28-2026 14:40:01 RAM 2345/7620MB (lfb 512x4MB) SWAP 0/3810MB (cached 0MB) "
        "CPU [12%@1510,8%@1510,5%@1510,4%@1510,0%@729,0%@729] GR3D_FREQ 76% "
        "cpu@46.5C soc2@44.1C gpu@48.25C tj@49.0C VDD_IN 6840mW/5120mW VDD_CPU_GPU_CV 3120mW/2100mW VDD_SOC 1420mW/1300mW"
    )
    p = parse_tegrastats_line(line)
    assert p["ram_used_mb"] == 2345
    assert p["ram_total_mb"] == 7620
    assert p["swap_used_mb"] == 0
    assert p["gr3d_pct"] == 76
    assert p["power_mw"] == 6840
    assert p["power_rail"] == "VDD_IN"
    assert p["gpu_temp_c"] == 48.25
    assert p["cpu_temp_c"] == 46.5
    assert p["peak_soc_temp_c"] == 49.0


def test_parse_tegrastats_nano_line_ignores_dummy_pmic() -> None:
    line = (
        "RAM 1890/3964MB (lfb 210x4MB) SWAP 12/1982MB (cached 1MB) IRAM 0/252kB(lfb 252kB) "
        "CPU [25%@1479,18%@1479,10%@1479,12%@1479] EMC_FREQ 0% GR3D_FREQ 99% "
        "PLL@35C CPU@38.5C PMIC@100C GPU@41.0C AO@43.5C thermal@39.75C "
        "POM_5V_IN 5125/4500 POM_5V_GPU 2250/1800 POM_5V_CPU 1100/950"
    )
    p = parse_tegrastats_line(line)
    assert p["ram_used_mb"] == 1890
    assert p["ram_total_mb"] == 3964
    assert p["gr3d_pct"] == 99
    assert p["power_mw"] == 5125
    assert p["power_rail"] == "POM_5V_IN"
    assert p["gpu_temp_c"] == 41.0
    assert p["peak_soc_temp_c"] == 43.5  # PMIC@100C excluded


def test_compute_energy_metrics() -> None:
    e = compute_energy_metrics(mean_active_power_w=7.5, idle_power_w=2.5, mean_latency_ms=1200.0)
    assert e["dynamic_power_w"] == 5.0
    assert e["total_energy_per_query_j"] == 9.0
    assert e["dynamic_energy_per_query_j"] == 6.0


def test_paired_comparison_and_mcnemar() -> None:
    recs_a = [{"uid": f"q{i}", "correct": i < 60} for i in range(100)]
    recs_b = [{"uid": f"q{i}", "correct": i < 40} for i in range(100)]
    res = compute_paired_comparison("SysA", recs_a, "SysB", recs_b)
    assert res["delta_pp"] == 20.0
    assert res["a_only"] == 20
    assert res["b_only"] == 0
    assert res["exact_mcnemar_p"] == exact_mcnemar_pvalue(20, 0)
    assert res["ci95_lo"] > 10.0


def test_format_qwen3_messages_exact() -> None:
    msgs_cot = build_cot_messages("How much is 3 + 4?", num_shots=8)
    s_no_think = format_qwen3_messages_exact(msgs_cot, enable_thinking=False)
    assert s_no_think.startswith("<|im_start|>system\n")
    assert s_no_think.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert s_no_think.count("<think>") == 1

    msgs_think = build_thinking_cot_messages("How much is 3 + 4?")
    s_think = format_qwen3_messages_exact(msgs_think, enable_thinking=True)
    assert s_think == (
        "<|im_start|>user\nHow much is 3 + 4?\n\n"
        "Solve this math problem step by step and end your final answer with '#### <number>'.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    for m in (
        build_pal_messages("Q?", num_shots=8),
        build_pal_zeroshot_messages("Q?"),
        build_plan_pal_no_library_messages("Q?"),
        build_plan_gated_library_messages("Q?", ["def prod_all_01(a, b, c): return a * b * c"]),
    ):
        txt = format_qwen3_messages_exact(m, enable_thinking=False)
        assert txt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

