"""Print verified held-out GPU, reasoning-depth, error-analysis, x86 CPU, and Jetson Orin summary tables."""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    held = json.loads((RES / "heldout_test_summary.json").read_text(encoding="utf-8"))
    print("=== Held-Out Test Summary (3 Seeds, N = 3,819) ===")
    for k, s in held["systems"].items():
        g = s["greedy"]
        sc = s.get("sc5_gsm8k_test") or {}
        lat = held["gpu_t4_latencies_ms"].get(k, "n/a")
        print(
            f"{s['label']:32s} | GSM8K={g['gsm8k_test']['mean']:5.2f}+/-{g['gsm8k_test']['sd']:4.2f}% "
            f"| SC@5={str(sc.get('mean', '-')):>5s}% | Main={g['gsmsym_main_heldout']['mean']:5.2f}% "
            f"| P1={g['gsmsym_p1']['mean']:5.2f}% | P2={g['gsmsym_p2']['mean']:5.2f}% | Lat={lat} ms"
        )

    depth_path = RES / "depth_and_error_analysis.json"
    if depth_path.exists():
        da = json.loads(depth_path.read_text(encoding="utf-8"))
        print("\n=== GSM8K Test Accuracy (%) by Reference-Solution Depth ===")
        for m, row in da["by_steps"].items():
            print(
                f"{m:20s} | <=2: {row['2']:5.2f} | 3: {row['3']:5.2f} | 4: {row['4']:5.2f} "
                f"| 5: {row['5']:5.2f} | >=6: {row['6+']:5.2f}"
            )
        comp = da["complementarity"]
        print(
            f"\nTwo-system oracle (Plan-PAL maj U Zero-Shot PAL): {comp['oracle_union_pct']:.2f}% "
            f"(both={comp['both']}, only_planpal={comp['only_planpal_maj']}, "
            f"only_zeroshot={comp['only_zeroshot']}, neither={comp['neither']})"
        )

    jetson = json.loads((RES / "jetson_dev200_summary.json").read_text(encoding="utf-8"))
    print("\n=== NVIDIA Jetson Orin Nano Super Telemetry (N = 200; Thinking N = 100) ===")
    for k, m in jetson["modes"].items():
        print(
            f"{m['system']:42s} | Acc={m['accuracy']:5.2f}% | Valid={m['exec_valid_rate']:5.1f}% "
            f"| Lat={m['total_latency_mean_ms']:8.1f} ms | RAM={m['peak_unified_ram_mb']} MB "
            f"| Pwr={m['mean_active_power_w']:5.2f} W | E={m['total_energy_per_query_j']:6.2f} J"
        )


if __name__ == "__main__":
    main()
