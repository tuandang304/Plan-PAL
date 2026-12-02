"""Reproduce Figs. 2-5 from the repository's verified results/ JSON files.

Usage:
    python scripts/generate_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL = {
    "plan_pal": "#1B4F72",
    "plan_pal_light": "#2E86C1",
    "zero_pal": "#117A65",
    "zero_pal_light": "#45B39D",
    "star_pal": "#B9770E",
    "fscot": "#5D6D7E",
    "fspal": "#85929E",
    "grid": "#E2E8F0",
    "spine": "#334155",
    "band": "#F8FAFC",
}


def pareto_front(xs: np.ndarray, ys: np.ndarray, minimize_x: bool = True, maximize_y: bool = True) -> np.ndarray:
    order = np.argsort(xs if minimize_x else -xs)
    front = []
    best_y = -np.inf if maximize_y else np.inf
    for idx in order:
        y = ys[idx]
        if (maximize_y and y > best_y) or (not maximize_y and y < best_y):
            front.append(idx)
            best_y = y
    return np.array(front, dtype=int)


def setup_style() -> None:
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.0,
        "axes.labelsize": 8.1,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COL["spine"],
        "axes.linewidth": 0.65,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": COL["grid"],
        "grid.linewidth": 0.45,
        "grid.linestyle": "--",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600)
    plt.close(fig)


def main() -> None:
    setup_style()
    held = json.loads((RES / "heldout_test_summary.json").read_text(encoding="utf-8"))
    cpu = json.loads((RES / "cpu_edge_int4_summary.json").read_text(encoding="utf-8"))["modes"]
    jetson = json.loads((RES / "jetson_dev200_summary.json").read_text(encoding="utf-8"))["modes"]
    ht = held["systems"]
    lats = held["gpu_t4_latencies_ms"]

    # Fig 2: Main Benchmarks
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.75, 2.63), layout="constrained")
    methods = [("few_shot_pal", "Few-Shot\nPAL"), ("few_shot_cot", "Few-Shot\nCoT"), ("iterative_star_pal", "Iterative\nSTaR-PAL"), ("zero_shot_pal", "Zero-Shot\nPAL"), ("plan_pal", "Plan-PAL\n(Ours)")]
    x = np.arange(len(methods))
    w = 0.36
    gm = [ht[k]["greedy"]["gsm8k_test"]["mean"] for k, _ in methods]
    gs = [ht[k]["greedy"]["gsm8k_test"]["sd"] for k, _ in methods]
    sm = [ht[k]["sc5_gsm8k_test"]["mean"] for k, _ in methods]
    ss = [ht[k]["sc5_gsm8k_test"]["sd"] for k, _ in methods]
    ax_a.bar(x - w / 2, gm, w, yerr=gs, capsize=2.0, color=COL["plan_pal"], edgecolor="white", label="Greedy (T = 0)")
    ax_a.bar(x + w / 2, sm, w, yerr=ss, capsize=2.0, color=COL["zero_pal_light"], edgecolor="white", label="SC@5 (T = 0.7)")
    ax_a.set_xticks(x, [l for _, l in methods])
    ax_a.set_ylabel("GSM8K Test Accuracy (%)")
    ax_a.set_ylim(0, 63)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white")

    depths = np.array([0, 1, 2])
    splits = ["gsmsym_main_heldout", "gsmsym_p1", "gsmsym_p2"]
    for k, lbl, col, mk, ls in [
        ("plan_pal", "Plan-PAL (Ours)", COL["plan_pal"], "o", "-"),
        ("zero_shot_pal", "Zero-Shot PAL", COL["zero_pal"], "s", "--"),
        ("iterative_star_pal", "Iterative STaR-PAL", COL["star_pal"], "^", "-."),
        ("few_shot_cot", "Few-Shot CoT", COL["fscot"], "v", ":"),
        ("few_shot_pal", "Few-Shot PAL", COL["fspal"], "P", ":"),
    ]:
        ys = np.array([ht[k]["greedy"][sp]["mean"] for sp in splits])
        ax_b.plot(depths, ys, linestyle=ls, marker=mk, color=col, markersize=4.5, label=lbl)
    ax_b.set_xticks(depths, ["Main (+0)", "P1 (+1)", "P2 (+2)"])
    ax_b.set_xlabel("Compositional Clause Depth (GSM-Symbolic)")
    ax_b.set_ylabel("Held-Out Greedy Accuracy (%)")
    ax_b.set_ylim(0, 60)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white")
    save_fig(fig, "fig2_main_benchmarks")

    # Fig 5: Jetson Energy Pareto & Stacked Idle/Dynamic Energy
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.75, 2.77), layout="constrained")
    pts_j = [
        ("Few-Shot PAL (iGPU Q4)", jetson["few_shot_pal_igpu_q4"], COL["fspal"], "P"),
        ("Few-Shot CoT (iGPU Q4)", jetson["few_shot_cot_igpu_q4"], COL["fscot"], "v"),
        ("Plan-PAL (ARM CPU Q4)", jetson["plan_pal_arm_cpu_q4"], "#7F8C8D", "X"),
        ("Plan-PAL (iGPU Q4)", jetson["plan_pal_igpu_q4"], COL["plan_pal_light"], "o"),
        ("Zero-Shot PAL (iGPU Q4)", jetson["zero_shot_pal_igpu_q4"], COL["zero_pal"], "s"),
        ("Plan-PAL (iGPU FP16)", jetson["plan_pal_igpu_f16"], COL["plan_pal"], "D"),
        ("Extended-Thinking (N=100)", jetson["extended_thinking_cot_igpu_q4"], "#B03A2E", "^"),
    ]
    xs_j = np.array([m["total_energy_per_query_j"] for _, m, *_ in pts_j])
    ys_j = np.array([m["accuracy"] for _, m, *_ in pts_j])
    front_j = pareto_front(xs_j, ys_j)
    ax_a.plot(xs_j[front_j], ys_j[front_j], "--", color=COL["plan_pal"], label="Pareto frontier")
    for lbl, m, col, mk in pts_j:
        ax_a.plot([m["total_energy_per_query_j"]], [m["accuracy"]], marker=mk, color=col, markersize=5.5)
    ax_a.set_xscale("log")
    ax_a.set_xlim(4.5, 500.0)
    ax_a.set_xticks([6, 15, 30, 60, 150, 350], ["6", "15", "30", "60", "150", "350"])
    ax_a.set_ylim(25.0, 63.0)
    ax_a.set_xlabel("On-Board Energy per Query (J, log scale)")
    ax_a.set_ylabel("Validation Accuracy (%)")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white")

    modes_b = [
        ("Few-Shot PAL (iGPU Q4)", jetson["few_shot_pal_igpu_q4"], COL["fspal"]),
        ("Plan-PAL (iGPU Q4)", jetson["plan_pal_igpu_q4"], COL["plan_pal_light"]),
        ("Few-Shot CoT (iGPU Q4)", jetson["few_shot_cot_igpu_q4"], COL["fscot"]),
        ("Zero-Shot PAL (iGPU Q4)", jetson["zero_shot_pal_igpu_q4"], COL["zero_pal"]),
        ("Plan-PAL (ARM CPU Q4)", jetson["plan_pal_arm_cpu_q4"], COL["star_pal"]),
        ("Plan-PAL (iGPU FP16)", jetson["plan_pal_igpu_f16"], COL["plan_pal"]),
    ]
    yb = np.arange(len(modes_b))
    tot_e = np.array([m["total_energy_per_query_j"] for _, m, _ in modes_b])
    dyn_e = np.array([m["dynamic_energy_per_query_j"] for _, m, _ in modes_b])
    idle_e = tot_e - dyn_e
    ax_b.barh(yb, idle_e, height=0.54, color="#CBD5E1", label="Idle Base Draw (4.59 W)")
    ax_b.barh(yb, dyn_e, left=idle_e, height=0.54, color=[c for _, _, c in modes_b], label="Dynamic Compute Energy")
    ax_b.set_yticks(yb, [l for l, _, _ in modes_b])
    ax_b.set_xlabel("VDD_IN Rail Energy per Query (J)")
    ax_b.legend(loc="lower right", frameon=True, facecolor="white")
    save_fig(fig, "fig5_jetson_energy")
    print("Figures saved to", OUT)


if __name__ == "__main__":
    main()
