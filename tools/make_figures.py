#!/usr/bin/env python3
"""Generate publication-quality PDF and 300-DPI PNG figures for BFG-Diff."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def make_fig1_pareto(out_dir: Path) -> None:
    """Fig 1: Progression v4.1 -> v5.1 -> v4.2 -> v5.2 -> v5.2b -> v5.2c + D-Loop K=1."""
    # Verified T4 1.5B points from docs/findings.md
    points = [
        ("v4.1 (Q_A=16, 32k)", 3.70, 1.92, 65.2, "#6c757d", "o"),
        ("v5.1 Soft-Emb (Q_A=16, 32k)", 4.86, 1.96, 63.6, "#e67e22", "s"),
        ("v4.2 (Q_A=24, 32k)", 3.42, 2.35, 70.4, "#2980b9", "^"),
        ("v5.2 B-Fork K=3 (Q_A=24, 32k)", 4.88, 2.45, 69.2, "#8e44ad", "D"),
        ("v4.2 Tail (Q_A=16, 32k)", 3.56, 2.32, 77.4, "#1f618d", "v"),
        ("D-Loop K=1 (Q_A=16, 16k)", 4.41, 2.27, 73.2, "#16a085", "P"),
        ("v5.2c B-Fork K=2 (Q_A=16, 32k)", 4.95, 2.42, 76.3, "#c0392b", "*"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for label, t_draft, alpha, tps, color, marker in points:
        ms = 11 if marker == "*" else 7
        ax1.scatter(t_draft, alpha, color=color, marker=marker, s=ms**2, label=label, zorder=3)
        ax2.scatter(t_draft, tps, color=color, marker=marker, s=ms**2, label=label, zorder=3)

    # Annotate key progression
    ax1.annotate("v4.1", (3.70, 1.92), xytext=(4, -10), textcoords="offset points", fontsize=8)
    ax1.annotate("v5.1", (4.86, 1.96), xytext=(-14, -12), textcoords="offset points", fontsize=8)
    ax1.annotate("v4.2 (Q24)", (3.42, 2.35), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax1.annotate("v5.2 (K=3)", (4.88, 2.45), xytext=(-26, 6), textcoords="offset points", fontsize=8)
    ax1.annotate("v5.2c (K=2)", (4.95, 2.42), xytext=(-32, -12), textcoords="offset points", fontsize=8, fontweight="bold")
    ax1.annotate("D-Loop (K=1)", (4.41, 2.27), xytext=(-28, -12), textcoords="offset points", fontsize=8)

    ax1.set_xlabel(r"Drafter Latency $T_{\mathrm{draft}}$ (ms)")
    ax1.set_ylabel(r"Mean Acceptance $\alpha$ (tokens/step)")
    ax1.set_title(r"(a) Draft Latency vs. Acceptance $\alpha$")
    ax1.set_xlim(3.1, 5.3)
    ax1.set_ylim(1.80, 2.55)

    ax2.axhline(49.2, color="#7f8c8d", linestyle="--", linewidth=1.2, label="Graphed Q=1 (49.2 TPS)")
    ax2.axhline(24.9, color="#bdc3c7", linestyle=":", linewidth=1.2, label="HF Generate (24.9 TPS)")
    ax2.annotate("v4.2 Tail", (3.56, 77.4), xytext=(5, -2), textcoords="offset points", fontsize=8)
    ax2.annotate("v5.2c (K=2)", (4.95, 76.3), xytext=(-32, 6), textcoords="offset points", fontsize=8, fontweight="bold")
    ax2.annotate("D-Loop", (4.41, 73.2), xytext=(-20, -12), textcoords="offset points", fontsize=8)
    ax2.annotate("v5.2 (K=3)", (4.88, 69.2), xytext=(-28, -12), textcoords="offset points", fontsize=8)

    ax2.set_xlabel(r"Drafter Latency $T_{\mathrm{draft}}$ (ms)")
    ax2.set_ylabel("Wall-Clock Throughput (TPS)")
    ax2.set_title("(b) Draft Latency vs. Wall-Clock TPS (T4 1.5B)")
    ax2.set_xlim(3.1, 5.3)
    ax2.set_ylim(20, 83)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.18), frameon=True)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_pareto_tps_alpha")


def make_fig2_acceptance_decay(out_dir: Path) -> None:
    """Fig 2: Offset-by-offset acceptance curves (A_+1..A_+4)."""
    offsets = np.array([1, 2, 3, 4])
    curves = [
        ("v5.2c B-Fork (K=2, 32k)", [73.3, 43.6, 21.4, 8.2], "#c0392b", "-o", 2.4),
        ("v4.2 1-step (32k)", [69.7, 40.5, 18.6, 6.9], "#2980b9", "--^", 2.0),
        ("D-Loop (K=1, 16k)", [70.0, 35.0, 17.9, 7.6], "#16a085", "-.P", 2.0),
        ("v5.1 Soft-Emb (32k)", [60.6, 28.4, 9.0, 1.5], "#e67e22", ":s", 2.0),
        ("v5.2c + EGGROLL (collapse)", [71.3, 0.0, 0.0, 0.0], "#7f8c8d", "--x", 1.8),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for label, vals, color, fmt, lw in curves:
        ax.plot(offsets, vals, fmt, color=color, linewidth=lw, markersize=6, label=label)

    ax.set_xticks(offsets)
    ax.set_xticklabels([r"$A_{+1}$", r"$A_{+2}$", r"$A_{+3}$", r"$A_{+4}$"])
    ax.set_xlabel("Lookahead Offset")
    ax.set_ylabel("Conditional Acceptance Rate (%)")
    ax.set_title(r"Offset-by-Offset Acceptance Decay ($Q_A=16$, T4 1.5B)")
    ax.set_ylim(-3, 80)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_acceptance_decay")


def make_fig3_telemetry(out_dir: Path) -> None:
    """Fig 3: Mean TTFT, Mean TPOT, and P50/P99 step latency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))

    # Panel (a): TTFT and TPOT
    methods = ["Graphed Q=1", "v4.2 (32k)", "v5.2c (32k)"]
    ttft = [38.82, 41.66, 40.25]
    tpot = [20.36, 12.92, 13.10]
    x = np.arange(len(methods))
    w = 0.34

    b1 = ax1.bar(x - w / 2, ttft, width=w, color="#34495e", label="Mean TTFT (ms)")
    b2 = ax1.bar(x + w / 2, tpot, width=w, color="#c0392b", label="Mean TPOT (ms/tok)")
    ax1.bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
    ax1.bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("(a) Prefill (TTFT) & Per-Token (TPOT) Latency")
    ax1.set_ylim(0, 48)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): P50 / P99 step latency
    spec_methods = ["v4.2 (32k)", "D-Loop K=1 (16k)", "v5.2c (32k)"]
    p50 = [28.8, 29.9, 30.5]
    p99 = [32.1, 32.6, 33.7]
    x2 = np.arange(len(spec_methods))

    b3 = ax2.bar(x2 - w / 2, p50, width=w, color="#2980b9", label="P50 Step (ms)")
    b4 = ax2.bar(x2 + w / 2, p99, width=w, color="#8e44ad", label="P99 Step (ms)")
    ax2.bar_label(b3, fmt="%.1f", padding=2, fontsize=8)
    ax2.bar_label(b4, fmt="%.1f", padding=2, fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(spec_methods)
    ax2.set_ylabel("Step Latency (ms)")
    ax2.set_title("(b) Speculative Step Latency Distribution")
    ax2.set_ylim(0, 40)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_provider_telemetry")


def make_fig4_external_3b(out_dir: Path) -> None:
    """Fig 4: Qwen2.5-3B external suites (HumanEval, GSM8K, MT-Bench, Q_A=16, 32k vocab)."""
    suites = ["HumanEval", "GSM8K", "MT-Bench"]
    x = np.arange(len(suites))
    w = 0.34

    # Exact verified numbers from docs/findings.md Section 10.17
    alpha_v42 = [2.11, 2.36, 1.75]
    alpha_v52c = [2.20, 2.51, 1.85]

    spd_q1_v42 = [1.56, 1.74, 1.32]
    spd_q1_v52c = [1.56, 1.77, 1.32]
    spd_hf_v42 = [2.05, 2.28, 1.72]
    spd_hf_v52c = [2.10, 2.43, 1.80]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    b1 = ax1.bar(x - w / 2, alpha_v42, width=w, color="#2980b9", label="v4.2 Tail (32k)")
    b2 = ax1.bar(x + w / 2, alpha_v52c, width=w, color="#c0392b", label="v5.2c B-Fork K=2, w5 (32k)")
    ax1.bar_label(b1, fmt="%.2f", padding=2, fontsize=8)
    ax1.bar_label(b2, fmt="%.2f", padding=2, fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(suites)
    ax1.set_ylabel(r"Mean Acceptance $\alpha$ (tokens/step)")
    ax1.set_title(r"(a) Acceptance $\alpha$ on Qwen2.5-3B External Suites")
    ax1.set_ylim(0, 2.95)
    ax1.legend(loc="upper right", frameon=True)

    w2 = 0.20
    b3 = ax2.bar(x - 1.5 * w2, spd_q1_v42, width=w2, color="#5dade2", label="v4.2 vs Q=1")
    b4 = ax2.bar(x - 0.5 * w2, spd_q1_v52c, width=w2, color="#e74c3c", label="v5.2c vs Q=1")
    b5 = ax2.bar(x + 0.5 * w2, spd_hf_v42, width=w2, color="#1f618d", label="v4.2 vs HF")
    b6 = ax2.bar(x + 1.5 * w2, spd_hf_v52c, width=w2, color="#922b21", label="v5.2c vs HF")
    for bars in (b3, b4, b5, b6):
        ax2.bar_label(bars, fmt="%.2fx", padding=2, fontsize=6.8, rotation=90)
    ax2.axhline(1.0, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(suites)
    ax2.set_ylabel("Speedup Factor")
    ax2.set_title("(b) Wall-Clock Speedup (vs Q=1 & vs HF)")
    ax2.set_ylim(0, 2.95)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_external_3b")


def make_external_figures(ext_json: Path, out_dir: Path) -> None:
    """Optional Fig 4 & Fig 5 from external evaluation JSON."""
    with ext_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "external_suites" in data:
        suites = data["external_suites"]
        names = list(suites.keys())
        alphas = [suites[k]["alpha"] for k in names]
        tps = [suites[k]["tps"] for k in names]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
        ax1.bar(names, alphas, color="#2980b9")
        ax1.set_ylabel(r"Mean Acceptance $\alpha$")
        ax1.set_title("External Suites: Acceptance")
        ax2.bar(names, tps, color="#c0392b")
        ax2.set_ylabel("Throughput (TPS)")
        ax2.set_title("External Suites: Throughput")
        fig.tight_layout()
        save_fig(fig, out_dir, "fig4_external_suites")

    if "scaling" in data:
        sc = data["scaling"]
        models = list(sc.keys())
        tps_q1 = [sc[m]["q1_tps"] for m in models]
        tps_bfg = [sc[m]["bfg_tps"] for m in models]
        x = np.arange(len(models))
        w = 0.35
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        ax.bar(x - w / 2, tps_q1, width=w, color="#7f8c8d", label="Graphed Q=1")
        ax.bar(x + w / 2, tps_bfg, width=w, color="#c0392b", label="BFG-Diff v5.2c")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylabel("Throughput (TPS)")
        ax.set_title("Model Scaling: 1.5B vs 3B")
        ax.legend()
        fig.tight_layout()
        save_fig(fig, out_dir, "fig5_scaling_1.5b_vs_3b")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BFG-Diff paper figures.")
    parser.add_argument("--out_dir", type=Path, default=Path("paper/figures"))
    parser.add_argument("--ext_json", type=Path, default=None, help="Optional JSON for Fig 4 & Fig 5.")
    args = parser.parse_args()

    setup_style()
    make_fig1_pareto(args.out_dir)
    make_fig2_acceptance_decay(args.out_dir)
    make_fig3_telemetry(args.out_dir)
    make_fig4_external_3b(args.out_dir)

    if args.ext_json is not None and args.ext_json.exists():
        make_external_figures(args.ext_json, args.out_dir)


if __name__ == "__main__":
    main()
