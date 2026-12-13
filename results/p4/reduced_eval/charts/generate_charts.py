#!/usr/bin/env python3
"""Generate presentation-ready PNG charts for P4-04 final closure.

Strictly separates:
1. Full-dataset automatic metrics (n=1,012 devtest items per direction).
2. Reduced-scope measured LLM judge results (gemma-4-26b-a4b-it, 52/60 valid).
3. Mathematical scalability projections & simulated scenarios (not executed).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
REDUCED_DIR = ROOT / "results" / "p4" / "reduced_eval"
OUT_DIR = Path(__file__).resolve().parent


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#1E293B", labelsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def make_chart_1_automatic_metrics() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("white")

    # Verified values from results/p4/beyond_bleu/SCORES.md (n = 1,012 per direction)
    metrics = ["AZ→TR\nBLEU", "AZ→TR\nspBLEU", "AZ→TR\nchrF++", "TR→AZ\nBLEU", "TR→AZ\nspBLEU", "TR→AZ\nchrF++"]
    direct = [12.87, 21.12, 42.38, 11.05, 19.04, 38.63]
    pivot = [12.63, 20.93, 41.93, 10.61, 18.75, 38.15]
    adapter = [12.12, 20.64, 42.45, 11.61, 19.92, 40.01]

    x = np.arange(len(metrics))
    w = 0.25

    c_direct = "#2563EB"   # Blue
    c_pivot = "#D97706"    # Amber
    c_adapter = "#0D9488"  # Teal

    b1 = ax1.bar(x - w, direct, width=w, label="Direct (NLLB-600M)", color=c_direct, edgecolor="white", linewidth=0.6)
    b2 = ax1.bar(x, pivot, width=w, label="English-Pivot (NLLB-600M)", color=c_pivot, edgecolor="white", linewidth=0.6)
    b3 = ax1.bar(x + w, adapter, width=w, label="Direct + LoRA Adapter", color=c_adapter, edgecolor="white", linewidth=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.55, f"{h:.2f}", ha="center", va="bottom", fontsize=6.7, color="#0F172A")

    ax1.axvline(2.5, color="#CBD5E1", linestyle=":", linewidth=1.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9)
    ax1.set_ylabel("Corpus Score (higher is better)", fontsize=10, color="#0F172A")
    ax1.set_ylim(0, 49.5)
    ax1.set_title("A. Corpus Automatic Metrics (Full devtest, n = 1,012 / dir)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    style_axes(ax1)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)

    # Statistical significance callouts (paired bootstrap p-values from SCORES.md)
    ax1.annotate("Direct > Pivot\np = 0.046", xy=(2 - w, 42.38), xytext=(1.45, 45.6),
                 fontsize=7.8, color="#1D4ED8", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.8))
    ax1.annotate("LoRA > Direct\n+1.38 (p < 0.001)", xy=(5 + w, 40.01), xytext=(4.85, 44.8),
                 fontsize=7.8, color="#0F766E", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8))

    # Panel B: Lost number % (lower is better)
    dirs = ["AZ → TR\n(n = 1,012)", "TR → AZ\n(n = 1,012)"]
    ln_direct = [0.89, 1.58]
    ln_pivot = [1.78, 2.17]
    ln_adapter = [0.89, 0.89]
    x2 = np.arange(len(dirs))
    w2 = 0.24

    l1 = ax2.bar(x2 - w2, ln_direct, width=w2, label="Direct", color=c_direct, edgecolor="white", linewidth=0.6)
    l2 = ax2.bar(x2, ln_pivot, width=w2, label="English-Pivot", color=c_pivot, edgecolor="white", linewidth=0.6)
    l3 = ax2.bar(x2 + w2, ln_adapter, width=w2, label="Direct + LoRA", color=c_adapter, edgecolor="white", linewidth=0.6)

    for bars in (l1, l2, l3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, color="#0F172A")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(dirs, fontsize=9.5)
    ax2.set_ylabel("Items Dropping a Source Digit % (lower is better)", fontsize=9.5, color="#0F172A")
    ax2.set_ylim(0, 2.75)
    ax2.set_title("B. Digit-Loss Rate (Full devtest, n = 1,012 / dir)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    style_axes(ax2)
    ax2.annotate("2.0× digit loss\nvia English pivot", xy=(0, 1.78), xytext=(0.18, 2.35),
                 fontsize=8.2, color="#B45309", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9))

    fig.suptitle("Full-Dataset Automatic Evaluation (Frozen FLORES-200 devtest — Separate from Reduced LLM Judge PoC)",
                 fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out = OUT_DIR / "01_full_dataset_automatic_metrics.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_chart_2_reduced_judge() -> Path:
    summary = json.loads((REDUCED_DIR / "analysis" / "matched_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel A: Coverage & Failure Breakdown per Round (Target = 10 per round)
    labels = ["AZ→TR\nR1", "AZ→TR\nR2", "AZ→TR\nR3", "TR→AZ\nR1", "TR→AZ\nR2", "TR→AZ\nR3"]
    valid_cache = np.array([10, 0, 0, 0, 0, 0])
    valid_live = np.array([0, 10, 7, 9, 9, 7])
    miss_503 = np.array([0, 0, 3, 1, 0, 2])      # 503 retries + circuit breaker / un-dispatched
    miss_json = np.array([0, 0, 0, 0, 1, 1])     # ResponseValidationError truncated JSON

    x = np.arange(len(labels))
    w = 0.56
    ax1.bar(x, valid_cache, width=w, label="Valid (Reused Cache)", color="#0284C7")
    ax1.bar(x, valid_live, width=w, bottom=valid_cache, label="Valid (Live API)", color="#16A34A")
    ax1.bar(x, miss_503, width=w, bottom=valid_cache + valid_live, label="Missing: HTTP 503 / Circuit Breaker", color="#DC2626")
    ax1.bar(x, miss_json, width=w, bottom=valid_cache + valid_live + miss_503, label="Missing: Truncated JSON (256-tok cap)", color="#F59E0B")

    totals_valid = valid_cache + valid_live
    for i, val in enumerate(totals_valid):
        ax1.text(x[i], 10.25, f"{val}/10", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")

    ax1.axvline(2.5, color="#CBD5E1", linestyle=":", linewidth=1.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 11.8)
    ax1.set_yticks([0, 2, 4, 6, 8, 10])
    ax1.set_ylabel("Items per Round (Target = 10)", fontsize=10, color="#0F172A")
    ax1.set_title("A. Execution Coverage & Failure Modes (52/60 = 86.7%)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    style_axes(ax1)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=8.4)

    # Panel B: Matched-Denominator Agreement Rates (Normalized to R1 Candidate Order)
    az = summary["azj_tur"]
    tr = summary["tur_azj"]

    pair_labels = [
        f"R1 ↔ R2\n(Order Swap)",
        f"R1 ↔ R3\n(Ref Added)",
        f"R2 ↔ R3\n(Swap + Ref)",
        f"3-Round\nUnanimous",
    ]
    az_rates = [
        az["r1_vs_r2_matched"]["all_four_category"]["rate"] * 100,
        az["r1_vs_r3_matched"]["all_four_category"]["rate"] * 100,
        az["r2_vs_r3_matched"]["all_four_category"]["rate"] * 100,
        (az["three_round_complete_summary"]["unanimous_non_review"] / az["three_round_complete_summary"]["n"]) * 100,
    ]
    az_denoms = [
        f"8/{az['r1_vs_r2_matched']['examples']}",
        f"7/{az['r1_vs_r3_matched']['examples']}",
        f"5/{az['r2_vs_r3_matched']['examples']}",
        f"5/{az['three_round_complete_summary']['n']}",
    ]
    tr_rates = [
        tr["r1_vs_r2_matched"]["all_four_category"]["rate"] * 100,
        tr["r1_vs_r3_matched"]["all_four_category"]["rate"] * 100,
        tr["r2_vs_r3_matched"]["all_four_category"]["rate"] * 100,
        (tr["three_round_complete_summary"]["unanimous_non_review"] / tr["three_round_complete_summary"]["n"]) * 100,
    ]
    tr_denoms = [
        f"6/{tr['r1_vs_r2_matched']['examples']}",
        f"6/{tr['r1_vs_r3_matched']['examples']}",
        f"6/{tr['r2_vs_r3_matched']['examples']}",
        f"5/{tr['three_round_complete_summary']['n']}",
    ]

    x2 = np.arange(len(pair_labels))
    w2 = 0.34
    bars_az = ax2.bar(x2 - w2 / 2, az_rates, width=w2, label="AZ → TR (27/30 valid)", color="#2563EB")
    bars_tr = ax2.bar(x2 + w2 / 2, tr_rates, width=w2, label="TR → AZ (25/30 valid)", color="#7C3AED")

    for bar, denom in zip(bars_az, az_denoms):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%\n({denom})", ha="center", va="bottom", fontsize=8.0, color="#1E3A8A")
    for bar, denom in zip(bars_tr, tr_denoms):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%\n({denom})", ha="center", va="bottom", fontsize=8.0, color="#4C1D95")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(pair_labels, fontsize=9)
    ax2.set_ylim(0, 120)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Matched-ID Agreement % (R1-Normalized)", fontsize=9.5, color="#0F172A")
    ax2.set_title("B. Cross-Round Agreement (Matched IDs Only, No Imputation)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    style_axes(ax2)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=8.8)

    fig.suptitle(
        "Reduced-Scope Measured LLM Judge Results (gemma-4-26b-a4b-it, Free Tier, $0) — 0/52 Ties/Reviews; 4 R1↔R2 Reversals Flagged",
        fontsize=11.6, fontweight="bold", color="#0F172A", y=0.98
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])

    out = OUT_DIR / "02_reduced_judge_coverage_and_consistency.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_chart_3_scalability() -> Path:
    proj = json.loads((REDUCED_DIR / "scalability_projections.json").read_text(encoding="utf-8"))
    rows = proj["projections"]

    scales = [f"{r['examples']:,}\n({r['judgments_3_rounds']:,} j.)" for r in rows]
    x = np.arange(len(scales))

    opt_h = [r["scenarios"]["optimistic_simulated"]["estimated_wall_clock_hours"] for r in rows]
    obs_h = [r["scenarios"]["observed_extrapolated"]["estimated_wall_clock_hours"] for r in rows]
    pes_h = [r["scenarios"]["pessimistic_simulated"]["estimated_wall_clock_hours"] for r in rows]

    opt_att = [r["scenarios"]["optimistic_simulated"]["estimated_api_attempts"] for r in rows]
    obs_att = [r["scenarios"]["observed_extrapolated"]["estimated_api_attempts"] for r in rows]
    pes_att = [r["scenarios"]["pessimistic_simulated"]["estimated_api_attempts"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3))
    fig.patch.set_facecolor("white")

    c_opt = "#16A34A"
    c_obs = "#2563EB"
    c_pes = "#DC2626"

    # Panel A: Wall-clock hours
    ax1.plot(x, opt_h, marker="o", lw=2.2, color=c_opt, label="Optimistic (Simulated: 5% 503, 11.5 j/min)")
    ax1.plot(x, obs_h, marker="s", lw=2.5, color=c_obs, label="Observed (Projected: 43.4% 503, 4.21 j/min)")
    ax1.plot(x, pes_h, marker="^", lw=2.2, color=c_pes, label="Pessimistic (Simulated: 60% 503, 2.0 j/min)")
    ax1.fill_between(x, opt_h, pes_h, color="#94A3B8", alpha=0.14)
    ax1.axhline(24.0, color="#64748B", linestyle="--", linewidth=1.2)
    ax1.text(0.05, 24.9, "24-hour wall-clock mark", fontsize=8.3, color="#475569")

    for xi, yh in zip(x, obs_h):
        xy = (14, 10) if xi == 1 else (0, 7)
        ax1.annotate(f"{yh:.2f}h", (xi, yh), textcoords="offset points", xytext=xy, ha="center", fontsize=8.2, color="#1E3A8A", fontweight="bold")
    ax1.annotate(f"{pes_h[-1]:.1f}h", (x[-1], pes_h[-1]), textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=8.3, color="#991B1B")
    ax1.annotate(f"{opt_h[-1]:.1f}h", (x[-1], opt_h[-1]), textcoords="offset points", xytext=(-4, -14), ha="right", fontsize=8.3, color="#166534")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scales, fontsize=8.8)
    ax1.set_ylabel("Estimated Wall-Clock Duration (Hours)", fontsize=10, color="#0F172A")
    ax1.set_ylim(0, 56)
    ax1.set_title("A. Projected Execution Time vs. Dataset Scale", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    style_axes(ax1)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2)

    # Panel B: Cumulative API attempts vs 14,400 RPD quota
    w = 0.25
    ax2.bar(x - w, opt_att, width=w, color=c_opt, label="Optimistic (Simulated)")
    ax2.bar(x, obs_att, width=w, color=c_obs, label="Observed (Projected)")
    ax2.bar(x + w, pes_att, width=w, color=c_pes, label="Pessimistic (Simulated)")
    ax2.axhline(14400, color="#B91C1C", linestyle="--", linewidth=1.4)
    ax2.text(1.6, 13650, "Free-Tier Daily Cap: 14,400 RPD", fontsize=8.5, color="#B91C1C", fontweight="bold", ha="center")

    for xi, ya in zip(x, obs_att):
        if ya >= 500:
            ax2.text(xi, ya + 220, f"{ya:,}", ha="center", va="bottom", fontsize=7.8, color="#1E3A8A", fontweight="bold")
    ax2.text(x[-1] + w, pes_att[-1] + 220, f"{pes_att[-1]:,}\n(2 days)", ha="center", va="bottom", fontsize=7.8, color="#991B1B", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(scales, fontsize=8.8)
    ax2.set_ylabel("Estimated Cumulative API Attempts (incl. 503 retries)", fontsize=9.5, color="#0F172A")
    ax2.set_ylim(0, 17500)
    ax2.set_title("B. Projected API Attempts vs. 14,400 RPD Free-Tier Quota", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    style_axes(ax2)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Mathematical Scalability Projections & Simulated Scenarios (Based on 58 Measured Gemma-4-26B Judgments — NOT Executed Benchmarks)",
        fontsize=11.3, fontweight="bold", color="#0F172A", y=0.98
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out = OUT_DIR / "03_scalability_projections.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        make_chart_1_automatic_metrics(),
        make_chart_2_reduced_judge(),
        make_chart_3_scalability(),
    ]
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
