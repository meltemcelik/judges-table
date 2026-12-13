"""Chart 04: route preference by rater (decoded) and number loss by route, from results/p4/error_audit.

Usage (needs matplotlib + numpy, not in the project .venv):
    python results/p4/reduced_eval/charts/generate_chart_04.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
AUDIT = ROOT / "results/p4/error_audit"
OUT = Path(__file__).resolve().parent / "04_route_preference_and_number_loss.png"

C_DIRECT, C_PIVOT = "#2563EB", "#D97706"  # same entity colors as charts 01-02
C_TIE, C_REVIEW = "#94A3B8", "#E2E8F0"
INK, INK_2, AXIS = "#0F172A", "#475569", "#94A3B8"
DIRS = {"azj_tur": "AZ→TR", "tur_azj": "TR→AZ"}
RATERS = [("round1", "Gemma R1 (blind)"), ("round2", "Gemma R2 (A/B swapped)"),
          ("round3", "Gemma R3 (+reference)"), ("team", "Team review (non-blind)")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=9)


def main():
    decoded = json.loads((AUDIT / "route_decoded_judgments.json").read_text(encoding="utf-8"))
    screen = json.loads((AUDIT / "error_screen.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # A. decoded route preference: horizontal stacked counts, 2px white gaps between segments
    rows, y = [], 0
    for d, dl in DIRS.items():
        for key, name in RATERS:
            rows.append((y, f"{dl} · {name}", decoded[d]["counts"][key]))
            y += 1
        y += 0.6
    segs = [("direct", C_DIRECT, None), ("tie", C_TIE, None), ("review", C_REVIEW, "///"), ("pivot", C_PIVOT, None)]
    for yy, _, c in rows:
        left = 0
        for k, col, hatch in segs:
            v = c.get(k, 0)
            if v:
                ax1.barh(yy, v, left=left, height=0.72, color=col, edgecolor="white", linewidth=2, hatch=hatch)
                ax1.text(left + v / 2, yy, str(v), ha="center", va="center", fontsize=8.5,
                         color="white" if k in ("direct", "pivot") else INK)
                left += v
        ax1.text(left + 0.15, yy, f"n = {left}", va="center", fontsize=8, color=INK_2)
    ax1.set_yticks([r[0] for r in rows])
    ax1.set_yticklabels([r[1] for r in rows], fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.5)
    ax1.set_xlabel("Items (matched calibration subset)", fontsize=9.5, color=INK)
    ax1.set_title("A. Which route wins? Judge vs. team, routes decoded after all judgments",
                  fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    style(ax1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, hatch=h, ec="white") for _, col, h in segs]
    ax1.legend(handles, ["direct", "tie", "review", "pivot"], frameon=False, ncol=4, fontsize=8.6,
               loc="lower center", bbox_to_anchor=(0.45, -0.2))

    # B. lost numbers per route; pivot split by the step where the number disappeared
    import numpy as np

    x = np.arange(len(DIRS))
    w = 0.34
    direct = [screen[d]["counts"]["lost_number_direct"] for d in DIRS]
    s1 = [screen[d]["pivot_number_loss_by_step"].get("step1_source_to_english", 0) for d in DIRS]
    s2 = [screen[d]["pivot_number_loss_by_step"].get("step2_english_to_target", 0) for d in DIRS]
    ax2.bar(x - w / 2 - 0.01, direct, w, color=C_DIRECT, label="direct")
    ax2.bar(x + w / 2 + 0.01, s1, w, color=C_PIVOT, label="pivot: lost in step 1 (→ English)")
    ax2.bar(x + w / 2 + 0.01, s2, w, bottom=s1, color=C_PIVOT, alpha=0.45, hatch="///",
            edgecolor="white", linewidth=2, label="pivot: lost in step 2 (English →)")
    for i in range(len(DIRS)):
        ax2.text(x[i] - w / 2 - 0.01, direct[i] + 0.4, str(direct[i]), ha="center", fontsize=9, color=INK)
        ax2.text(x[i] + w / 2 + 0.01, s1[i] + s2[i] + 0.4, f"{s1[i] + s2[i]}  ({s1[i]} + {s2[i]})",
                 ha="center", fontsize=9, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{v}\n(n = {screen[d]['items']:,})" for d, v in DIRS.items()], fontsize=9.5)
    ax2.set_ylabel("Items losing a source number", fontsize=9.5, color=INK)
    ax2.set_ylim(0, max(a + b for a, b in zip(s1, s2)) * 1.3)
    ax2.set_title("B. Lost numbers by route (digits or spelled out)",
                  fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=AXIS)
    ax2.set_axisbelow(True)
    style(ax2)
    ax2.legend(frameon=False, fontsize=8.4, loc="upper left")

    fig.suptitle("P4-06 Error Audit: route preference is fragile; the pivot loses more numbers",
                 fontsize=12.5, fontweight="bold", color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=3)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
