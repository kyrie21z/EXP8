#!/usr/bin/env python3
"""
Batch 3: Model Stability & Final Selection figures (3-22 to 3-26).

Figures:
  3-22: Desklib 5-fold pairwise agreement heatmap
  3-23: Desklib 5-fold vote count distribution
  3-24: LSVC-Cfg9 5-fold pairwise agreement heatmap
  3-25: LSVC-Cfg9 5-fold vote count distribution
  3-26: Desklib vs LSVC-Cfg9 stability comparison

Usage:
    conda run -n datasci python scripts/exp8_chapter3_batch3_stability_figures.py
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch3_stability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Chinese font ──
import matplotlib.font_manager as fm
font_candidates = [
    "Microsoft YaHei", "Noto Sans CJK SC",
    "WenQuanYi Micro Hei", "SimHei", "AR PL UMing CN",
]
chinese_font = None
for fname in font_candidates:
    matches = [f for f in fm.fontManager.ttflist if f.name == fname]
    if matches:
        chinese_font = matches[0]; break
if chinese_font is None:
    chinese_font = fm.FontProperties()
FONT_FAMILY = chinese_font.name if chinese_font.name else "sans-serif"
print(f"Using font: {FONT_FAMILY}")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, "DejaVu Sans", "Arial"],
    "font.size": 12,
    "axes.unicode_minus": False,
    "text.usetex": False,
})

DPI = 300

# ── Color constants ──
TITLE_CLR  = "#222222"
AXIS_CLR   = "#222222"
TICK_CLR   = "#333333"
ANNOT_CLR  = "#222222"
BAR_DARK   = "#1F4E79"
BAR_MED    = "#5B9BD5"
BAR_LIGHT  = "#8DB4D8"
BAR_RED    = "#C00000"
BAR_WARN   = "#E07030"

# Data paths
DESKLIB_CONSISTENCY = BASE_DIR / "outputs/exp8_step4_final_prediction/desklib_internal_consistency"
LSVC_CONSISTENCY    = BASE_DIR / "outputs/exp8_step44_lsvc_internal_consistency"


def style_axes(ax):
    ax.tick_params(axis="both", which="both", length=0, labelcolor=TICK_CLR, labelsize=11)
    ax.grid(False)
    sns.despine(left=True, bottom=True)


def set_title(fig, text):
    fig.suptitle(text, fontsize=16, x=0.5, ha="center", color=TITLE_CLR, weight="bold")


# ══════════════════════════════════════════════════════════════
# FIG 3-22: Desklib Pairwise Agreement Heatmap
# ══════════════════════════════════════════════════════════════
def fig_3_22():
    sns.set_theme(font_scale=1.0, style="white", font=FONT_FAMILY)

    df = pd.read_csv(DESKLIB_CONSISTENCY / "fold_pairwise_agreement.csv", index_col=0)
    df.index = [f"Fold {i}" for i in range(5)]
    df.columns = [f"Fold {i}" for i in range(5)]

    # Convert to percentage
    mat = df.values * 100

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=DPI)
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)

    # Annotate each cell
    for i in range(5):
        for j in range(5):
            val = mat[i, j]
            # White text on dark cells, dark on light
            clr = "white" if val < 40 else "#222222"
            ax.text(j, i, f"{val:.2f}%", ha="center", va="center",
                    fontsize=11, color=clr, weight="bold")

    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels([f"Fold {i}" for i in range(5)], fontsize=11, color=TICK_CLR)
    ax.set_yticklabels([f"Fold {i}" for i in range(5)], fontsize=11, color=TICK_CLR)
    ax.set_xlabel("Fold", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylabel("Fold", fontsize=13, labelpad=8, color=AXIS_CLR)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("一致率（%）", fontsize=12, color=AXIS_CLR)
    cbar.ax.tick_params(labelsize=10, length=0, labelcolor=TICK_CLR)

    ax.tick_params(axis="both", which="both", length=0)
    set_title(fig, "Desklib 5折模型预测一致率热力图")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_22_desklib_pairwise_agreement_heatmap.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-22: Desklib pairwise heatmap — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-23: Desklib Vote Count Distribution
# ══════════════════════════════════════════════════════════════
def fig_3_23():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)

    # Data from CSV + report (vote=0 and vote=5 confirmed as 0 in report)
    votes = [0, 1, 2, 3, 4, 5]
    counts = [0, 3334, 9596, 7062, 8, 0]
    total = 20000

    fig, ax = plt.subplots(figsize=(10, 6), dpi=DPI)

    # Color logic: boundary samples (2,3) in warning orange, extremes in blue
    colors = []
    for v in votes:
        if v in (2, 3):
            colors.append(BAR_WARN)
        elif v in (0, 5):
            colors.append(BAR_DARK)
        else:
            colors.append(BAR_MED)

    bars = ax.bar(votes, counts, width=0.6, color=colors, edgecolor="white",
                  linewidth=0.5, zorder=3)

    # Annotations: count + percentage
    for v, c in zip(votes, counts):
        pct = 100 * c / total
        if c > 0:
            ax.text(v, c + 120, f"{c}\n({pct:.1f}%)", ha="center", va="bottom",
                    fontsize=10, color=ANNOT_CLR, weight="medium")
        else:
            ax.text(v, 120, "0\n(0.0%)", ha="center", va="bottom",
                    fontsize=10, color=TICK_CLR, weight="normal")

    # Insight annotation
    ax.text(0.98, 0.92,
            "大量样本集中在 2/3 票边界，\n说明投票结果对单个 fold 变化敏感",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=TICK_CLR, style="italic",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="lightgrey", pad=6))

    ax.set_xticks(votes)
    ax.set_xticklabels([str(v) for v in votes], fontsize=12, color=TICK_CLR)
    ax.set_xlabel("AI票数", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylabel("测试样本数", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylim(0, max(counts) * 1.18)

    style_axes(ax)
    set_title(fig, "Desklib 5折投票数量分布")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_23_desklib_vote_count_distribution.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-23: Desklib vote count distribution — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-24: LSVC-Cfg9 Pairwise Agreement Heatmap
# ══════════════════════════════════════════════════════════════
def fig_3_24():
    sns.set_theme(font_scale=1.0, style="white", font=FONT_FAMILY)

    df = pd.read_csv(LSVC_CONSISTENCY / "lsvc_pairwise_agreement.csv", index_col=0)
    df.index = [f"Fold {i}" for i in range(5)]
    df.columns = [f"Fold {i}" for i in range(5)]

    mat = df.values * 100

    # Local color scale: 99.5–100
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=DPI)
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=99.5, vmax=100)

    for i in range(5):
        for j in range(5):
            val = mat[i, j]
            clr = "white" if val < 99.65 else "#222222"
            ax.text(j, i, f"{val:.2f}%", ha="center", va="center",
                    fontsize=11, color=clr, weight="bold")

    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels([f"Fold {i}" for i in range(5)], fontsize=11, color=TICK_CLR)
    ax.set_yticklabels([f"Fold {i}" for i in range(5)], fontsize=11, color=TICK_CLR)
    ax.set_xlabel("Fold", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylabel("Fold", fontsize=13, labelpad=8, color=AXIS_CLR)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("一致率（%）\n（局部色阶 99.5–100）", fontsize=11, color=AXIS_CLR)
    cbar.ax.tick_params(labelsize=10, length=0, labelcolor=TICK_CLR)

    ax.tick_params(axis="both", which="both", length=0)
    set_title(fig, "LSVC-Cfg9 5折模型预测一致率热力图")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_24_lsvc_pairwise_agreement_heatmap.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-24: LSVC pairwise heatmap — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-25: LSVC-Cfg9 Vote Count Distribution
# ══════════════════════════════════════════════════════════════
def fig_3_25():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)

    votes = [0, 1, 2, 3, 4, 5]
    counts = [12807, 45, 31, 19, 25, 7073]
    total = 20000

    fig, ax = plt.subplots(figsize=(10, 6), dpi=DPI)

    colors = []
    for v in votes:
        if v in (0, 5):
            colors.append(BAR_DARK)
        elif v in (2, 3):
            colors.append(BAR_WARN)
        else:
            colors.append(BAR_MED)

    ax.bar(votes, counts, width=0.6, color=colors, edgecolor="white",
           linewidth=0.5, zorder=3)

    for v, c in zip(votes, counts):
        pct = 100 * c / total
        ax.text(v, c + 180, f"{c}\n({pct:.1f}%)", ha="center", va="bottom",
                fontsize=10, color=ANNOT_CLR, weight="medium")

    ax.text(0.98, 0.92,
            "绝大多数样本集中在 0 票或 5 票，\n说明 fold 预测高度稳定",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=TICK_CLR, style="italic",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="lightgrey", pad=6))

    ax.set_xticks(votes)
    ax.set_xticklabels([str(v) for v in votes], fontsize=12, color=TICK_CLR)
    ax.set_xlabel("AI票数", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylabel("测试样本数", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylim(0, max(counts) * 1.18)

    style_axes(ax)
    set_title(fig, "LSVC-Cfg9 5折投票数量分布")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_25_lsvc_vote_count_distribution.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-25: LSVC vote count distribution — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-26: Desklib vs LSVC-Cfg9 Stability Comparison
# ══════════════════════════════════════════════════════════════
def fig_3_26():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)

    metrics = ["平均fold\n一致率", "强一致样本\n占比", "边界样本\n占比"]
    desklib_vals  = [43.34, 0.00, 83.29]
    lsvc_vals     = [99.71, 99.40, 0.25]

    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=DPI)

    x = np.arange(len(metrics))
    width = 0.30

    b1 = ax.bar(x - width/2, desklib_vals, width, color=BAR_WARN,
                edgecolor="white", linewidth=0.5, label="Desklib", zorder=3)
    b2 = ax.bar(x + width/2, lsvc_vals, width, color=BAR_DARK,
                edgecolor="white", linewidth=0.5, label="LSVC-Cfg9", zorder=3)

    # Annotations
    for bars, vals in [(b1, desklib_vals), (b2, lsvc_vals)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.0,
                    f"{v:.2f}%", ha="center", va="bottom",
                    fontsize=10.5, color=ANNOT_CLR, weight="medium")

    # Note about "边界样本占比" — placed above bars, away from all value labels
    ax.annotate("Desklib 边界样本占比高\n投票结果更不稳定",
                xy=(2 - width/2, desklib_vals[2]),
                xytext=(1.0, 112),
                fontsize=9, color=BAR_WARN, ha="center",
                arrowprops=dict(arrowstyle="->", color=BAR_WARN, lw=0.8),
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="lightgrey", pad=4))

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11, color=TICK_CLR)
    ax.set_ylabel("比例（%）", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylim(0, 115)

    ax.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="lightgrey",
              labelcolor=TICK_CLR, loc="upper right", fontsize=11)

    style_axes(ax)
    ax.patch.set_edgecolor("lightgrey"); ax.patch.set_linewidth(0.8)
    set_title(fig, "Desklib 与 LSVC-Cfg9 测试集稳定性对比")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_26_stability_comparison_desklib_vs_lsvc.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-26: Stability comparison — saved")


# ══════════════════════════════════════════════════════════════
# INDEX
# ══════════════════════════════════════════════════════════════
def write_index():
    idx = [
        ("3-22", "Desklib 5折模型预测一致率热力图",
         "figure_3_22_desklib_pairwise_agreement_heatmap.png",
         "3.8.1", "热力图", "fold_pairwise_agreement.csv", "generated",
         ""),
        ("3-23", "Desklib 5折投票数量分布",
         "figure_3_23_desklib_vote_count_distribution.png",
         "3.8.2", "柱状图", "vote_count_distribution.csv", "generated",
         "边界样本 (2/3票) 橙色突出"),
        ("3-24", "LSVC-Cfg9 5折模型预测一致率热力图",
         "figure_3_24_lsvc_pairwise_agreement_heatmap.png",
         "3.8.3", "热力图", "lsvc_pairwise_agreement.csv", "generated",
         "局部色阶 99.5–100%"),
        ("3-25", "LSVC-Cfg9 5折投票数量分布",
         "figure_3_25_lsvc_vote_count_distribution.png",
         "3.8.4", "柱状图", "lsvc_vote_count_distribution.csv", "generated",
         "强一致样本 (0/5票) 深蓝突出"),
        ("3-26", "Desklib 与 LSVC-Cfg9 测试集稳定性对比",
         "figure_3_26_stability_comparison_desklib_vs_lsvc.png",
         "3.8.5", "分组柱状图", "一致性报告摘要", "generated",
         "Desklib 边界样本占比高=不稳定；LSVC 更可靠"),
    ]
    pd.DataFrame(idx, columns=[
        "figure_id","title","filename","section","chart_type",
        "source_data","status","notes",
    ]).to_csv(OUTPUT_DIR / "figures_index.csv", index=False)
    print("  ✓ Index saved")


# ══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("Batch 3: Stability Figures (3-22 to 3-26)")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)
    fig_3_22()
    fig_3_23()
    fig_3_24()
    fig_3_25()
    fig_3_26()
    write_index()
    print("\nFiles:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.is_file():
            print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
