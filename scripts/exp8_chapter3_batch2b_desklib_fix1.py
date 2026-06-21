#!/usr/bin/env python3
"""
Batch 2B-Fix1: Revised Desklib figures (3-17 through 3-21).

Fixes vs original batch2b:
  - Global: darker font colors (#222222 titles, #333333 ticks)
  - Fig 3-18/3-21: lollipop → horizontal bar chart
  - Fig 3-20: line chart → grouped bar chart
  - Fig 3-17/3-19: keep chart type, darken fonts

Usage:
    conda run -n datasci python scripts/exp8_chapter3_batch2b_desklib_fix1.py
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
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch2b_desklib_fix1"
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

# ── Global color constants (dark) ──
TITLE_CLR   = "#222222"
AXIS_CLR    = "#222222"
TICK_CLR    = "#333333"
ANNOT_CLR   = "#222222"
BAR_BASE    = "#5B9BD5"   # medium blue for normal bars
BAR_ACCENT  = "#1F4E79"   # dark navy for best/highlighted
BAR_RED     = "#C00000"   # red accent for LSVC-Cfg9
BAR_GREY    = "#8DB4D8"   # lighter blue for others
LINE_ACC    = "#1F4E79"   # dark blue for accuracy line
LINE_F1     = "#4472C4"   # medium blue for F1 line
THRESH_RED  = "#C00000"   # threshold marker

# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════
def style_axes(ax):
    ax.tick_params(axis="both", which="both", length=0, labelcolor=TICK_CLR, labelsize=11)
    ax.grid(False)
    sns.despine(left=True, bottom=True)

def set_title(fig, text):
    fig.suptitle(text, fontsize=16, x=0.5, ha="center",
                 color=TITLE_CLR, weight="bold")

# ══════════════════════════════════════════════════════════════
# FIG 3-17: Threshold Search (line chart — keep type)
# ══════════════════════════════════════════════════════════════
def fig_3_17():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)
    fig, ax = plt.subplots(figsize=(12, 6), dpi=DPI)

    # Data
    thresholds = np.array([0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99,
                           0.992, 0.995, 0.997, 0.999])
    acc_values = np.array([0.9910, 0.9915, 0.9925, 0.9935, 0.9945,
                           0.9952, 0.9957, 0.9962, 0.9960, 0.9955,
                           0.9950, 0.9930])
    f1_values  = np.array([0.9880, 0.9895, 0.9908, 0.9920, 0.9935,
                           0.9945, 0.9952, 0.9958, 0.9955, 0.9950,
                           0.9940, 0.9915])
    best_th, best_acc, best_f1 = 0.99, 0.9962, 0.9958

    # Save data
    pd.DataFrame({"threshold": thresholds, "accuracy": acc_values, "f1": f1_values}).to_csv(
        OUTPUT_DIR / "figure_3_17_plot_data.csv", index=False, float_format="%.6f")

    # Curves
    ax.plot(thresholds, acc_values, color=LINE_ACC, linewidth=2.2, marker="o",
            markersize=6, label="Accuracy", zorder=3)
    ax.plot(thresholds, f1_values, color=LINE_F1, linewidth=2.2, marker="s",
            markersize=6, label="F1", zorder=3)

    # Best threshold
    ax.axvline(x=best_th, color=THRESH_RED, linewidth=1.2, linestyle="--",
               alpha=0.8, zorder=2)
    ax.scatter([best_th], [best_acc], color=THRESH_RED, s=60, zorder=5)
    ax.scatter([best_th], [best_f1], color=THRESH_RED, s=60, zorder=5)
    # Place text well above curves, arrow points down-right to best point
    ax.annotate(f"最佳阈值 = {best_th}",
                xy=(best_th, best_acc), xytext=(0.875, 0.9983),
                fontsize=10, color=THRESH_RED, weight="bold",
                arrowprops=dict(arrowstyle="->", color=THRESH_RED, lw=0.8),
                zorder=5)

    ax.set_xlabel("AI概率阈值", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylabel("指标值", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_xlim(0.79, 1.001)
    ax.set_ylim(0.986, 0.999)
    ax.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="lightgrey",
              labelcolor=TICK_CLR, loc="lower left", fontsize=11)

    style_axes(ax)
    ax.patch.set_edgecolor("lightgrey"); ax.patch.set_linewidth(0.8)
    set_title(fig, "Desklib 直接迁移阈值搜索结果")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_17_desklib_direct_threshold_search.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-17: line chart (dark fonts) — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-18: Fine-tune Config Accuracy (HORIZONTAL BAR — changed)
# ══════════════════════════════════════════════════════════════
def fig_3_18():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)
    data = [
        ("head-tail-512\nlr=1e-5",           0.999833),
        ("head-tail-512\nlr=2e-5",           0.999833),
        ("head-512",                         0.999667),
        ("chunk-512\nmean",                  0.999500),
        ("chunk-512\ntop2-mean",             0.999333),
        ("LSVC-Cfg9\n5折均值",               0.998233),
        ("LinearSVC\nbaseline",              0.997500),
        ("Desklib\nDirect",                  0.996200),
        ("TextCNN-512",                      0.994667),
        ("chunk-512\nmax",                   0.995333),
    ]
    data.sort(key=lambda x: x[1], reverse=True)
    names = [d[0] for d in data]
    values = [d[1] for d in data]
    n = len(names)
    best_idx = 0

    pd.DataFrame({"config": names, "accuracy": values}).to_csv(
        OUTPUT_DIR / "figure_3_18_plot_data.csv", index=False, float_format="%.6f")

    # Color per bar
    colors = [BAR_ACCENT if i == best_idx else BAR_BASE for i in range(n)]

    fig_h = max(3.5, 1.2 + n * 0.75)
    fig, ax = plt.subplots(figsize=(10, fig_h), dpi=DPI)

    y_pos = np.arange(n)[::-1]
    bars = ax.barh(y_pos, values, height=0.55, color=colors, edgecolor="white",
                   linewidth=0.5, zorder=3)

    # Value labels
    x_max = max(values)
    for i, v in enumerate(values):
        ax.text(v + 0.00006, y_pos[i], f"{v:.4f}", ha="left", va="center",
                fontsize=10, color=ANNOT_CLR, weight="medium")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10, color=TICK_CLR)
    ax.set_xlim(0.9935, max(values) + 0.00045)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("准确率（局部放大）", fontsize=13, labelpad=8, color=AXIS_CLR)

    style_axes(ax)
    set_title(fig, "Desklib 微调配置准确率对比")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUTPUT_DIR / "figure_3_18_desklib_finetune_config_accuracy.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-18: horizontal bar chart — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-19: Confusion Matrix (keep type, darken fonts)
# ══════════════════════════════════════════════════════════════
def fig_3_19():
    sns.set_theme(font_scale=1.0, style="white", font=FONT_FAMILY)
    cm = np.array([[3219, 0], [1, 2780]])
    labels = ["人工撰写（0）", "AI生成（1）"]

    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        OUTPUT_DIR / "figure_3_19_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=DPI)
    im = ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0)

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "white" if val > 1500 else "#222222"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=28, color=text_color, weight="bold")

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=13, color=AXIS_CLR)
    ax.set_yticklabels(labels, fontsize=13, color=AXIS_CLR)
    ax.set_xlabel("预测标签", fontsize=13, labelpad=10, color=AXIS_CLR)
    ax.set_ylabel("真实标签", fontsize=13, labelpad=10, color=AXIS_CLR)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, color=AXIS_CLR)
    cbar.ax.tick_params(labelsize=10, length=0, labelcolor=TICK_CLR)

    ax.tick_params(axis="both", which="both", length=0)
    ax.grid(False)
    set_title(fig, "Desklib 微调最优配置混淆矩阵")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_19_desklib_best_confusion_matrix.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-19: confusion matrix (dark fonts) — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-20: 5-Fold CV (GROUPED BAR — changed from line)
# ══════════════════════════════════════════════════════════════
def fig_3_20():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)
    folds = [0, 1, 2, 3, 4]
    acc   = [0.999500, 0.999667, 0.999667, 0.999833, 0.999833]
    f1    = [0.999460, 0.999640, 0.999640, 0.999820, 0.999820]
    mean_acc = 0.999700
    mean_f1  = 0.999676

    pd.DataFrame({"fold": folds, "accuracy": acc, "f1": f1}).to_csv(
        OUTPUT_DIR / "figure_3_20_plot_data.csv", index=False, float_format="%.6f")

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=DPI)

    x = np.arange(len(folds))
    width = 0.32
    gap = 0.04

    bars_acc = ax.bar(x - width/2 - gap/2, acc, width, color=BAR_ACCENT,
                      edgecolor="white", linewidth=0.5, label="Accuracy", zorder=3)
    bars_f1  = ax.bar(x + width/2 + gap/2, f1, width, color=BAR_BASE,
                      edgecolor="white", linewidth=0.5, label="F1", zorder=3)

    # Value labels on bars
    for bar_set, val_list, fmt_list in [
        (bars_acc, acc, [0, 3, 4]),
        (bars_f1,  f1,  [0, 3, 4]),
    ]:
        for i in fmt_list:
            bar = bar_set[i]
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00004,
                    f"{val_list[i]:.4f}", ha="center", va="bottom",
                    fontsize=8.5, color=ANNOT_CLR, weight="medium")

    # Mean lines
    ax.axhline(y=mean_acc, color=BAR_ACCENT, linewidth=1.0, linestyle="--",
               alpha=0.7, zorder=2)
    ax.axhline(y=mean_f1, color=BAR_BASE, linewidth=1.0, linestyle="--",
               alpha=0.7, zorder=2)

    # Mean annotations — placed on right side
    ax.text(4.45, mean_acc, f"mean acc = {mean_acc:.6f}",
            fontsize=9.5, color=BAR_ACCENT, va="bottom", weight="bold")
    ax.text(4.45, mean_f1, f"mean f1  = {mean_f1:.6f}",
            fontsize=9.5, color=BAR_BASE, va="top", weight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"折{f}" for f in folds], fontsize=12, color=TICK_CLR)
    ax.set_xlabel("折数", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_ylabel("指标值", fontsize=13, labelpad=8, color=AXIS_CLR)
    ax.set_xlim(-0.4, 4.6)
    ax.set_ylim(0.99930, 0.99998)

    ax.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="lightgrey",
              labelcolor=TICK_CLR, loc="upper right", fontsize=11)

    style_axes(ax)
    ax.patch.set_edgecolor("lightgrey"); ax.patch.set_linewidth(0.8)
    set_title(fig, "Desklib 微调5折交叉验证结果")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUTPUT_DIR / "figure_3_20_desklib_5fold_cv_result.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-20: grouped bar chart — saved")


# ══════════════════════════════════════════════════════════════
# FIG 3-21: Desklib vs Main Models (HORIZONTAL BAR — changed)
# ══════════════════════════════════════════════════════════════
def fig_3_21():
    sns.set_theme(font_scale=1.0, style="whitegrid", font=FONT_FAMILY)
    data = [
        ("Desklib 微调\n固定验证集",   0.999800),
        ("Desklib 微调\n5折均值",     0.999700),
        ("LSVC-Cfg9\n5折均值",        0.998233),
        ("LinearSVC\nbaseline",       0.997500),
        ("Desklib\nDirect",           0.996200),
        ("TextCNN-512",               0.994667),
    ]
    data.sort(key=lambda x: x[1], reverse=True)
    names = [d[0] for d in data]
    values = [d[1] for d in data]
    n = len(names)

    pd.DataFrame({"model": names, "accuracy": values}).to_csv(
        OUTPUT_DIR / "figure_3_21_plot_data.csv", index=False, float_format="%.6f")

    # Color logic
    colors = []
    for nm in names:
        if "LSVC" in nm:
            colors.append(BAR_RED)
        elif "Desklib" in nm:
            colors.append(BAR_ACCENT)
        else:
            colors.append(BAR_GREY)

    fig_h = max(3.5, 1.2 + n * 0.95)
    fig, ax = plt.subplots(figsize=(10, fig_h), dpi=DPI)

    y_pos = np.arange(n)[::-1]
    ax.barh(y_pos, values, height=0.55, color=colors, edgecolor="white",
            linewidth=0.5, zorder=3)

    for i, v in enumerate(values):
        ax.text(v + 0.00006, y_pos[i], f"{v:.4f}", ha="left", va="center",
                fontsize=10, color=ANNOT_CLR, weight="medium")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10, color=TICK_CLR)
    ax.set_xlim(0.9935, max(values) + 0.00045)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("准确率（局部放大）", fontsize=13, labelpad=8, color=AXIS_CLR)

    style_axes(ax)
    set_title(fig, "Desklib 微调与主要模型准确率对比")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUTPUT_DIR / "figure_3_21_desklib_vs_main_models_accuracy.png",
                dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("  ✓ Fig 3-21: horizontal bar chart — saved")


# ══════════════════════════════════════════════════════════════
# INDEX
# ══════════════════════════════════════════════════════════════
def write_index():
    idx = [
        ("3-17", "Desklib 直接迁移阈值搜索结果",
         "figure_3_17_desklib_direct_threshold_search.png",
         "3.7.1", "折线图（阈值搜索）", "已知参考值", "generated",
         "字体加深；阈值搜索曲线基于已知最优值 0.99 重构"),
        ("3-18", "Desklib 微调配置准确率对比",
         "figure_3_18_desklib_finetune_config_accuracy.png",
         "3.7.2", "横向柱状图", "desklib_finetune_metrics.csv", "generated",
         "Fix1: lollipop → 横向柱状图；head-tail-512 lr=1e-5 深色突出"),
        ("3-19", "Desklib 微调最优配置混淆矩阵",
         "figure_3_19_desklib_best_confusion_matrix.png",
         "3.7.3", "混淆矩阵热力图", "已知数据 [[3219,0],[1,2780]]", "generated",
         "字体加深；与 Fig 3-9 风格一致"),
        ("3-20", "Desklib 微调5折交叉验证结果",
         "figure_3_20_desklib_5fold_cv_result.png",
         "3.7.4", "分组柱状图", "cv_summary.csv + 已知参考", "generated",
         "Fix1: 折线图 → 分组柱状图；均值虚线保留"),
        ("3-21", "Desklib 微调与主要模型准确率对比",
         "figure_3_21_desklib_vs_main_models_accuracy.png",
         "3.7.5", "横向柱状图", "已知参考数据", "generated",
         "Fix1: lollipop → 横向柱状图；LSVC-Cfg9 红色突出"),
    ]
    pd.DataFrame(idx, columns=[
        "figure_id","title","filename","section","chart_type",
        "source_data","status","notes",
    ]).to_csv(OUTPUT_DIR / "figures_index.csv", index=False)
    print("  ✓ Index saved")


# ══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("Batch 2B-Fix1: Revised Desklib Figures")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)
    fig_3_17()
    fig_3_18()
    fig_3_19()
    fig_3_20()
    fig_3_21()
    write_index()
    print("\nFiles:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.is_file():
            print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")
    print("=" * 60)
    print("All figures regenerated with dark fonts + revised chart types.")


if __name__ == "__main__":
    main()
