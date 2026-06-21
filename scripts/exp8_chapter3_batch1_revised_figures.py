#!/usr/bin/env python3
"""
实验8 第三章 Batch 1 图表修订 — 图3-6 ~ 图3-12
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch1_traditional_revised"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DPI = 300

# ── Font ──
FP = Path.home() / ".fonts" / "msyh.ttc"
FP_BOLD = Path.home() / ".fonts" / "msyhbd.ttc"
if FP.exists():
    fm.fontManager.addfont(str(FP))
    FONT_FAMILY = fm.FontProperties(fname=str(FP)).get_name()
    if FP_BOLD.exists():
        fm.fontManager.addfont(str(FP_BOLD))
else:
    for n in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]:
        if n in {f.name for f in fm.fontManager.ttflist}:
            FONT_FAMILY = n; break
    else:
        FONT_FAMILY = "DejaVu Sans"

plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["axes.unicode_minus"] = False
print(f"Font: {FONT_FAMILY}")


# ═══════════════════════════════════════════════════════════
# Figure 3-6 revised: 2-row compact pipeline
# ═══════════════════════════════════════════════════════════
def figure_3_6_revised():
    XW, YH = 10.0, 3.6
    fig, ax = plt.subplots(figsize=(XW, YH), dpi=DPI, facecolor="white")
    ax.set_xlim(0, XW)
    ax.set_ylim(0, YH)
    ax.set_aspect("auto")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=0.90, bottom=0.05)

    ax.set_title("文本数据预处理流程", fontsize=13, fontweight="bold",
                 color="#1a1a1a", pad=4)

    NW, NH = 1.55, 0.52
    GAP_X = 0.28
    ROW1_Y = YH * 0.52
    ROW2_Y = YH * 0.12

    row1 = ["读取Parquet\n数据", "字段检查", "缺失值\n处理", "文本类型\n转换"]
    row2 = ["轻量清洗", "标签转换", "训练/验证\n划分", "Pipeline\n建模"]
    n = len(row1)

    colors_row1 = ["#D6E4F0", "#C5D9EC", "#B4CEE8", "#A3C3E4"]
    colors_row2 = ["#92B8E0", "#81ADDC", "#70A2D8", "#5F97D4"]

    def draw_node(ax, x, y, w, h, text, fc, ec="#6A9ECB", lw=1.0):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                             facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#1a1a1a", zorder=4,
                linespacing=1.25)

    def draw_arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#777", lw=1.3), zorder=2)

    total_w = n * NW + (n - 1) * GAP_X
    start_x = (XW - total_w) / 2

    # Row 1
    for i, label in enumerate(row1):
        nx = start_x + i * (NW + GAP_X)
        draw_node(ax, nx, ROW1_Y, NW, NH, label, colors_row1[i])

    # Row 1 arrows
    for i in range(n - 1):
        x1 = start_x + i * (NW + GAP_X) + NW
        x2 = start_x + (i + 1) * (NW + GAP_X)
        draw_arrow(ax, x1 + GAP_X * 0.15, ROW1_Y + NH / 2,
                   x2 - GAP_X * 0.15, ROW1_Y + NH / 2)

    # Row 2
    for i, label in enumerate(row2):
        nx = start_x + i * (NW + GAP_X)
        draw_node(ax, nx, ROW2_Y, NW, NH, label, colors_row2[i])

    # Row 2 arrows
    for i in range(n - 1):
        x1 = start_x + i * (NW + GAP_X) + NW
        x2 = start_x + (i + 1) * (NW + GAP_X)
        draw_arrow(ax, x1 + GAP_X * 0.15, ROW2_Y + NH / 2,
                   x2 - GAP_X * 0.15, ROW2_Y + NH / 2)

    # Vertical connector: end of row1 → start of row2
    row1_end_x = start_x + (n - 1) * (NW + GAP_X) + NW / 2
    row2_start_x = start_x + NW / 2
    mid_y = (ROW1_Y + ROW2_Y + NH) / 2

    # Down from row1 last node center
    draw_arrow(ax, row1_end_x, ROW1_Y, row1_end_x, mid_y)
    # Horizontal bridge
    draw_arrow(ax, row1_end_x, mid_y, row2_start_x, mid_y)
    # Down to row2 first node
    draw_arrow(ax, row2_start_x, mid_y, row2_start_x, ROW2_Y + NH)

    out_path = OUTPUT_DIR / "figure_3_6_text_preprocessing_pipeline_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_6_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Shared bar chart helper (descending: best at top)
# ═══════════════════════════════════════════════════════════
def load_baseline_metrics():
    csv_path = BASE_DIR / "outputs" / "exp8_step2_baselines" / "metrics.csv"
    fallback = {
        "LinearSVC (word)":      {"accuracy": 0.997500, "f1": 0.997299},
        "SGDClassifier (word)":  {"accuracy": 0.996500, "f1": 0.996214},
        "LinearSVC (char)":      {"accuracy": 0.995833, "f1": 0.995503},
        "LogisticRegression (word)": {"accuracy": 0.991833, "f1": 0.991134},
        "LogisticRegression (char)": {"accuracy": 0.991167, "f1": 0.990445},
        "MultinomialNB (word)":  {"accuracy": 0.983500, "f1": 0.981951},
        "DummyClassifier (dummy)": {"accuracy": 0.536500, "f1": 0.000000},
    }
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path).dropna()
            result = {}
            for _, row in df.iterrows():
                label = f"{row['model_name']} ({row['feature_type']})"
                result[label] = {"accuracy": row["accuracy"], "f1": row["f1"]}
            if result:
                return result
        except Exception as e:
            print(f"  [WARN] metrics.csv read failed: {e}")
    return fallback


def draw_baseline_bar_descending(ax, labels, values, title, xlabel, fmt=".4f"):
    """Descending horizontal bar chart — best at top."""
    n = len(labels)
    # reversed index so item 0 (highest) renders at y=n-1 (top)
    y_positions = list(range(n - 1, -1, -1))
    colors = ["#5F97D4"] * n
    if "Dummy" in labels[0]:
        colors[0] = "#B0B0B0"  # grey for dummy at bottom (position 0)

    bars = ax.barh(y_positions, values, height=0.55, color=colors, zorder=3)

    for yp, v in zip(y_positions, values):
        if v < 0.001:
            # DummyClassifier 0.0000
            ax.text(0.005, yp, "0.0000", ha="left", va="center",
                    fontsize=9, fontweight="semibold", color="#1a1a1a")
        else:
            ax.text(v + 0.008, yp, f"{v:{fmt}}", ha="left", va="center",
                    fontsize=9, fontweight="semibold", color="#1a1a1a")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#1a1a1a",
                 loc="left", pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a")
    ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(False)
    ax.axvline(x=0, color="lightgrey", linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ═══════════════════════════════════════════════════════════
# Figure 3-7 revised: descending accuracy
# ═══════════════════════════════════════════════════════════
def figure_3_7_revised():
    data = load_baseline_metrics()
    items = sorted(data.items(), key=lambda x: x[1]["accuracy"], reverse=True)
    labels = [k for k, _ in items]
    values = [v["accuracy"] for _, v in items]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=DPI, facecolor="white")
    draw_baseline_bar_descending(ax, labels, values,
                                 title="传统机器学习模型准确率对比",
                                 xlabel="准确率", fmt=".4f")
    ax.set_xlim(0, 1.06)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_7_baseline_accuracy_comparison_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_7_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-8 revised: descending F1, DummyClassifier handled
# ═══════════════════════════════════════════════════════════
def figure_3_8_revised():
    data = load_baseline_metrics()
    items = sorted(data.items(), key=lambda x: x[1]["f1"], reverse=True)
    labels = [k for k, _ in items]
    values = [v["f1"] for _, v in items]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=DPI, facecolor="white")
    draw_baseline_bar_descending(ax, labels, values,
                                 title="传统机器学习模型 F1 值对比",
                                 xlabel="F1 值", fmt=".4f")
    ax.set_xlim(0, 1.06)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_8_baseline_f1_comparison_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_8_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-9 revised: title & labels
# ═══════════════════════════════════════════════════════════
def figure_3_9_revised():
    cm = np.array([[3216, 3],
                   [12, 2769]], dtype=int)

    fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=DPI, facecolor="white")
    im = ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=cm.max())

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            tc = "white" if val > cm.max() * 0.6 else "#1a1a1a"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=18, fontweight="bold", color=tc)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["人工撰写 (0)", "AI 生成 (1)"], fontsize=10, color="#1a1a1a")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["人工撰写 (0)", "AI 生成 (1)"], fontsize=10, color="#1a1a1a")

    ax.set_title("LinearSVC 基线混淆矩阵", fontsize=12, fontweight="bold",
                 color="#1a1a1a", loc="left", pad=12)
    ax.set_xlabel("预测标签", fontsize=10, color="#1a1a1a")
    ax.set_ylabel("真实标签", fontsize=10, color="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("样本数量", fontsize=9, color="dimgrey")
    cbar.ax.tick_params(labelsize=8, length=0, labelcolor="dimgrey")

    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_9_lsvc_baseline_confusion_matrix_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_9_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Shared tuning bar helper
# ═══════════════════════════════════════════════════════════
def load_cv_summary():
    return pd.read_csv(BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_summary.csv")


def draw_tuning_bar_zoomed(ax, labels, values, errors, title, xlabel, fmt=".6f"):
    n = len(labels)
    colors = ["#2a4a7f" if lb == "LSVC-Cfg9" else "#A3C3E4" for lb in labels]

    bars = ax.barh(range(n), values, height=0.55, color=colors, zorder=3,
                   xerr=errors, capsize=3, error_kw={"linewidth": 0.8, "color": "#555"})

    for p, v in zip(bars, values):
        gap = 0.00015
        ax.text(v + gap, p.get_y() + p.get_height() / 2, f"{v:{fmt}}",
                ha="left", va="center", fontsize=7.8, fontweight="semibold",
                color="#1a1a1a")

    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#1a1a1a",
                 loc="left", pad=12)
    ax.set_xlabel(xlabel, fontsize=9.5, color="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a")
    ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(False)
    ax.axvline(x=0, color="lightgrey", linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ═══════════════════════════════════════════════════════════
# Figure 3-10 revised: "局部放大" xlabel
# ═══════════════════════════════════════════════════════════
def figure_3_10_revised():
    df = load_cv_summary().sort_values("mean_accuracy", ascending=True)
    labels = df["config_name"].tolist()
    values = df["mean_accuracy"].tolist()
    errors = df["std_accuracy"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=DPI, facecolor="white")
    draw_tuning_bar_zoomed(ax, labels, values, errors,
                           title="LinearSVC 参数调优准确率对比",
                           xlabel="5 折平均准确率（局部放大）")

    ax.set_xlim(values[0] - 0.0004, values[-1] + 0.0006)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_10_lsvc_cfg_accuracy_comparison_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_10_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-11 revised: "局部放大" xlabel
# ═══════════════════════════════════════════════════════════
def figure_3_11_revised():
    df = load_cv_summary().sort_values("mean_f1", ascending=True)
    labels = df["config_name"].tolist()
    values = df["mean_f1"].tolist()
    errors = df["std_f1"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=DPI, facecolor="white")
    draw_tuning_bar_zoomed(ax, labels, values, errors,
                           title="LinearSVC 参数调优 F1 值对比",
                           xlabel="5 折平均 F1 值（局部放大）")

    ax.set_xlim(values[0] - 0.0004, values[-1] + 0.0006)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_11_lsvc_cfg_f1_comparison_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_11_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-12 revised: legend outside, cleaner annotations
# ═══════════════════════════════════════════════════════════
def figure_3_12_revised():
    cv_path = BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_results.csv"
    cv_all = pd.read_csv(cv_path)
    df = cv_all[cv_all["config_name"] == "LSVC-Cfg9"].copy().sort_values("fold")

    folds = [f"折 {int(f)}" for f in df["fold"].values]
    acc_vals = df["accuracy"].values
    f1_vals = df["f1"].values
    mean_acc = acc_vals.mean()
    mean_f1 = f1_vals.mean()

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=DPI, facecolor="white")

    x = np.arange(len(folds))
    width = 0.26
    bars1 = ax.bar(x - width / 2, acc_vals, width, label="Accuracy",
                   color="#5F97D4", zorder=3)
    bars2 = ax.bar(x + width / 2, f1_vals, width, label="F1",
                   color="#E8A840", zorder=3)

    # Value labels — offset upward slightly so they don't clip
    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.00012,
                f"{h:.4f}", ha="center", va="bottom",
                fontsize=7.5, fontweight="semibold", color="#1a1a1a")
    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.00012,
                f"{h:.4f}", ha="center", va="bottom",
                fontsize=7.5, fontweight="semibold", color="#1a1a1a")

    # Mean lines
    ax.axhline(y=mean_acc, color="#2a4a7f", linewidth=0.8, linestyle="--", alpha=0.7)
    ax.axhline(y=mean_f1, color="#B8781A", linewidth=0.8, linestyle="--", alpha=0.7)

    # Mean annotations in top-right area, compact
    ax.text(len(folds) - 0.25, mean_acc + 0.00008,
            f"mean acc = {mean_acc:.6f}",
            fontsize=8, color="#2a4a7f", fontweight="semibold",
            va="bottom", ha="right")
    ax.text(len(folds) - 0.25, mean_f1 - 0.00015,
            f"mean f1 = {mean_f1:.6f}",
            fontsize=8, color="#B8781A", fontweight="semibold",
            va="top", ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels(folds, fontsize=10, color="#1a1a1a")
    ax.set_title("LSVC-Cfg9 5 折交叉验证结果", fontsize=12, fontweight="bold",
                 color="#1a1a1a", loc="left", pad=12)
    ax.set_ylabel("指标值", fontsize=10, color="#1a1a1a")

    # Legend outside, centered above
    ax.legend(frameon=True, facecolor="white", framealpha=0.8,
              edgecolor="lightgrey", fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, 1.08),
              ncol=2, labelcolor="#1a1a1a")

    ax.set_ylim(0.9960, 0.9990)
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="dimgrey")
    ax.grid(axis="y", alpha=0.5, linewidth=0.5, color="lightgrey")
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=1.2)

    out_path = OUTPUT_DIR / "figure_3_12_lsvc_cfg9_cv_result_revised.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_12_revised → {out_path}")


# ═══════════════════════════════════════════════════════════
# Revised Figures Index
# ═══════════════════════════════════════════════════════════
def write_index():
    rows = [
        {"figure_id": "图3-6", "original_filename": "figure_3_6_text_preprocessing_pipeline.png",
         "revised_filename": "figure_3_6_text_preprocessing_pipeline_revised.png",
         "revision_status": "重画", "notes": "两行布局4+4节点，标题居中，紧凑排版，垂直桥接箭头"},
        {"figure_id": "图3-7", "original_filename": "figure_3_7_baseline_accuracy_comparison.png",
         "revised_filename": "figure_3_7_baseline_accuracy_comparison_revised.png",
         "revision_status": "排序修正", "notes": "改为降序排列（最佳模型在顶部），DummyClassifier在底部"},
        {"figure_id": "图3-8", "original_filename": "figure_3_8_baseline_f1_comparison.png",
         "revised_filename": "figure_3_8_baseline_f1_comparison_revised.png",
         "revision_status": "排序修正+标注优化", "notes": "降序排列，DummyClassifier 0.0000标注紧贴x=0右侧"},
        {"figure_id": "图3-9", "original_filename": "figure_3_9_lsvc_baseline_confusion_matrix.png",
         "revised_filename": "figure_3_9_lsvc_baseline_confusion_matrix_revised.png",
         "revision_status": "标题微调", "notes": "标题改为 'LinearSVC 基线混淆矩阵'，轴标签统一格式"},
        {"figure_id": "图3-10", "original_filename": "figure_3_10_lsvc_cfg_accuracy_comparison.png",
         "revised_filename": "figure_3_10_lsvc_cfg_accuracy_comparison_revised.png",
         "revision_status": "横轴标注", "notes": "横轴加注'局部放大'，调整数值标签间距"},
        {"figure_id": "图3-11", "original_filename": "figure_3_11_lsvc_cfg_f1_comparison.png",
         "revised_filename": "figure_3_11_lsvc_cfg_f1_comparison_revised.png",
         "revision_status": "横轴标注", "notes": "横轴加注'局部放大'，调整数值标签间距"},
        {"figure_id": "图3-12", "original_filename": "figure_3_12_lsvc_cfg9_cv_result.png",
         "revised_filename": "figure_3_12_lsvc_cfg9_cv_result_revised.png",
         "revision_status": "图例重排", "notes": "图例移到图上方居中，mean标注紧凑放置在右上角"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "revised_figures_index.csv", index=False, encoding="utf-8-sig")
    print(f"\n  [OK] revised_figures_index.csv saved")


# ═══════════════════════════════════════════════════════════
def self_check():
    expected = [
        "figure_3_6_text_preprocessing_pipeline_revised.png",
        "figure_3_7_baseline_accuracy_comparison_revised.png",
        "figure_3_8_baseline_f1_comparison_revised.png",
        "figure_3_9_lsvc_baseline_confusion_matrix_revised.png",
        "figure_3_10_lsvc_cfg_accuracy_comparison_revised.png",
        "figure_3_11_lsvc_cfg_f1_comparison_revised.png",
        "figure_3_12_lsvc_cfg9_cv_result_revised.png",
        "revised_figures_index.csv",
    ]
    print("\n=== Self Check ===")
    for fn in expected:
        fp = OUTPUT_DIR / fn
        if fp.exists():
            print(f"  [OK] {fn} ({fp.stat().st_size//1024} KB)")
        else:
            print(f"  [MISS] {fn}")


def main():
    print("=== Batch 1 Revised: 图表修订 (图3-6 ~ 图3-12) ===\n")
    figure_3_6_revised()
    figure_3_7_revised()
    figure_3_8_revised()
    figure_3_9_revised()
    figure_3_10_revised()
    figure_3_11_revised()
    figure_3_12_revised()
    write_index()
    self_check()
    print(f"\nDone. Revised figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
