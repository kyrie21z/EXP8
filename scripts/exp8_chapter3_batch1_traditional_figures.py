#!/usr/bin/env python3
"""
实验8 第三章 Batch 1 图表生成 — 3.3~3.5 传统机器学习图表
生成 7 张图：图3-6 ~ 图3-12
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
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch1_traditional"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DPI = 300

# ────────────────────────────────────────────────────────────
# Font setup — Microsoft YaHei with fallback
# ────────────────────────────────────────────────────────────
FP = Path.home() / ".fonts" / "msyh.ttc"
FP_BOLD = Path.home() / ".fonts" / "msyhbd.ttc"
if FP.exists():
    fm.fontManager.addfont(str(FP))
    FONT_FAMILY = fm.FontProperties(fname=str(FP)).get_name()
    if FP_BOLD.exists():
        fm.fontManager.addfont(str(FP_BOLD))
else:
    fallbacks = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
    FONT_FAMILY = None
    for n in fallbacks:
        avail = {f.name for f in fm.fontManager.ttflist}
        if n in avail:
            FONT_FAMILY = n
            break
    if FONT_FAMILY is None:
        FONT_FAMILY = "DejaVu Sans"

plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["axes.unicode_minus"] = False
print(f"Using font: {FONT_FAMILY}")


# ═══════════════════════════════════════════════════════════
# Figure 3-6: Text Preprocessing Pipeline Flowchart
# ═══════════════════════════════════════════════════════════
def figure_3_6():
    """文本数据预处理流程 — 流程图."""
    XW, YH = 14.0, 4.2
    fig, ax = plt.subplots(figsize=(XW, YH), dpi=DPI, facecolor="white")
    ax.set_xlim(0, XW)
    ax.set_ylim(0, YH)
    ax.set_aspect("auto")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.05)

    fig.suptitle("文本数据预处理流程", fontsize=14, fontweight="bold",
                 color="#1a1a1a", x=0.02, ha="left", y=0.975)

    # Layout: single row of nodes
    NW, NH = 1.55, 0.55
    NODE_GAP = 0.22
    ARROW_GAP = 0.12
    NODES = [
        "读取Parquet\n数据",
        "字段检查",
        "缺失值\n处理",
        "文本类型\n转换",
        "轻量清洗",
        "标签转换",
        "训练/验证\n划分",
        "Pipeline\n建模",
    ]
    n = len(NODES)
    total_w = n * NW + (n - 1) * NODE_GAP
    start_x = (XW - total_w) / 2
    cy = YH / 2

    # Node colors — blue gradient
    node_colors = [
        "#D6E4F0", "#C5D9EC", "#B4CEE8", "#A3C3E4",
        "#92B8E0", "#81ADDC", "#70A2D8", "#5F97D4",
    ]

    def draw_node_36(ax, x, y, w, h, text, fc, ec="#5F97D4", lw=1.2):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                             facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#1a1a1a", zorder=4,
                linespacing=1.3)

    for i, label in enumerate(NODES):
        nx = start_x + i * (NW + NODE_GAP)
        draw_node_36(ax, nx, cy - NH / 2, NW, NH, label, node_colors[i])

    # Arrows between nodes
    for i in range(n - 1):
        x1 = start_x + i * (NW + NODE_GAP) + NW
        x2 = start_x + (i + 1) * (NW + NODE_GAP)
        ax.annotate("", xy=(x2, cy), xytext=(x1 + ARROW_GAP / 2, cy),
                    arrowprops=dict(arrowstyle="->", color="#666", lw=1.4), zorder=2)

    out_path = OUTPUT_DIR / "figure_3_6_text_preprocessing_pipeline.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_6 → {out_path}")


# ═══════════════════════════════════════════════════════════
# Shared helper for baseline bar charts
# ═══════════════════════════════════════════════════════════
def load_baseline_metrics():
    """Load baseline metrics from step2 CSV or return hardcoded fallback."""
    csv_path = BASE_DIR / "outputs" / "exp8_step2_baselines" / "metrics.csv"
    fallback = {
        "LinearSVC (word)":      {"accuracy": 0.997500, "f1": 0.997299},
        "SGDClassifier (word)":  {"accuracy": 0.996500, "f1": 0.996214},
        "LinearSVC (char)":      {"accuracy": 0.995833, "f1": 0.995503},
        "LogisticRegression (word)": {"accuracy": 0.991833, "f1": 0.991134},
        "LogisticRegression (char)": {"accuracy": 0.991167, "f1": 0.990445},
        "MultinomialNB (word)":  {"accuracy": 0.983500, "f1": 0.981951},
        "DummyClassifier":       {"accuracy": 0.536500, "f1": 0.000000},
    }
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            df = df.dropna()
            result = {}
            for _, row in df.iterrows():
                label = f"{row['model_name']} ({row['feature_type']})"
                result[label] = {"accuracy": row["accuracy"], "f1": row["f1"]}
            if result:
                return result
        except Exception as e:
            print(f"  [WARN] Failed to read metrics.csv: {e}, using fallback")
    return fallback


def draw_baseline_bar(ax, labels, values, title, xlabel, fmt=".4f", highlight_idx=None):
    """Draw a clean horizontal bar chart for baseline comparison."""
    n = len(labels)
    colors = ["#5F97D4"] * n
    if highlight_idx is not None:
        colors[highlight_idx] = "#2a4a7f"

    bars = ax.barh(range(n), values, height=0.55, color=colors, zorder=3)

    for i, (p, v) in enumerate(zip(bars, values)):
        # value label
        gap = 0.008
        if v < 0.01:
            text = "0.0000"
            ax.text(v + gap, p.get_y() + p.get_height() / 2, text,
                    ha="left", va="center", fontsize=9, fontweight="semibold",
                    color="#1a1a1a")
        else:
            ax.text(v + gap, p.get_y() + p.get_height() / 2, f"{v:{fmt}}",
                    ha="left", va="center", fontsize=9, fontweight="semibold",
                    color="#1a1a1a")

    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#1a1a1a",
                 loc="left", pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a")
    ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(False)

    # thin baseline
    ax.axvline(x=0, color="lightgrey", linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ═══════════════════════════════════════════════════════════
# Figure 3-7: Baseline Accuracy Comparison
# ═══════════════════════════════════════════════════════════
def figure_3_7():
    """传统机器学习模型准确率对比 — 横向柱状图."""
    data = load_baseline_metrics()
    # Sort by accuracy descending
    items = sorted(data.items(), key=lambda x: x[1]["accuracy"], reverse=True)
    labels = [k for k, _ in items]
    values = [v["accuracy"] for _, v in items]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=DPI, facecolor="white")
    draw_baseline_bar(ax, labels, values,
                      title="传统机器学习模型准确率对比",
                      xlabel="准确率 (Accuracy)", fmt=".4f")

    # Extend x-axis slightly past max for label clearance
    ax.set_xlim(0, 1.06)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_7_baseline_accuracy_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_7 → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-8: Baseline F1 Comparison
# ═══════════════════════════════════════════════════════════
def figure_3_8():
    """传统机器学习模型F1值对比 — 横向柱状图."""
    data = load_baseline_metrics()
    items = sorted(data.items(), key=lambda x: x[1]["f1"], reverse=True)
    labels = [k for k, _ in items]
    values = [v["f1"] for _, v in items]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=DPI, facecolor="white")
    draw_baseline_bar(ax, labels, values,
                      title="传统机器学习模型 F1 值对比",
                      xlabel="F1 值", fmt=".4f")

    ax.set_xlim(0, 1.06)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_8_baseline_f1_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_8 → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-9: LinearSVC Baseline Confusion Matrix
# ═══════════════════════════════════════════════════════════
def figure_3_9():
    """LinearSVC baseline 混淆矩阵."""
    cm = np.array([[3216, 3],
                   [12, 2769]], dtype=int)

    class_labels = ["人工撰写 (0)", "AI 生成 (1)"]

    fig, ax = plt.subplots(figsize=(4.5, 3.8), dpi=DPI, facecolor="white")

    im = ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=cm.max())

    # cell annotations
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "white" if val > cm.max() * 0.6 else "#1a1a1a"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=18, fontweight="bold", color=text_color)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(class_labels, fontsize=10, color="#1a1a1a")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(class_labels, fontsize=10, color="#1a1a1a")

    ax.set_title("LinearSVC Baseline 混淆矩阵", fontsize=12, fontweight="bold",
                 color="#1a1a1a", loc="left", pad=12)
    ax.set_xlabel("预测标签", fontsize=10, color="#1a1a1a")
    ax.set_ylabel("真实标签", fontsize=10, color="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("样本数量", fontsize=9, color="dimgrey")
    cbar.ax.tick_params(labelsize=8, length=0, labelcolor="dimgrey")

    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_9_lsvc_baseline_confusion_matrix.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_9 → {out_path}")


# ═══════════════════════════════════════════════════════════
# Shared helpers for LSVC tuning charts
# ═══════════════════════════════════════════════════════════
def load_cv_summary():
    """Load LSVC tuning CV summary."""
    csv_path = BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_summary.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"cv_summary.csv not found at {csv_path}")


def draw_tuning_bar(ax, labels, values, errors, title, xlabel, fmt=".6f",
                    highlight_label="LSVC-Cfg9"):
    """Draw a horizontal bar chart with error bars for tuning results."""
    n = len(labels)
    colors = []
    for lb in labels:
        if lb == highlight_label:
            colors.append("#2a4a7f")   # dark blue for best
        else:
            colors.append("#A3C3E4")   # light blue for others

    bars = ax.barh(range(n), values, height=0.55, color=colors, zorder=3,
                   xerr=errors, capsize=3, error_kw={"linewidth": 0.8, "color": "#555"})

    for i, (p, v) in enumerate(zip(bars, values)):
        gap = 0.0012
        ax.text(v + gap, p.get_y() + p.get_height() / 2, f"{v:{fmt}}",
                ha="left", va="center", fontsize=8.5, fontweight="semibold",
                color="#1a1a1a")

    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8.5)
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
# Figure 3-10: LSVC Parameter Tuning Accuracy Comparison
# ═══════════════════════════════════════════════════════════
def figure_3_10():
    """LinearSVC 参数调优准确率对比."""
    df = load_cv_summary()
    df = df.sort_values("mean_accuracy", ascending=True)

    labels = df["config_name"].tolist()
    values = df["mean_accuracy"].tolist()
    errors = df["std_accuracy"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=DPI, facecolor="white")
    draw_tuning_bar(ax, labels, values, errors,
                    title="LinearSVC 参数调优准确率对比",
                    xlabel="5 折平均准确率 (Mean Accuracy)")

    ax.set_xlim(df["mean_accuracy"].min() - 0.0008, df["mean_accuracy"].max() + 0.0008)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_10_lsvc_cfg_accuracy_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_10 → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-11: LSVC Parameter Tuning F1 Comparison
# ═══════════════════════════════════════════════════════════
def figure_3_11():
    """LinearSVC 参数调优 F1 值对比."""
    df = load_cv_summary()
    df = df.sort_values("mean_f1", ascending=True)

    labels = df["config_name"].tolist()
    values = df["mean_f1"].tolist()
    errors = df["std_f1"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=DPI, facecolor="white")
    draw_tuning_bar(ax, labels, values, errors,
                    title="LinearSVC 参数调优 F1 值对比",
                    xlabel="5 折平均 F1 值 (Mean F1)")

    ax.set_xlim(df["mean_f1"].min() - 0.0008, df["mean_f1"].max() + 0.0008)
    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_11_lsvc_cfg_f1_comparison.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_11 → {out_path}")


# ═══════════════════════════════════════════════════════════
# Figure 3-12: LSVC-Cfg9 5-fold CV Detailed Results
# ═══════════════════════════════════════════════════════════
def figure_3_12():
    """LSVC-Cfg9 5折交叉验证结果 — 分组柱状图."""
    cv_path = BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_results.csv"
    if not cv_path.exists():
        raise FileNotFoundError(f"cv_results.csv not found at {cv_path}")

    cv_all = pd.read_csv(cv_path)
    df = cv_all[cv_all["config_name"] == "LSVC-Cfg9"].copy()
    df = df.sort_values("fold")

    folds = [f"折 {int(f)}" for f in df["fold"].values]
    acc_vals = df["accuracy"].values
    f1_vals = df["f1"].values
    mean_acc = acc_vals.mean()
    mean_f1 = f1_vals.mean()

    # Save data summary
    plot_data = pd.DataFrame({
        "fold": folds,
        "accuracy": acc_vals,
        "f1": f1_vals,
    })
    plot_data.to_csv(OUTPUT_DIR / "lsvc_cfg9_cv_plot_data.csv", index=False,
                     encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=DPI, facecolor="white")

    x = np.arange(len(folds))
    width = 0.28
    bars1 = ax.bar(x - width / 2, acc_vals, width, label="Accuracy",
                   color="#5F97D4", zorder=3)
    bars2 = ax.bar(x + width / 2, f1_vals, width, label="F1",
                   color="#E8A840", zorder=3)

    # Value labels on bars
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0003,
                f"{b.get_height():.4f}", ha="center", va="bottom",
                fontsize=8, fontweight="semibold", color="#1a1a1a")
    for b in bars2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0003,
                f"{b.get_height():.4f}", ha="center", va="bottom",
                fontsize=8, fontweight="semibold", color="#1a1a1a")

    # Mean reference lines
    ax.axhline(y=mean_acc, color="#2a4a7f", linewidth=0.8, linestyle="--",
               alpha=0.7, zorder=2)
    ax.axhline(y=mean_f1, color="#B8781A", linewidth=0.8, linestyle="--",
               alpha=0.7, zorder=2)

    # Mean annotations
    y_bot, y_top = 0.996, 0.9990
    ax.set_ylim(y_bot, y_top)
    ax.text(len(folds) - 0.35, mean_acc + 0.00015, f"mean acc={mean_acc:.6f}",
            fontsize=8, color="#2a4a7f", fontweight="semibold", va="bottom")
    ax.text(len(folds) - 0.35, mean_f1 + 0.00015, f"mean f1={mean_f1:.6f}",
            fontsize=8, color="#B8781A", fontweight="semibold", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(folds, fontsize=10, color="#1a1a1a")
    ax.set_title("LSVC-Cfg9 5 折交叉验证结果", fontsize=12, fontweight="bold",
                 color="#1a1a1a", loc="left", pad=12)
    ax.set_ylabel("指标值", fontsize=10, color="#1a1a1a")

    ax.legend(frameon=True, facecolor="white", framealpha=0.8,
              edgecolor="lightgrey", fontsize=9, loc="lower right",
              labelcolor="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="dimgrey")
    ax.grid(axis="y", alpha=0.5, linewidth=0.5, color="lightgrey")
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=1.0)

    out_path = OUTPUT_DIR / "figure_3_12_lsvc_cfg9_cv_result.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] figure_3_12 → {out_path}")
    print(f"  [OK] lsvc_cfg9_cv_plot_data.csv saved")


# ═══════════════════════════════════════════════════════════
# Figures Index CSV
# ═══════════════════════════════════════════════════════════
def write_index():
    """Write figures_index.csv."""
    rows = [
        {
            "figure_id": "图3-6",
            "title": "文本数据预处理流程",
            "filename": "figure_3_6_text_preprocessing_pipeline.png",
            "section": "3.3",
            "insertion_anchor": "3.3.1字段检查说明之后，或3.3小节开头总述之后",
            "source_data": "无 (示意图)",
            "status": "generated",
            "notes": "手绘流程图，8节点横向排列，蓝色渐变配色",
        },
        {
            "figure_id": "图3-7",
            "title": "传统机器学习模型准确率对比",
            "filename": "figure_3_7_baseline_accuracy_comparison.png",
            "section": "3.4",
            "insertion_anchor": "Baseline结果分析段落",
            "source_data": "outputs/exp8_step2_baselines/metrics.csv",
            "status": "generated",
            "notes": "横向柱状图，7模型按准确率降序排列",
        },
        {
            "figure_id": "图3-8",
            "title": "传统机器学习模型F1值对比",
            "filename": "figure_3_8_baseline_f1_comparison.png",
            "section": "3.4",
            "insertion_anchor": "Baseline结果分析段落",
            "source_data": "outputs/exp8_step2_baselines/metrics.csv",
            "status": "generated",
            "notes": "横向柱状图，7模型按F1降序排列",
        },
        {
            "figure_id": "图3-9",
            "title": "LinearSVC Baseline 混淆矩阵",
            "filename": "figure_3_9_lsvc_baseline_confusion_matrix.png",
            "section": "3.4",
            "insertion_anchor": "LinearSVC结果详述段落",
            "source_data": "硬编码数据 [[3216,3],[12,2769]]",
            "status": "generated",
            "notes": "混淆矩阵热力图, Blues colormap",
        },
        {
            "figure_id": "图3-10",
            "title": "LinearSVC参数调优准确率对比",
            "filename": "figure_3_10_lsvc_cfg_accuracy_comparison.png",
            "section": "3.5",
            "insertion_anchor": "参数调优结果分析段落",
            "source_data": "outputs/exp8_step3_tuning/cv_summary.csv",
            "status": "generated",
            "notes": "横向柱状图带误差棒，LSVC-Cfg9深蓝高亮",
        },
        {
            "figure_id": "图3-11",
            "title": "LinearSVC参数调优F1值对比",
            "filename": "figure_3_11_lsvc_cfg_f1_comparison.png",
            "section": "3.5",
            "insertion_anchor": "参数调优结果分析段落",
            "source_data": "outputs/exp8_step3_tuning/cv_summary.csv",
            "status": "generated",
            "notes": "横向柱状图带误差棒，LSVC-Cfg9深蓝高亮",
        },
        {
            "figure_id": "图3-12",
            "title": "LSVC-Cfg9 5折交叉验证结果",
            "filename": "figure_3_12_lsvc_cfg9_cv_result.png",
            "section": "3.5",
            "insertion_anchor": "最优配置详述段落",
            "source_data": "outputs/exp8_step3_tuning/cv_results.csv (LSVC-Cfg9行)",
            "status": "generated",
            "notes": "分组柱状图，蓝色Accuracy/橙色F1，虚线标注均值",
        },
    ]
    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "figures_index.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  [OK] figures_index.csv → {csv_path}")


# ═══════════════════════════════════════════════════════════
# Self-check
# ═══════════════════════════════════════════════════════════
def self_check():
    """Verify all expected files exist and have reasonable size."""
    expected = [
        "figure_3_6_text_preprocessing_pipeline.png",
        "figure_3_7_baseline_accuracy_comparison.png",
        "figure_3_8_baseline_f1_comparison.png",
        "figure_3_9_lsvc_baseline_confusion_matrix.png",
        "figure_3_10_lsvc_cfg_accuracy_comparison.png",
        "figure_3_11_lsvc_cfg_f1_comparison.png",
        "figure_3_12_lsvc_cfg9_cv_result.png",
        "lsvc_cfg9_cv_plot_data.csv",
        "figures_index.csv",
    ]
    print("\n=== Self Check ===")
    all_ok = True
    for fname in expected:
        fp = OUTPUT_DIR / fname
        if fp.exists():
            size_kb = fp.stat().st_size / 1024
            status = "OK" if size_kb > 1 else "SMALL"
            print(f"  [{status}] {fname} ({size_kb:.0f} KB)")
            if size_kb <= 1:
                all_ok = False
        else:
            print(f"  [MISS] {fname}")
            all_ok = False
    if all_ok:
        print("  All checks passed.")
    else:
        print("  ⚠ Some files are missing or too small.")


# ═══════════════════════════════════════════════════════════
def main():
    print("=== Batch 1: 传统机器学习图表生成 (图3-6 ~ 图3-12) ===\n")
    figure_3_6()
    figure_3_7()
    figure_3_8()
    figure_3_9()
    figure_3_10()
    figure_3_11()
    figure_3_12()
    write_index()
    self_check()
    print("\nDone. All figures saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
