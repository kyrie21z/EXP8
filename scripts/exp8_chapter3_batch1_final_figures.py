#!/usr/bin/env python3
"""
实验8 第三章 Batch1-Fix: 标题居中 + 图3-10/11/12 重做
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
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch1_traditional_final"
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
# Common: title centering helper
# ═══════════════════════════════════════════════════════════
def set_centered_title(ax, title, fontsize=12, pad=8):
    """Set truly centered title on an axes."""
    ax.set_title(title, fontsize=fontsize, fontweight="bold",
                 color="#1a1a1a", loc="center", pad=pad)


# ═══════════════════════════════════════════════════════════
# Figure 3-6 final: pipeline — title centered, flow centered
# ═══════════════════════════════════════════════════════════
def figure_3_6_final():
    XW, YH = 10.0, 3.6
    fig, ax = plt.subplots(figsize=(XW, YH), dpi=DPI, facecolor="white")
    ax.set_xlim(0, XW); ax.set_ylim(0, YH)
    ax.set_aspect("auto"); ax.axis("off")

    set_centered_title(ax, "文本数据预处理流程", fontsize=13, pad=6)

    NW, NH = 1.55, 0.52; GAP_X = 0.28
    ROW1_Y = YH * 0.50; ROW2_Y = YH * 0.10

    row1 = ["读取Parquet\n数据", "字段检查", "缺失值\n处理", "文本类型\n转换"]
    row2 = ["轻量清洗", "标签转换", "训练/验证\n划分", "Pipeline\n建模"]
    n = len(row1)
    colors_row1 = ["#D6E4F0", "#C5D9EC", "#B4CEE8", "#A3C3E4"]
    colors_row2 = ["#92B8E0", "#81ADDC", "#70A2D8", "#5F97D4"]

    def node(ax, x, y, w, h, text, fc):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                             facecolor=fc, edgecolor="#6A9ECB", linewidth=1.0, zorder=3)
        ax.add_patch(box)
        ax.text(x+w/2, y+h/2, text, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#1a1a1a", zorder=4, linespacing=1.25)

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#777", lw=1.3), zorder=2)

    total_w = n * NW + (n-1) * GAP_X; start_x = (XW - total_w) / 2
    for i, lab in enumerate(row1):
        node(ax, start_x+i*(NW+GAP_X), ROW1_Y, NW, NH, lab, colors_row1[i])
    for i in range(n-1):
        x1 = start_x + i*(NW+GAP_X) + NW
        x2 = start_x + (i+1)*(NW+GAP_X)
        arrow(ax, x1+GAP_X*0.15, ROW1_Y+NH/2, x2-GAP_X*0.15, ROW1_Y+NH/2)
    for i, lab in enumerate(row2):
        node(ax, start_x+i*(NW+GAP_X), ROW2_Y, NW, NH, lab, colors_row2[i])
    for i in range(n-1):
        x1 = start_x + i*(NW+GAP_X) + NW
        x2 = start_x + (i+1)*(NW+GAP_X)
        arrow(ax, x1+GAP_X*0.15, ROW2_Y+NH/2, x2-GAP_X*0.15, ROW2_Y+NH/2)
    # vertical bridge
    r1_end_x = start_x + (n-1)*(NW+GAP_X) + NW/2
    r2_start_x = start_x + NW/2
    mid_y = (ROW1_Y + ROW2_Y + NH) / 2
    arrow(ax, r1_end_x, ROW1_Y, r1_end_x, mid_y)
    arrow(ax, r1_end_x, mid_y, r2_start_x, mid_y)
    arrow(ax, r2_start_x, mid_y, r2_start_x, ROW2_Y+NH)

    out = OUTPUT_DIR / "figure_3_6_text_preprocessing_pipeline_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-6 → {out}")


# ═══════════════════════════════════════════════════════════
# Shared: baseline data
# ═══════════════════════════════════════════════════════════
def load_baseline_metrics():
    csv_path = BASE_DIR / "outputs" / "exp8_step2_baselines" / "metrics.csv"
    fallback = {
        "LinearSVC (word)": {"accuracy": 0.997500, "f1": 0.997299},
        "SGDClassifier (word)": {"accuracy": 0.996500, "f1": 0.996214},
        "LinearSVC (char)": {"accuracy": 0.995833, "f1": 0.995503},
        "LogisticRegression (word)": {"accuracy": 0.991833, "f1": 0.991134},
        "LogisticRegression (char)": {"accuracy": 0.991167, "f1": 0.990445},
        "MultinomialNB (word)": {"accuracy": 0.983500, "f1": 0.981951},
        "DummyClassifier (dummy)": {"accuracy": 0.536500, "f1": 0.000000},
    }
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path).dropna()
            r = {}
            for _, row in df.iterrows():
                r[f"{row['model_name']} ({row['feature_type']})"] = {"accuracy": row["accuracy"], "f1": row["f1"]}
            if r: return r
        except Exception: pass
    return fallback


def draw_descending_bars(fig, ax, labels, values, title, xlabel, fmt=".4f"):
    """Descending horizontal bars — best at top. Title via fig.suptitle for true centering."""
    n = len(labels)
    ypos = list(range(n-1, -1, -1))
    colors = ["#B0B0B0" if "Dummy" in lb else "#5F97D4" for lb in labels]
    bars = ax.barh(ypos, values, height=0.55, color=colors, zorder=3)
    for yp, v in zip(ypos, values):
        if v < 0.001:
            ax.text(0.005, yp, "0.0000", ha="left", va="center",
                    fontsize=9, fontweight="semibold", color="#1a1a1a")
        else:
            ax.text(v + 0.008, yp, f"{v:{fmt}}", ha="left", va="center",
                    fontsize=9, fontweight="semibold", color="#1a1a1a")
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=9)
    # Use fig.suptitle for true figure-level centering (ax.title is offset by y-axis labels)
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#1a1a1a", x=0.5, ha="center", y=0.98)
    ax.set_xlabel(xlabel, fontsize=10, color="#1a1a1a")
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a"); ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(False); ax.axvline(x=0, color="lightgrey", linewidth=0.6, zorder=0)
    for sp in ax.spines.values(): sp.set_visible(False)


# ═══════════════════════════════════════════════════════════
# Figure 3-7 final: centered title
# ═══════════════════════════════════════════════════════════
def figure_3_7_final():
    data = load_baseline_metrics()
    items = sorted(data.items(), key=lambda x: x[1]["accuracy"], reverse=True)
    labels, values = [k for k,_ in items], [v["accuracy"] for _,v in items]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=DPI, facecolor="white")
    draw_descending_bars(fig, ax, labels, values, "传统机器学习模型准确率对比", "准确率", ".4f")
    ax.set_xlim(0, 1.06)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUTPUT_DIR / "figure_3_7_baseline_accuracy_comparison_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-7 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-8 final: centered title
# ═══════════════════════════════════════════════════════════
def figure_3_8_final():
    data = load_baseline_metrics()
    items = sorted(data.items(), key=lambda x: x[1]["f1"], reverse=True)
    labels, values = [k for k,_ in items], [v["f1"] for _,v in items]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=DPI, facecolor="white")
    draw_descending_bars(fig, ax, labels, values, "传统机器学习模型 F1 值对比", "F1 值", ".4f")
    ax.set_xlim(0, 1.06)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUTPUT_DIR / "figure_3_8_baseline_f1_comparison_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-8 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-9 final: centered title
# ═══════════════════════════════════════════════════════════
def figure_3_9_final():
    cm = np.array([[3216, 3], [12, 2769]], dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=DPI, facecolor="white")
    im = ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            val = cm[i,j]
            tc = "white" if val > cm.max()*0.6 else "#1a1a1a"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=18, fontweight="bold", color=tc)
    ax.set_xticks([0,1]); ax.set_xticklabels(["人工撰写 (0)", "AI 生成 (1)"], fontsize=10, color="#1a1a1a")
    ax.set_yticks([0,1]); ax.set_yticklabels(["人工撰写 (0)", "AI 生成 (1)"], fontsize=10, color="#1a1a1a")
    set_centered_title(ax, "LinearSVC 基线混淆矩阵", fontsize=12, pad=12)
    ax.set_xlabel("预测标签", fontsize=10, color="#1a1a1a")
    ax.set_ylabel("真实标签", fontsize=10, color="#1a1a1a")
    ax.tick_params(axis="both", which="both", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("样本数量", fontsize=9, color="dimgrey")
    cbar.ax.tick_params(labelsize=8, length=0, labelcolor="dimgrey")
    fig.tight_layout(pad=1.0)
    out = OUTPUT_DIR / "figure_3_9_lsvc_baseline_confusion_matrix_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-9 → {out}")


# ═══════════════════════════════════════════════════════════
# Shared: tuning data
# ═══════════════════════════════════════════════════════════
def load_cv_summary():
    return pd.read_csv(BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_summary.csv")


# ═══════════════════════════════════════════════════════════
# Figure 3-10 final: REDO — wider, labels AFTER error bars
# ═══════════════════════════════════════════════════════════
def figure_3_10_final():
    df = load_cv_summary().sort_values("mean_accuracy", ascending=True)
    labels = df["config_name"].tolist()
    values = df["mean_accuracy"].tolist()
    errors = df["std_accuracy"].tolist()

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=DPI, facecolor="white")
    n = len(labels)
    ypos = list(range(n-1, -1, -1))  # best at top
    labels_display = [labels[n-1-i] for i in range(n)]  # reorder to match ypos
    values_display = [values[n-1-i] for i in range(n)]
    errors_display = [errors[n-1-i] for i in range(n)]

    colors = ["#2a4a7f" if lb == "LSVC-Cfg9" else "#A3C3E4" for lb in labels_display]

    bars = ax.barh(ypos, values_display, height=0.55, color=colors, zorder=3,
                   xerr=errors_display, capsize=2.5,
                   error_kw={"linewidth": 0.7, "color": "#888", "zorder": 2})

    for yp, v, e in zip(ypos, values_display, errors_display):
        # Place label AFTER error bar end, with a small gap
        label_x = v + e + 0.00008
        ax.text(label_x, yp, f"{v:.6f}", ha="left", va="center",
                fontsize=7.5, fontweight="semibold", color="#1a1a1a")

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels_display, fontsize=8.2)
    fig.suptitle("LinearSVC 参数调优准确率对比", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    ax.set_xlabel("5 折平均准确率（局部放大）", fontsize=10, color="#1a1a1a")
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a"); ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(False); ax.axvline(x=0, color="lightgrey", linewidth=0.6, zorder=0)
    for sp in ax.spines.values(): sp.set_visible(False)

    # Right margin for labels
    max_label_x = max(v + e + 0.00008 for v, e in zip(values_display, errors_display))
    ax.set_xlim(values_display[0] - errors_display[0] - 0.00025, max_label_x + 0.00035)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUTPUT_DIR / "figure_3_10_lsvc_cfg_accuracy_comparison_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-10 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-11 final: REDO — same as 3-10 pattern
# ═══════════════════════════════════════════════════════════
def figure_3_11_final():
    df = load_cv_summary().sort_values("mean_f1", ascending=True)
    labels = df["config_name"].tolist()
    values = df["mean_f1"].tolist()
    errors = df["std_f1"].tolist()

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=DPI, facecolor="white")
    n = len(labels)
    ypos = list(range(n-1, -1, -1))
    labels_display = [labels[n-1-i] for i in range(n)]
    values_display = [values[n-1-i] for i in range(n)]
    errors_display = [errors[n-1-i] for i in range(n)]

    colors = ["#2a4a7f" if lb == "LSVC-Cfg9" else "#A3C3E4" for lb in labels_display]

    bars = ax.barh(ypos, values_display, height=0.55, color=colors, zorder=3,
                   xerr=errors_display, capsize=2.5,
                   error_kw={"linewidth": 0.7, "color": "#888", "zorder": 2})

    for yp, v, e in zip(ypos, values_display, errors_display):
        label_x = v + e + 0.00008
        ax.text(label_x, yp, f"{v:.6f}", ha="left", va="center",
                fontsize=7.5, fontweight="semibold", color="#1a1a1a")

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels_display, fontsize=8.2)
    fig.suptitle("LinearSVC 参数调优 F1 值对比", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    ax.set_xlabel("5 折平均 F1 值（局部放大）", fontsize=10, color="#1a1a1a")
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a"); ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(False); ax.axvline(x=0, color="lightgrey", linewidth=0.6, zorder=0)
    for sp in ax.spines.values(): sp.set_visible(False)

    max_label_x = max(v + e + 0.00008 for v, e in zip(values_display, errors_display))
    ax.set_xlim(values_display[0] - errors_display[0] - 0.00025, max_label_x + 0.00035)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUTPUT_DIR / "figure_3_11_lsvc_cfg_f1_comparison_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-11 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-12 final: CLEAN REDESIGN
# ═══════════════════════════════════════════════════════════
def figure_3_12_final():
    cv_path = BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_results.csv"
    cv_all = pd.read_csv(cv_path)
    df = cv_all[cv_all["config_name"] == "LSVC-Cfg9"].copy().sort_values("fold")

    folds = [f"折 {int(f)}" for f in df["fold"].values]
    acc_vals = df["accuracy"].values
    f1_vals = df["f1"].values
    mean_acc = acc_vals.mean()
    mean_f1 = f1_vals.mean()

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=DPI, facecolor="white")

    x = np.arange(len(folds))
    width = 0.26

    bar_acc = ax.bar(x - width/2, acc_vals, width, label="Accuracy",
                     color="#5F97D4", edgecolor="white", linewidth=0.4, zorder=3)
    bar_f1 = ax.bar(x + width/2, f1_vals, width, label="F1",
                    color="#E8A840", edgecolor="white", linewidth=0.4, zorder=3)

    # Small value labels on top of bars
    for b in bar_acc:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() - 0.00025, f"{b.get_height():.4f}",
                ha="center", va="top", fontsize=7.2, fontweight="semibold", color="white")
    for b in bar_f1:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() - 0.00025, f"{b.get_height():.4f}",
                ha="center", va="top", fontsize=7.2, fontweight="semibold", color="white")

    # Clean dashed mean lines
    ax.axhline(y=mean_acc, color="#2a4a7f", linewidth=1.0, linestyle="--", alpha=0.6, zorder=2)
    ax.axhline(y=mean_f1, color="#B8781A", linewidth=1.0, linestyle="--", alpha=0.6, zorder=2)

    # Mean annotations: compact text box outside right
    ax.text(1.015, mean_acc, f"mean acc = {mean_acc:.6f}",
            fontsize=7.8, color="#2a4a7f", fontweight="semibold",
            va="center", ha="left", transform=ax.get_yaxis_transform())
    ax.text(1.015, mean_f1, f"mean f1 = {mean_f1:.6f}",
            fontsize=7.8, color="#B8781A", fontweight="semibold",
            va="center", ha="left", transform=ax.get_yaxis_transform())

    ax.set_xticks(x); ax.set_xticklabels(folds, fontsize=10, color="#1a1a1a")
    set_centered_title(ax, "LSVC-Cfg9 5 折交叉验证结果", fontsize=13, pad=14)
    ax.set_ylabel("指标值", fontsize=10, color="#1a1a1a")

    # Legend above chart, centered
    ax.legend(frameon=True, facecolor="white", framealpha=0.85,
              edgecolor="lightgrey", fontsize=9,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, labelcolor="#1a1a1a")

    ax.set_ylim(0.9960, 0.9992)
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="dimgrey")
    ax.grid(axis="y", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values(): sp.set_visible(False)

    fig.tight_layout(rect=[0, 0, 0.94, 0.93])
    out = OUTPUT_DIR / "figure_3_12_lsvc_cfg9_cv_result_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  [OK] 3-12 → {out}")


# ═══════════════════════════════════════════════════════════
# Index
# ═══════════════════════════════════════════════════════════
def write_index():
    rows = [
        {"figure_id": "图3-6", "source_file": "batch1_traditional_revised/figure_3_6_..._revised.png",
         "output_file": "figure_3_6_text_preprocessing_pipeline_final.png",
         "status": "轻微修订", "notes": "标题改为真正居中，流程图整体居中对齐"},
        {"figure_id": "图3-7", "source_file": "batch1_traditional_revised/figure_3_7_..._revised.png",
         "output_file": "figure_3_7_baseline_accuracy_comparison_final.png",
         "status": "轻微修订", "notes": "标题居中，降序排列不变，右侧预留足够标注空间"},
        {"figure_id": "图3-8", "source_file": "batch1_traditional_revised/figure_3_8_..._revised.png",
         "output_file": "figure_3_8_baseline_f1_comparison_final.png",
         "status": "轻微修订", "notes": "标题居中，DummyClassifier 0值标注与y轴保持距离"},
        {"figure_id": "图3-9", "source_file": "batch1_traditional_revised/figure_3_9_..._revised.png",
         "output_file": "figure_3_9_lsvc_baseline_confusion_matrix_final.png",
         "status": "轻微修订", "notes": "标题居中，混淆矩阵数据与样式不变"},
        {"figure_id": "图3-10", "source_file": "batch1_traditional_revised/figure_3_10_..._revised.png",
         "output_file": "figure_3_10_lsvc_cfg_accuracy_comparison_final.png",
         "status": "重做", "notes": "图宽加至9.5inch；数值标注移至误差棒右侧外部；标题居中；LSVC-Cfg9深蓝高亮"},
        {"figure_id": "图3-11", "source_file": "batch1_traditional_revised/figure_3_11_..._revised.png",
         "output_file": "figure_3_11_lsvc_cfg_f1_comparison_final.png",
         "status": "重做", "notes": "与图3-10相同模式重做；数值在误差棒右侧；标题居中"},
        {"figure_id": "图3-12", "source_file": "batch1_traditional_revised/figure_3_12_..._revised.png",
         "output_file": "figure_3_12_lsvc_cfg9_cv_result_final.png",
         "status": "重新设计", "notes": "数值标注放入柱内(白色)；图例在上方居中；mean标注放在右侧坐标空间外；更清爽"},
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "final_figures_index.csv", index=False, encoding="utf-8-sig")
    print(f"\n  [OK] final_figures_index.csv saved")


# ═══════════════════════════════════════════════════════════
def verify():
    print("\n=== Verification ===")
    for fn in sorted(OUTPUT_DIR.glob("*.png")):
        from PIL import Image
        img = Image.open(fn)
        sz = fn.stat().st_size // 1024
        ok = "OK" if sz > 20 else "SMALL"
        print(f"  [{ok}] {fn.name}  {img.size[0]}x{img.size[1]} DPI={img.info.get('dpi',(0,))[0]:.0f}  {sz}KB")


def main():
    print("=== Batch1-Fix: 标题居中 + 图3-10/11/12 重做 ===\n")
    figure_3_6_final()
    figure_3_7_final()
    figure_3_8_final()
    figure_3_9_final()
    figure_3_10_final()
    figure_3_11_final()
    figure_3_12_final()
    write_index()
    verify()
    print(f"\nDone → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
