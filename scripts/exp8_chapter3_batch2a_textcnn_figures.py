#!/usr/bin/env python3
"""
实验8 第三章 Batch 2A — TextCNN 图表 (图3-13 ~ 图3-16)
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
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch2a_textcnn"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DPI = 300

# ── Font ──
FP = Path.home() / ".fonts" / "msyh.ttc"
FP_BOLD = Path.home() / ".fonts" / "msyhbd.ttc"
if FP.exists():
    fm.fontManager.addfont(str(FP))
    FONT = fm.FontProperties(fname=str(FP)).get_name()
    if FP_BOLD.exists():
        fm.fontManager.addfont(str(FP_BOLD))
else:
    for n in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]:
        if n in {f.name for f in fm.fontManager.ttflist}:
            FONT = n; break
    else:
        FONT = "DejaVu Sans"
plt.rcParams["font.family"] = FONT
plt.rcParams["axes.unicode_minus"] = False
print(f"Font: {FONT}")

# ── Data paths ──
METRICS_PATH = BASE_DIR / "outputs" / "exp8_step35_textcnn" / "textcnn_metrics.csv"
HISTORY_PATH = BASE_DIR / "outputs" / "exp8_step35_textcnn" / "training_history.csv"
CVSUMMARY_PATH = BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_summary.csv"
BASELINE_PATH = BASE_DIR / "outputs" / "exp8_step2_baselines" / "metrics.csv"


# ═══════════════════════════════════════════════════════════
# Figure 3-13: TextCNN Architecture Flowchart
# ═══════════════════════════════════════════════════════════
def figure_3_13():
    XW, YH = 12.0, 3.2
    fig, ax = plt.subplots(figsize=(XW, YH), dpi=DPI, facecolor="white")
    ax.set_xlim(0, XW); ax.set_ylim(0, YH)
    ax.set_aspect("auto"); ax.axis("off")

    fig.suptitle("TextCNN 模型结构示意图", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.96)

    # Row 1: main flow
    nodes_r1 = [
        "文本输入", "分词与\n词索引", "Embedding\n层 (128d)",
        "多尺度卷积\n(3/4/5-gram)", "最大池化", "特征拼接", "全连接\n分类", "输出\n0 / 1"
    ]
    n = len(nodes_r1)
    NW, NH = 1.25, 0.52
    GAP = 0.18
    total_w = n * NW + (n - 1) * GAP
    start_x = (XW - total_w) / 2
    cy = YH * 0.48

    colors = ["#D6E4F0", "#C5D9EC", "#B4CEE8", "#A3C3E4",
              "#92B8E0", "#81ADDC", "#70A2D8", "#5F97D4"]

    def node(ax, x, y, w, h, text, fc, ec="#6A9ECB"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                             facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=3)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=7.8, fontweight="bold", color="#1a1a1a", zorder=4, linespacing=1.2)

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#777", lw=1.2), zorder=2)

    for i, lab in enumerate(nodes_r1):
        node(ax, start_x + i*(NW+GAP), cy - NH/2, NW, NH, lab, colors[i])

    for i in range(n - 1):
        x1 = start_x + i*(NW+GAP) + NW
        x2 = start_x + (i+1)*(NW+GAP)
        arrow(ax, x1 + GAP*0.1, cy, x2 - GAP*0.1, cy)

    out = OUTPUT_DIR / "figure_3_13_textcnn_architecture.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-13 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-14: TextCNN Input Length Comparison
# ═══════════════════════════════════════════════════════════
def figure_3_14():
    df = pd.read_csv(METRICS_PATH)
    df_512 = df[df["config_name"] == "TextCNN-512"].iloc[0]
    df_1024 = df[df["config_name"] == "TextCNN-1024"].iloc[0]

    labels = ["TextCNN-512", "TextCNN-1024"]
    acc_vals = [df_512["val_accuracy"], df_1024["val_accuracy"]]
    f1_vals = [df_512["val_f1"], df_1024["val_f1"]]

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=DPI, facecolor="white")

    x = np.arange(len(labels))
    width = 0.28
    b1 = ax.bar(x - width/2, acc_vals, width, label="Accuracy",
                color="#5F97D4", zorder=3)
    b2 = ax.bar(x + width/2, f1_vals, width, label="F1",
                color="#E8A840", zorder=3)

    for b in b1:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.0005,
                f"{b.get_height():.4f}", ha="center", va="bottom",
                fontsize=9, fontweight="semibold", color="#1a1a1a")
    for b in b2:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.0005,
                f"{b.get_height():.4f}", ha="center", va="bottom",
                fontsize=9, fontweight="semibold", color="#1a1a1a")

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10, color="#1a1a1a")
    ax.set_ylabel("指标值", fontsize=10, color="#1a1a1a")
    ax.set_ylim(0.990, 0.997)

    ax.legend(frameon=True, facecolor="white", framealpha=0.8,
              edgecolor="lightgrey", fontsize=9,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, labelcolor="#1a1a1a")

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="dimgrey")
    ax.grid(axis="y", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values(): sp.set_visible(False)

    fig.suptitle("TextCNN 不同输入长度结果对比", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out = OUTPUT_DIR / "figure_3_14_textcnn_length_comparison.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-14 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-15: TextCNN Training Curves (dual panel)
# ═══════════════════════════════════════════════════════════
def figure_3_15():
    df = pd.read_csv(HISTORY_PATH)
    df_512 = df[df["config_name"] == "TextCNN-512"].copy()
    epochs = df_512["epoch"].values
    train_loss = df_512["train_loss"].values
    val_loss   = df_512["val_loss"].values
    val_acc    = df_512["val_accuracy"].values
    val_f1     = df_512["val_f1"].values

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 5.8), dpi=DPI,
                                   facecolor="white", sharex=True)

    # ── Top: Loss ──
    ax1.plot(epochs, train_loss, "o-", color="#5F97D4", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="训练损失 (Train Loss)")
    ax1.plot(epochs, val_loss, "s--", color="#d62728", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="验证损失 (Val Loss)")

    for e, tv, vv in zip(epochs, train_loss, val_loss):
        ax1.text(e, tv + 0.008, f"{tv:.3f}", ha="center", va="bottom",
                 fontsize=6.5, color="#5F97D4")
        ax1.text(e, vv - 0.008, f"{vv:.3f}", ha="center", va="top",
                 fontsize=6.5, color="#d62728")

    ax1.set_ylabel("损失 (Loss)", fontsize=10, color="#1a1a1a")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.8,
               edgecolor="lightgrey", fontsize=8,
               loc="upper right", labelcolor="#1a1a1a")
    ax1.set_title("训练与验证损失", fontsize=11, fontweight="bold",
                  color="#1a1a1a", loc="center", pad=6)

    # ── Bottom: Val Accuracy & F1 ──
    ax2.plot(epochs, val_acc, "o-", color="#5F97D4", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="验证准确率 (Val Acc)")
    ax2.plot(epochs, val_f1, "s--", color="#E8A840", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="验证 F1 (Val F1)")

    for e, a, f in zip(epochs, val_acc, val_f1):
        ax2.text(e, a - 0.003, f"{a:.4f}", ha="center", va="top",
                 fontsize=6.5, color="#5F97D4")
        ax2.text(e, f + 0.003, f"{f:.4f}", ha="center", va="bottom",
                 fontsize=6.5, color="#E8A840")

    ax2.set_xlabel("训练轮次 (Epoch)", fontsize=10, color="#1a1a1a")
    ax2.set_ylabel("指标值", fontsize=10, color="#1a1a1a")
    ax2.set_xticks(epochs)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.8,
               edgecolor="lightgrey", fontsize=8,
               loc="lower right", labelcolor="#1a1a1a")
    ax2.set_title("验证准确率与 F1", fontsize=11, fontweight="bold",
                  color="#1a1a1a", loc="center", pad=6)

    for ax in (ax1, ax2):
        ax.tick_params(axis="both", which="both", length=0)
        ax.tick_params(axis="y", labelcolor="dimgrey")
        ax.tick_params(axis="x", labelcolor="#1a1a1a")
        ax.grid(axis="y", alpha=0.4, linewidth=0.5, color="#d0d0d0")
        for sp in ax.spines.values(): sp.set_visible(False)

    fig.suptitle("TextCNN 训练过程曲线", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = OUTPUT_DIR / "figure_3_15_textcnn_training_curve.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-15 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-16: TextCNN vs Traditional Baselines
# ═══════════════════════════════════════════════════════════
def figure_3_16():
    # Gather data from sources
    # LSVC-Cfg9 from cv_summary
    cv_sum = pd.read_csv(CVSUMMARY_PATH)
    lsvc_cfg9 = cv_sum[cv_sum["config_name"] == "LSVC-Cfg9"].iloc[0]

    # LinearSVC baseline from step2
    bl = pd.read_csv(BASELINE_PATH)
    lsvc_base = bl[(bl["model_name"] == "LinearSVC") & (bl["feature_type"] == "word")].iloc[0]

    # TextCNN-512 from metrics
    tcnn = pd.read_csv(METRICS_PATH)
    tcnn_512 = tcnn[tcnn["config_name"] == "TextCNN-512"].iloc[0]

    labels = ["LSVC-Cfg9 (5折CV)", "LinearSVC (word)", "TextCNN-512"]
    values = [lsvc_cfg9["mean_accuracy"], lsvc_base["accuracy"], tcnn_512["val_accuracy"]]

    # Sort descending
    order = np.argsort(values)[::-1]
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 3.0), dpi=DPI, facecolor="white")
    n = len(labels)
    ypos = list(range(n-1, -1, -1))
    colors = ["#2a4a7f", "#5F97D4", "#A3C3E4"]

    ax.barh(ypos, values, height=0.48, color=colors, zorder=3)

    for yp, v in zip(ypos, values):
        ax.text(v + 0.001, yp, f"{v:.6f}", ha="left", va="center",
                fontsize=10, fontweight="semibold", color="#1a1a1a")

    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("准确率 (Accuracy)", fontsize=10, color="#1a1a1a")
    ax.set_xlim(0.992, values[0] + 0.0025)

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a"); ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(axis="x", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values(): sp.set_visible(False)

    fig.suptitle("TextCNN 与传统强基线准确率对比", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    out = OUTPUT_DIR / "figure_3_16_textcnn_vs_traditional_baseline.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-16 → {out}")


# ═══════════════════════════════════════════════════════════
# Index
# ═══════════════════════════════════════════════════════════
def write_index():
    rows = [
        {"figure_id": "图3-13", "title": "TextCNN 模型结构示意图",
         "filename": "figure_3_13_textcnn_architecture.png",
         "section": "3.6", "insertion_anchor": "TextCNN模型介绍段落",
         "source_data": "无 (手绘示意图)", "status": "generated",
         "notes": "8节点横向流程图，蓝色渐变配色"},
        {"figure_id": "图3-14", "title": "TextCNN 不同输入长度结果对比",
         "filename": "figure_3_14_textcnn_length_comparison.png",
         "section": "3.6", "insertion_anchor": "输入长度实验段落",
         "source_data": "textcnn_metrics.csv (TextCNN-512 + TextCNN-1024)",
         "status": "generated",
         "notes": f"TextCNN-512 acc=0.994667, f1=0.994253; TextCNN-1024 acc=0.993333, f1=0.992790"},
        {"figure_id": "图3-15", "title": "TextCNN 训练过程曲线",
         "filename": "figure_3_15_textcnn_training_curve.png",
         "section": "3.6", "insertion_anchor": "训练过程描述段落",
         "source_data": "training_history.csv (TextCNN-512, 7 epochs)",
         "status": "generated",
         "notes": "双面板：上=Loss曲线，下=Val Accuracy/F1曲线"},
        {"figure_id": "图3-16", "title": "TextCNN 与传统强基线准确率对比",
         "filename": "figure_3_16_textcnn_vs_traditional_baseline.png",
         "section": "3.6", "insertion_anchor": "TextCNN小结/对比段落",
         "source_data": "cv_summary.csv + metrics.csv + textcnn_metrics.csv",
         "status": "generated",
         "notes": "LSVC-Cfg9(0.998233) > LinearSVC(0.997500) > TextCNN-512(0.994667)"},
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "figures_index.csv", index=False, encoding="utf-8-sig")
    print(f"\n  [OK] figures_index.csv saved")


# ═══════════════════════════════════════════════════════════
def verify():
    print("\n=== Self Check ===")
    from PIL import Image
    for fn in sorted(OUTPUT_DIR.glob("*.png")):
        img = Image.open(fn)
        w, h = img.size; sz = fn.stat().st_size // 1024
        dpi = img.info.get("dpi", (0, 0))
        tb = img.crop((0, int(h*0.02), w, int(h*0.08)))
        cw = tb.width
        L = sum(1 for x in range(0, cw//2, 3) for y in range(0, tb.height, 3)
                if sum(tb.getpixel((x, y))[:3]) < 600)
        R = sum(1 for x in range(cw//2, cw, 3) for y in range(0, tb.height, 3)
                if sum(tb.getpixel((x, y))[:3]) < 600)
        ratio = min(L, R)/max(L, R) if (L+R) > 0 else -1
        ts = "CENTERED" if ratio > 0.45 else "OFF"
        print(f"  [OK] {fn.name}  {w}x{h} {dpi[0]:.0f}DPI {sz}KB  title:{ts}({ratio:.3f})")


def main():
    print("=== Batch 2A: TextCNN 图表 (图3-13 ~ 图3-16) ===\n")
    figure_3_13()
    figure_3_14()
    figure_3_15()
    figure_3_16()
    write_index()
    verify()
    print(f"\nDone → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
