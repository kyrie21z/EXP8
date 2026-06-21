#!/usr/bin/env python3
"""
Batch 2A Fix: 重做图3-13 (TextCNN 架构图) + 图3-15 (训练曲线去重叠)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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


# ═══════════════════════════════════════════════════════════
# Figure 3-13: TextCNN Architecture — parallel convolution branches
# ═══════════════════════════════════════════════════════════
def figure_3_13_redesign():
    XW, YH = 12.0, 5.8
    fig, ax = plt.subplots(figsize=(XW, YH), dpi=DPI, facecolor="white")
    ax.set_xlim(0, XW); ax.set_ylim(0, YH)
    ax.set_aspect("auto"); ax.axis("off")

    fig.suptitle("TextCNN 模型结构示意图", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.97)

    # ── Layout grid ──
    # Left column: input → tokenize → embedding
    # Middle: 3 parallel conv+pool branches
    # Right: concat → dropout → FC → output

    NW, NH = 1.2, 0.42

    def node(x, y, w, h, text, fc="#D6E4F0", ec="#6A9ECB", fs=7.2):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                             facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=3)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="#1a1a1a", zorder=4, linespacing=1.2)

    def arrow(x1, y1, x2, y2, lw=1.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#888", lw=lw), zorder=2)

    # ── Column positions ──
    col0 = 0.35    # input
    col1 = 1.85    # tokenize
    col2 = 3.35    # embedding
    col3 = 5.15    # conv branches
    col4 = 7.15    # pool
    col5 = 8.55    # concat
    col6 = 9.85    # dropout/FC/output

    # ── Left pathway: input → tokenize → embedding ──
    node(col0, YH*0.42, NW, NH, "文本输入", fc="#D6E4F0")
    node(col1, YH*0.42, NW, NH, "分词与\n词索引", fc="#C5D9EC")
    node(col2, YH*0.42, NW, NH, "Embedding\n层 (128d)", fc="#B4CEE8")
    arrow(col0 + NW, YH*0.42 + NH/2, col1, YH*0.42 + NH/2)
    arrow(col1 + NW, YH*0.42 + NH/2, col2, YH*0.42 + NH/2)

    # ── Three parallel conv branches ──
    branch_ys = [YH*0.68, YH*0.42, YH*0.16]  # top, middle, bottom
    conv_labels = ["Conv\nkernel=3", "Conv\nkernel=4", "Conv\nkernel=5"]
    pool_labels = ["Max\nPooling", "Max\nPooling", "Max\nPooling"]
    conv_colors = ["#A3C3E4", "#92B8E0", "#81ADDC"]

    # Horizontal connector from embedding to three branches
    split_x = col2 + NW
    split_y_mid = YH*0.42 + NH/2
    for by in branch_ys:
        arrow(split_x, split_y_mid, split_x + 0.6, by + NH/2, lw=0.9)
    # Main flow arrow continues to middle branch
    arrow(split_x, split_y_mid, col3, branch_ys[1] + NH/2)

    for i, by in enumerate(branch_ys):
        node(col3, by, NW, NH, conv_labels[i], fc=conv_colors[i], fs=6.8)
        node(col4, by, NW, NH, pool_labels[i], fc="#D6E4F0", fs=6.8)
        arrow(col3 + NW, by + NH/2, col4, by + NH/2)
        # Arrow from pool to concat
        arrow(col4 + NW, by + NH/2, col5 + NW*0.25, YH*0.42 + NH/2, lw=0.9)

    # ── Right pathway: concat → dropout → FC → output ──
    node(col5, YH*0.42, NW, NH, "特征拼接\nConcatenate", fc="#70A2D8")
    node(col6, YH*0.70, NW-0.1, NH*0.8, "Dropout\n(0.5)", fc="#D6E4F0", fs=6.5)
    node(col6, YH*0.42, NW-0.1, NH*0.8, "全连接\nFully Connected", fc="#5F97D4", fs=6.5)
    node(col6, YH*0.14, NW-0.1, NH*0.8, "Sigmoid\n输出 0/1", fc="#C5D9EC", fs=6.5)

    arrow(col5 + NW, YH*0.42 + NH/2, col6, YH*0.42 + NH*0.4)

    out = OUTPUT_DIR / "figure_3_13_textcnn_architecture.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-13 redesigned → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-15: Training Curves — sparse annotations, clean layout
# ═══════════════════════════════════════════════════════════
def figure_3_15_fix():
    df = pd.read_csv(BASE_DIR / "outputs" / "exp8_step35_textcnn" / "training_history.csv")
    df512 = df[df["config_name"] == "TextCNN-512"].copy()
    epochs = df512["epoch"].values
    train_loss = df512["train_loss"].values
    val_loss   = df512["val_loss"].values
    val_acc    = df512["val_accuracy"].values
    val_f1     = df512["val_f1"].values

    # Best epoch indices
    best_loss_idx = np.argmin(val_loss)
    best_acc_idx  = np.argmax(val_acc)
    best_f1_idx   = np.argmax(val_f1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.0), dpi=DPI,
                                   facecolor="white", sharex=True)

    # ── Top: Loss (sparse annotations) ──
    ax1.plot(epochs, train_loss, "o-", color="#5F97D4", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="训练损失 (Train Loss)")
    ax1.plot(epochs, val_loss, "s--", color="#d62728", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="验证损失 (Val Loss)")

    # Annotate only: epoch 1, best val_loss, last epoch
    key_epochs = [1, int(epochs[best_loss_idx]), int(epochs[-1])]
    for e_idx in [0, best_loss_idx, len(epochs)-1]:
        e = int(epochs[e_idx])
        if e in key_epochs or True:  # annotate sparse
            tv, vv = train_loss[e_idx], val_loss[e_idx]
            ax1.annotate(f"{tv:.3f}", (e, tv), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=6.5, color="#5F97D4",
                        fontweight="semibold")
            ax1.annotate(f"{vv:.3f}", (e, vv), textcoords="offset points",
                        xytext=(0, -12), ha="center", fontsize=6.5, color="#d62728",
                        fontweight="semibold")

    ax1.set_ylabel("损失 (Loss)", fontsize=10, color="#1a1a1a")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.8,
               edgecolor="lightgrey", fontsize=8.5,
               loc="upper right", labelcolor="#1a1a1a")
    ax1.set_title("训练与验证损失", fontsize=11, fontweight="bold",
                  color="#1a1a1a", loc="center", pad=10)

    # ── Bottom: Val Accuracy & F1 (sparse annotations) ──
    ax2.plot(epochs, val_acc, "o-", color="#5F97D4", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="验证准确率 (Val Acc)")
    ax2.plot(epochs, val_f1, "s--", color="#E8A840", linewidth=1.5, markersize=6,
             markerfacecolor="white", markeredgewidth=1.2, zorder=4, label="验证 F1 (Val F1)")

    # Annotate only: epoch 1, best acc, best f1, last epoch
    for e_idx in [0, len(epochs)-1]:
        a, f = val_acc[e_idx], val_f1[e_idx]
        ax2.annotate(f"{a:.4f}", (epochs[e_idx], a), textcoords="offset points",
                    xytext=(0, -12), ha="center", fontsize=6.5, color="#5F97D4",
                    fontweight="semibold")
        ax2.annotate(f"{f:.4f}", (epochs[e_idx], f), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=6.5, color="#E8A840",
                    fontweight="semibold")
    # Best acc point
    e_best = int(epochs[best_acc_idx])
    ax2.annotate(f"{val_acc[best_acc_idx]:.4f}", (e_best, val_acc[best_acc_idx]),
                textcoords="offset points", xytext=(0, -12), ha="center",
                fontsize=6.5, color="#5F97D4", fontweight="semibold")
    # Best f1 point (only if different from best acc)
    if best_f1_idx != best_acc_idx:
        e_bf = int(epochs[best_f1_idx])
        ax2.annotate(f"{val_f1[best_f1_idx]:.4f}", (e_bf, val_f1[best_f1_idx]),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=6.5, color="#E8A840", fontweight="semibold")

    ax2.set_xlabel("训练轮次 (Epoch)", fontsize=10, color="#1a1a1a")
    ax2.set_ylabel("指标值", fontsize=10, color="#1a1a1a")
    ax2.set_xticks(epochs)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.8,
               edgecolor="lightgrey", fontsize=8.5,
               loc="lower right", labelcolor="#1a1a1a")
    ax2.set_title("验证准确率与 F1", fontsize=11, fontweight="bold",
                  color="#1a1a1a", loc="center", pad=10)

    for ax in (ax1, ax2):
        ax.tick_params(axis="both", which="both", length=0)
        ax.tick_params(axis="y", labelcolor="dimgrey")
        ax.tick_params(axis="x", labelcolor="#1a1a1a")
        ax.grid(axis="y", alpha=0.4, linewidth=0.5, color="#d0d0d0")
        for sp in ax.spines.values(): sp.set_visible(False)

    # Extra top margin in subplots to prevent annotation/title overlap
    ax1.set_ylim(-0.02, train_loss.max() + 0.06)
    ylo2 = min(val_acc.min(), val_f1.min()) - 0.005
    yhi2 = max(val_acc.max(), val_f1.max()) + 0.005
    ax2.set_ylim(ylo2, yhi2)

    fig.suptitle("TextCNN 训练过程曲线", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out = OUTPUT_DIR / "figure_3_15_textcnn_training_curve.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-15 fixed → {out}")


# ═══════════════════════════════════════════════════════════
def verify():
    print("\n=== Self Check ===")
    from PIL import Image
    for fn_name in ["figure_3_13_textcnn_architecture.png",
                    "figure_3_15_textcnn_training_curve.png"]:
        fp = OUTPUT_DIR / fn_name
        if not fp.exists():
            print(f"  [MISS] {fn_name}"); continue
        img = Image.open(fp)
        w, h = img.size; sz = fp.stat().st_size // 1024
        dpi = img.info.get("dpi", (0, 0))
        # Title centering
        tb = img.crop((0, int(h*0.015), w, int(h*0.08)))
        cw = tb.width
        L = sum(1 for x in range(0, cw//2, 3) for y in range(0, tb.height, 3)
                if sum(tb.getpixel((x, y))[:3]) < 600)
        R = sum(1 for x in range(cw//2, cw, 3) for y in range(0, tb.height, 3)
                if sum(tb.getpixel((x, y))[:3]) < 600)
        ratio = min(L, R)/max(L, R) if (L+R) > 0 else -1
        ts = "CENTERED" if ratio > 0.45 else "OFF"
        # Check for parallel structure indicator: 3 colored patches in middle x-region
        mid_strip = img.crop((int(w*0.4), 0, int(w*0.6), h))
        ms_data = list(mid_strip.getdata())
        colored = sum(1 for px in ms_data if sum(px[:3]) < 650 and sum(px[:3]) > 10)
        print(f"  [OK] {fn_name}  {w}x{h} {dpi[0]:.0f}DPI {sz}KB  "
              f"title:{ts}({ratio:.3f})  mid_content:{colored}px")


def main():
    print("=== Batch 2A Fix: 重做 3-13 + 修复 3-15 ===\n")
    figure_3_13_redesign()
    figure_3_15_fix()
    verify()
    print(f"\nDone → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
