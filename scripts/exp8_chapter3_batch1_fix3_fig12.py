#!/usr/bin/env python3
"""
Batch1-Fix3: 图3-12 版式微调 —— mean f1 标注移至橙色虚线上方
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch1_traditional_final_v2"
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


def main():
    cv = pd.read_csv(BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_results.csv")
    df = cv[cv["config_name"] == "LSVC-Cfg9"].copy().sort_values("fold")

    folds = [f"折 {int(f)}" for f in df["fold"].values]
    x = np.arange(len(folds))
    acc = df["accuracy"].values
    f1  = df["f1"].values
    mean_acc = acc.mean()
    mean_f1  = f1.mean()

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=DPI, facecolor="white")

    ax.plot(x, acc, "o-", color="#5F97D4", linewidth=1.6, markersize=8,
            markerfacecolor="white", markeredgewidth=1.5, zorder=4, label="Accuracy")
    ax.plot(x, f1, "s--", color="#E8A840", linewidth=1.6, markersize=7,
            markerfacecolor="white", markeredgewidth=1.5, zorder=4, label="F1")

    ax.axhline(y=mean_acc, color="#2a4a7f", linewidth=0.9, linestyle="--", alpha=0.5, zorder=2)
    ax.axhline(y=mean_f1, color="#B8781A", linewidth=0.9, linestyle="--", alpha=0.5, zorder=2)

    for i in range(len(x)):
        ax.text(x[i], acc[i] + 0.00007, f"{acc[i]:.4f}", ha="center", va="bottom",
                fontsize=6.8, color="#2a4a7f", fontweight="semibold")
        ax.text(x[i], f1[i] - 0.00012, f"{f1[i]:.4f}", ha="center", va="top",
                fontsize=6.8, color="#B8781A", fontweight="semibold")

    # ── Fix: both mean annotations ABOVE their respective dashed lines ──
    xr = len(x) - 0.3
    # mean_acc above blue dashed line
    ax.text(xr, mean_acc + 0.00005, f"mean acc = {mean_acc:.6f}",
            fontsize=8, color="#2a4a7f", fontweight="semibold", va="bottom", ha="right")
    # mean_f1 above orange dashed line (was below, now above)
    ax.text(xr, mean_f1 + 0.00005, f"mean f1 = {mean_f1:.6f}",
            fontsize=8, color="#B8781A", fontweight="semibold", va="bottom", ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels(folds, fontsize=10, color="#1a1a1a")
    ax.set_ylabel("指标值", fontsize=10, color="#1a1a1a")

    ylo = min(acc.min(), f1.min()) - 0.0003
    yhi = max(acc.max(), f1.max()) + 0.0004
    ax.set_ylim(ylo, yhi)

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="dimgrey")
    ax.grid(axis="y", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.legend(frameon=True, facecolor="white", framealpha=0.8,
              edgecolor="lightgrey", fontsize=9,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, labelcolor="#1a1a1a")

    fig.suptitle("LSVC-Cfg9 5 折交叉验证结果", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.96, 0.93])

    out = OUTPUT_DIR / "figure_3_12_lsvc_cfg9_cv_result_final.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Self-check
    from PIL import Image
    img = Image.open(out)
    w, h = img.size
    tb = img.crop((0, int(h*0.02), w, int(h*0.08)))
    cw = tb.width
    L = sum(1 for x in range(0, cw//2, 3) for y in range(0, tb.height, 3)
            if sum(tb.getpixel((x, y))[:3]) < 600)
    R = sum(1 for x in range(cw//2, cw, 3) for y in range(0, tb.height, 3)
            if sum(tb.getpixel((x, y))[:3]) < 600)
    ratio = min(L, R) / max(L, R) if (L + R) > 0 else -1

    print(f"Output: {out}")
    print(f"Size: {w}x{h}, {img.info.get('dpi',(0,))[0]:.0f} DPI, {out.stat().st_size//1024} KB")
    print(f"Title centering: ratio={ratio:.3f} ({'CENTERED' if ratio > 0.45 else 'OFF'})")
    print("Fix: mean f1 annotation moved above orange dashed line ✓")


if __name__ == "__main__":
    main()
