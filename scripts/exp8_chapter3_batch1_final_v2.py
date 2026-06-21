#!/usr/bin/env python3
"""
实验8 Batch1-Fix2: 图3-10/3-11 改为点估计+误差棒, 图3-12 改为折线图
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
# Data
# ═══════════════════════════════════════════════════════════
def load_cv_summary():
    return pd.read_csv(BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_summary.csv")

def load_cv_results():
    cv = pd.read_csv(BASE_DIR / "outputs" / "exp8_step3_tuning" / "cv_results.csv")
    return cv[cv["config_name"] == "LSVC-Cfg9"].copy().sort_values("fold")


# ═══════════════════════════════════════════════════════════
# Figure 3-10: Dot plot + horizontal error bars — accuracy
# ═══════════════════════════════════════════════════════════
def figure_3_10_v2():
    df = load_cv_summary()
    df = df.sort_values("mean_accuracy", ascending=True)  # ascending for y=0..n-1 where top=high
    labels = df["config_name"].tolist()
    means = df["mean_accuracy"].values
    stds  = df["std_accuracy"].values

    n = len(labels)
    ypos = list(range(n))
    colors = ["#d62728" if lb == "LSVC-Cfg9" else "#5F97D4" for lb in labels]
    sizes  = [72 if lb == "LSVC-Cfg9" else 45 for lb in labels]
    zords  = [5 if lb == "LSVC-Cfg9" else 3 for lb in labels]
    ewidths = [2.0 if lb == "LSVC-Cfg9" else 1.2 for lb in labels]

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=DPI, facecolor="white")

    # Draw error bars + scatter points
    for i in range(n):
        ax.errorbar(means[i], ypos[i], xerr=stds[i], fmt="none",
                    ecolor=colors[i], elinewidth=ewidths[i], capsize=3,
                    capthick=ewidths[i], zorder=2)
        ax.scatter(means[i], ypos[i], s=sizes[i], c=colors[i], zorder=zords[i],
                   edgecolors="white", linewidth=0.5)

    # Value labels: placed AFTER error bar right end
    for i in range(n):
        label_x = means[i] + stds[i] + 0.00008
        ax.text(label_x, ypos[i], f"{means[i]:.6f}", ha="left", va="center",
                fontsize=8.0, fontweight="semibold", color="#1a1a1a")

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("5 折平均准确率（局部放大）", fontsize=10, color="#1a1a1a")

    # Auto x-range
    xmin = (means - stds).min() - 0.0001
    xmax = (means + stds).max() + 0.0003
    ax.set_xlim(xmin, xmax)

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a")
    ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(axis="x", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.suptitle("LinearSVC 参数调优准确率对比", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = OUTPUT_DIR / "figure_3_10_lsvc_cfg_accuracy_comparison_v2.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-10 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-11: Dot plot + horizontal error bars — F1
# ═══════════════════════════════════════════════════════════
def figure_3_11_v2():
    df = load_cv_summary()
    df = df.sort_values("mean_f1", ascending=True)
    labels = df["config_name"].tolist()
    means = df["mean_f1"].values
    stds  = df["std_f1"].values

    n = len(labels)
    ypos = list(range(n))
    colors = ["#d62728" if lb == "LSVC-Cfg9" else "#5F97D4" for lb in labels]
    sizes  = [72 if lb == "LSVC-Cfg9" else 45 for lb in labels]
    zords  = [5 if lb == "LSVC-Cfg9" else 3 for lb in labels]
    ewidths = [2.0 if lb == "LSVC-Cfg9" else 1.2 for lb in labels]

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=DPI, facecolor="white")

    for i in range(n):
        ax.errorbar(means[i], ypos[i], xerr=stds[i], fmt="none",
                    ecolor=colors[i], elinewidth=ewidths[i], capsize=3,
                    capthick=ewidths[i], zorder=2)
        ax.scatter(means[i], ypos[i], s=sizes[i], c=colors[i], zorder=zords[i],
                   edgecolors="white", linewidth=0.5)

    for i in range(n):
        label_x = means[i] + stds[i] + 0.00008
        ax.text(label_x, ypos[i], f"{means[i]:.6f}", ha="left", va="center",
                fontsize=8.0, fontweight="semibold", color="#1a1a1a")

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("5 折平均 F1 值（局部放大）", fontsize=10, color="#1a1a1a")

    xmin = (means - stds).min() - 0.0001
    xmax = (means + stds).max() + 0.0003
    ax.set_xlim(xmin, xmax)

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="#1a1a1a")
    ax.tick_params(axis="x", labelcolor="dimgrey")
    ax.grid(axis="x", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.suptitle("LinearSVC 参数调优 F1 值对比", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = OUTPUT_DIR / "figure_3_11_lsvc_cfg_f1_comparison_v2.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-11 → {out}")


# ═══════════════════════════════════════════════════════════
# Figure 3-12: Line chart — not bar chart
# ═══════════════════════════════════════════════════════════
def figure_3_12_v2():
    df = load_cv_results()
    folds = [f"折 {int(f)}" for f in df["fold"].values]
    x = np.arange(len(folds))
    acc = df["accuracy"].values
    f1  = df["f1"].values
    mean_acc = acc.mean()
    mean_f1  = f1.mean()

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=DPI, facecolor="white")

    # Lines + markers
    ax.plot(x, acc, "o-", color="#5F97D4", linewidth=1.6, markersize=8,
            markerfacecolor="white", markeredgewidth=1.5, zorder=4, label="Accuracy")
    ax.plot(x, f1, "s--", color="#E8A840", linewidth=1.6, markersize=7,
            markerfacecolor="white", markeredgewidth=1.5, zorder=4, label="F1")

    # Mean dashed horizontals
    ax.axhline(y=mean_acc, color="#2a4a7f", linewidth=0.9, linestyle="--",
               alpha=0.5, zorder=2)
    ax.axhline(y=mean_f1, color="#B8781A", linewidth=0.9, linestyle="--",
               alpha=0.5, zorder=2)

    # Value labels: small, offset above/below points
    for i in range(len(x)):
        ax.text(x[i], acc[i] + 0.00007, f"{acc[i]:.4f}", ha="center", va="bottom",
                fontsize=6.8, color="#2a4a7f", fontweight="semibold")
        ax.text(x[i], f1[i] - 0.00012, f"{f1[i]:.4f}", ha="center", va="top",
                fontsize=6.8, color="#B8781A", fontweight="semibold")

    # Mean annotations at right
    xr = len(x) - 0.3
    ax.text(xr, mean_acc + 0.00003, f"mean acc = {mean_acc:.6f}",
            fontsize=8, color="#2a4a7f", fontweight="semibold", va="bottom", ha="right")
    ax.text(xr, mean_f1 - 0.00008, f"mean f1 = {mean_f1:.6f}",
            fontsize=8, color="#B8781A", fontweight="semibold", va="top", ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels(folds, fontsize=10, color="#1a1a1a")
    ax.set_ylabel("指标值", fontsize=10, color="#1a1a1a")

    # Auto y-range around data
    ylo = min(acc.min(), f1.min()) - 0.0003
    yhi = max(acc.max(), f1.max()) + 0.0004
    ax.set_ylim(ylo, yhi)

    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="y", labelcolor="dimgrey")
    ax.grid(axis="y", alpha=0.4, linewidth=0.5, color="#d0d0d0")
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Legend outside above, centered — don't overlap title
    ax.legend(frameon=True, facecolor="white", framealpha=0.8,
              edgecolor="lightgrey", fontsize=9,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, labelcolor="#1a1a1a")

    fig.suptitle("LSVC-Cfg9 5 折交叉验证结果", fontsize=13, fontweight="bold",
                 color="#1a1a1a", x=0.5, ha="center", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.96, 0.93])

    out = OUTPUT_DIR / "figure_3_12_lsvc_cfg9_cv_result_v2.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 3-12 → {out}")


# ═══════════════════════════════════════════════════════════
# Index
# ═══════════════════════════════════════════════════════════
def write_index():
    rows = [
        {"figure_id": "图3-10", "output_file": "figure_3_10_lsvc_cfg_accuracy_comparison_v2.png",
         "chart_type": "点估计+水平误差棒", "data_source": "cv_summary.csv → mean_accuracy/std_accuracy",
         "status": "redesigned", "notes": "LSVC-Cfg9红色圆点突出，其他蓝色；数值在误差棒右侧"},
        {"figure_id": "图3-11", "output_file": "figure_3_11_lsvc_cfg_f1_comparison_v2.png",
         "chart_type": "点估计+水平误差棒", "data_source": "cv_summary.csv → mean_f1/std_f1",
         "status": "redesigned", "notes": "与图3-10风格统一；LSVC-Cfg9红色突出"},
        {"figure_id": "图3-12", "output_file": "figure_3_12_lsvc_cfg9_cv_result_v2.png",
         "chart_type": "折线图", "data_source": "cv_results.csv → LSVC-Cfg9 5折",
         "status": "redesigned", "notes": "Accuracy实线圆点，F1虚线方点；mean标注在右侧；图例在上方"},
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "final_v2_figures_index.csv", index=False, encoding="utf-8-sig")
    print(f"\n  [OK] final_v2_figures_index.csv saved")


# ═══════════════════════════════════════════════════════════
def verify():
    print("\n=== Self Check ===")
    for fn in sorted(OUTPUT_DIR.glob("*.png")):
        from PIL import Image
        img = Image.open(fn)
        w, h = img.size
        sz = fn.stat().st_size // 1024
        dpi = img.info.get("dpi", (0, 0))
        # Title band centering
        tb = img.crop((0, int(h*0.02), w, int(h*0.08)))
        cw = tb.width
        L = sum(1 for x in range(0, cw//2, 3) for y in range(0, tb.height, 3)
                if sum(tb.getpixel((x, y))[:3]) < 600)
        R = sum(1 for x in range(cw//2, cw, 3) for y in range(0, tb.height, 3)
                if sum(tb.getpixel((x, y))[:3]) < 600)
        ratio = min(L, R) / max(L, R) if (L + R) > 0 else -1
        t_status = "CENTERED" if ratio > 0.45 else ("LEFT" if L > R else "RIGHT")
        print(f"  [OK] {fn.name}  {w}x{h} {dpi[0]:.0f}DPI {sz}KB  title:{t_status}({ratio:.3f})")


def main():
    print("=== Batch1-Fix2: 图3-10/11→点估计+误差棒, 图3-12→折线图 ===\n")
    figure_3_10_v2()
    figure_3_11_v2()
    figure_3_12_v2()
    write_index()
    verify()
    print(f"\nDone → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
