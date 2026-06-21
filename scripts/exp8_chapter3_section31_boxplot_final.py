"""
Refine boxplot: text length by label — black text for Word clarity,
subdued outliers, clean mean annotations, 300 DPI.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_section31"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Font setup: Microsoft YaHei ---
font_path = Path.home() / ".fonts" / "msyh.ttc"
if font_path.exists():
    fm.fontManager.addfont(str(font_path))
    font_prop = fm.FontProperties(fname=str(font_path))
    plt.rcParams["font.family"] = font_prop.get_name()
else:
    for name in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]:
        if name in {f.name for f in fm.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            break
plt.rcParams["axes.unicode_minus"] = False


def main():
    # --- Data ---
    df_train = pd.read_parquet(TRAIN_PATH)
    texts = df_train["text"].to_numpy(dtype=str, na_value="")
    labels = df_train["generated"].to_numpy(dtype=int, na_value=0)
    human_lengths = np.array([len(t) for t in texts[labels == 0]])
    ai_lengths = np.array([len(t) for t in texts[labels == 1]])

    # --- Constants ---
    DPI = 300
    BOX_COLORS = ["#4472C4", "#C0504D"]  # blue (human), red (AI)
    BOX_ALPHA = 0.60
    OUTLIER_COLOR = "#888888"  # mid-grey outliers
    OUTLIER_ALPHA = 0.25
    OUTLIER_SIZE = 2.5
    TEXT_COLOR = "#1a1a1a"  # near-black for all text
    GRID_COLOR = "#cccccc"
    GRID_ALPHA = 0.30

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    # --- Boxplot ---
    bp = ax.boxplot(
        [human_lengths, ai_lengths],
        tick_labels=["人工撰写", "AI生成"],
        patch_artist=True,
        widths=0.38,
        showmeans=True,
        showfliers=True,
        meanprops=dict(
            marker="D",
            markerfacecolor="white",
            markeredgecolor="#1a1a1a",
            markeredgewidth=1.0,
            markersize=8,
            zorder=5,
        ),
        medianprops=dict(color="#8b0000", linewidth=2.2, solid_capstyle="round"),
        flierprops=dict(
            marker="o",
            markersize=OUTLIER_SIZE,
            markerfacecolor=OUTLIER_COLOR,
            markeredgecolor="none",
            alpha=OUTLIER_ALPHA,
            zorder=2,
        ),
        whiskerprops=dict(color="#333333", linewidth=1.1),
        capprops=dict(color="#333333", linewidth=1.1),
        boxprops=dict(linewidth=1.1, edgecolor="#333333"),
    )

    # Fill boxes
    for patch, color in zip(bp["boxes"], BOX_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(BOX_ALPHA)

    # --- Mean annotations (directly above boxes, short arrow) ---
    y_max = max(human_lengths.max(), ai_lengths.max())
    for i, lens in enumerate([human_lengths, ai_lengths]):
        mean_val = lens.mean()
        x_pos = i + 1
        # Position text above top whisker with small offset
        text_y = y_max * 1.02
        ax.annotate(
            f"均值: {mean_val:,.0f}",
            xy=(x_pos, mean_val),
            xytext=(x_pos, text_y),
            fontsize=11,
            fontweight="bold",
            color=TEXT_COLOR,
            ha="center",
            va="bottom",
            arrowprops=dict(
                arrowstyle="->",
                color="#444444",
                lw=0.7,
                connectionstyle="arc3,rad=0",
            ),
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.9,
            ),
        )

    # --- Sample count below boxes (dark grey) ---
    y_min_offset = min(human_lengths.min(), ai_lengths.min()) * 0.45
    for i, lens in enumerate([human_lengths, ai_lengths]):
        ax.text(
            i + 1,
            y_min_offset,
            f"n={len(lens):,}",
            ha="center",
            va="top",
            fontsize=10,
            color="#333333",
        )

    # --- Axis labels & title — all black ---
    ax.set_title(
        "不同类别文本长度分布对比",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=14,
    )
    ax.set_xlabel("类别", fontsize=13, color=TEXT_COLOR, labelpad=6)
    ax.set_ylabel("文本长度（字符数）", fontsize=13, color=TEXT_COLOR, labelpad=6)

    # Tick labels — black
    ax.tick_params(
        axis="both",
        which="both",
        length=0,
        labelcolor=TEXT_COLOR,
        labelsize=12,
    )

    # --- Grid: light grey, y-axis only ---
    ax.grid(axis="y", alpha=GRID_ALPHA, linewidth=0.6, linestyle="--", color=GRID_COLOR)
    ax.grid(axis="x", visible=False)

    # --- Despine ---
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- Save ---
    out_path = OUTPUT_DIR / "text_length_by_label_boxplot_final.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
