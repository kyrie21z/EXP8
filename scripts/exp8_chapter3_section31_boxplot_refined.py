"""Refine boxplot: text length by label — reduced outlier opacity, smaller points, Chinese labels, 300 DPI."""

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

# --- Font setup ---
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

    n_human = len(human_lengths)
    n_ai = len(ai_lengths)

    # --- Style ---
    DPI = 300
    BOX_COLORS = ["#4472C4", "#C0504D"]  # blue for human, red for AI
    OUTLIER_ALPHA = 0.15
    OUTLIER_SIZE = 8
    MEAN_MARKER_SIZE = 9

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=DPI)

    bp = ax.boxplot(
        [human_lengths, ai_lengths],
        tick_labels=["人工撰写", "AI生成"],
        patch_artist=True,
        widths=0.35,
        showmeans=True,
        showfliers=True,
        meanprops=dict(
            marker="D",
            markerfacecolor="white",
            markeredgecolor="dimgrey",
            markeredgewidth=1.2,
            markersize=MEAN_MARKER_SIZE,
            zorder=5,
        ),
        medianprops=dict(color="dimgrey", linewidth=2, solid_capstyle="round"),
        flierprops=dict(
            marker="o",
            markersize=OUTLIER_SIZE,
            markerfacecolor="dimgrey",
            markeredgecolor="none",
            alpha=OUTLIER_ALPHA,
            zorder=2,
        ),
        whiskerprops=dict(color="dimgrey", linewidth=1.0),
        capprops=dict(color="dimgrey", linewidth=1.0),
        boxprops=dict(linewidth=1.0, edgecolor="dimgrey"),
    )

    # Fill boxes with category colors
    for patch, color in zip(bp["boxes"], BOX_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)

    # --- Mean annotations ---
    for i, (lens, label) in enumerate(
        [(human_lengths, "人工撰写"), (ai_lengths, "AI生成")]
    ):
        mean_val = lens.mean()
        med_val = np.median(lens)
        y_top = ax.get_ylim()[1]
        # Mean label above the box
        ax.annotate(
            f"均值: {mean_val:,.0f}",
            xy=(i + 1, mean_val),
            xytext=(i + 1, y_top * 0.96),
            fontsize=11,
            fontweight="bold",
            color="dimgrey",
            ha="center",
            va="top",
            arrowprops=dict(
                arrowstyle="->",
                color="dimgrey",
                lw=0.8,
                connectionstyle="arc3,rad=0.15",
            ),
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="lightgrey",
                alpha=0.85,
            ),
        )
        # Sample count inside box area
        ax.text(
            i + 1,
            lens.min() * 0.5,
            f"n={len(lens):,}",
            ha="center",
            va="bottom",
            fontsize=10,
            color="dimgrey",
            alpha=0.8,
        )

    # --- Axis styling ---
    ax.set_title(
        "不同类别文本长度分布对比",
        fontsize=15,
        fontweight="bold",
        color="dimgrey",
        pad=12,
    )
    ax.set_xlabel("类别", fontsize=13, color="dimgrey", labelpad=8)
    ax.set_ylabel("文本长度（字符数）", fontsize=13, color="dimgrey", labelpad=8)
    ax.tick_params(axis="both", which="both", length=0, labelcolor="dimgrey", labelsize=12)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6, linestyle="--")
    ax.grid(axis="x", visible=False)

    # Despine
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    # Panel frame for floating boxplot
    ax.patch.set_edgecolor("lightgrey")
    ax.patch.set_linewidth(0.8)

    # --- Save ---
    out_path = OUTPUT_DIR / "text_length_by_label_boxplot_refined.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
