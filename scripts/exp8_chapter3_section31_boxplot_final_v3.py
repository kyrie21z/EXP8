"""
Boxplot v3: manual outlier scatter with jitter for clarity.
No default fliers. Outliers computed per-category via 1.5*IQR.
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

# --- Font: Microsoft YaHei ---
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


def compute_outliers(data, multiplier=1.5):
    """Return boolean mask of outliers beyond Q1 - 1.5*IQR / Q3 + 1.5*IQR."""
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (data < lower) | (data > upper)


def main():
    # --- Data ---
    df_train = pd.read_parquet(TRAIN_PATH)
    texts = df_train["text"].to_numpy(dtype=str, na_value="")
    labels = df_train["generated"].to_numpy(dtype=int, na_value=0)
    human_all = np.array([len(t) for t in texts[labels == 0]], dtype=float)
    ai_all = np.array([len(t) for t in texts[labels == 1]], dtype=float)

    # Compute outliers via 1.5*IQR
    human_out_mask = compute_outliers(human_all)
    ai_out_mask = compute_outliers(ai_all)
    human_outliers = human_all[human_out_mask]
    ai_outliers = ai_all[ai_out_mask]

    print(f"Human outliers: {len(human_outliers):,} / {len(human_all):,} "
          f"({len(human_outliers)/len(human_all)*100:.1f}%)")
    print(f"AI outliers:     {len(ai_outliers):,} / {len(ai_all):,} "
          f"({len(ai_outliers)/len(ai_all)*100:.1f}%)")

    # --- Style constants ---
    DPI = 300
    BOX_COLORS = ["#4472C4", "#C0504D"]  # blue, red
    BOX_ALPHA = 0.60
    TEXT_COLOR = "#1a1a1a"
    OUTLIER_COLOR = "#2a2a2a"
    OUTLIER_ALPHA = 0.30
    OUTLIER_SIZE = 3.5
    JITTER_WIDTH = 0.16
    GRID_COLOR = "#cccccc"
    GRID_ALPHA = 0.28

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    # --- Boxplot (NO default fliers) ---
    bp = ax.boxplot(
        [human_all, ai_all],
        tick_labels=["人工撰写", "AI生成"],
        patch_artist=True,
        widths=0.38,
        showmeans=True,
        showfliers=False,  # <-- manual scatter instead
        meanprops=dict(
            marker="D",
            markerfacecolor="white",
            markeredgecolor=TEXT_COLOR,
            markeredgewidth=1.0,
            markersize=8,
            zorder=6,
        ),
        medianprops=dict(color="#8b0000", linewidth=2.2, solid_capstyle="round", zorder=5),
        whiskerprops=dict(color="#333333", linewidth=1.1, zorder=3),
        capprops=dict(color="#333333", linewidth=1.1, zorder=3),
        boxprops=dict(linewidth=1.1, edgecolor="#333333", zorder=3),
    )

    # Fill boxes
    for patch, color in zip(bp["boxes"], BOX_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(BOX_ALPHA)

    # --- Manual outlier scatter with jitter ---
    rng = np.random.default_rng(42)
    for i, outliers in enumerate([human_outliers, ai_outliers]):
        if len(outliers) == 0:
            continue
        x_center = i + 1
        jitter = rng.uniform(-JITTER_WIDTH, JITTER_WIDTH, size=len(outliers))
        ax.scatter(
            x_center + jitter,
            outliers,
            s=OUTLIER_SIZE**2,
            c=OUTLIER_COLOR,
            alpha=OUTLIER_ALPHA,
            edgecolors="none",
            zorder=4,
            rasterized=False,
        )

    # --- Mean annotations ---
    y_max = max(human_all.max(), ai_all.max())
    categories = [human_all, ai_all]
    for i, lens in enumerate(categories):
        mean_val = lens.mean()
        x_pos = i + 1
        text_y = y_max * 1.03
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
                color="#555555",
                lw=0.7,
                connectionstyle="arc3,rad=0",
            ),
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.92,
            ),
            zorder=7,
        )

    # --- Axis labels & title ---
    ax.set_title(
        "不同类别文本长度分布对比",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=14,
    )
    ax.set_xlabel("类别", fontsize=13, color=TEXT_COLOR, labelpad=6)
    ax.set_ylabel("文本长度（字符数）", fontsize=13, color=TEXT_COLOR, labelpad=6)
    ax.tick_params(
        axis="both", which="both", length=0,
        labelcolor=TEXT_COLOR, labelsize=12,
    )

    # --- Grid: y-axis only, light grey ---
    ax.grid(axis="y", alpha=GRID_ALPHA, linewidth=0.6, linestyle="--", color=GRID_COLOR)
    ax.grid(axis="x", visible=False)

    # --- Despine ---
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- Adjust y-limit to show annotations ---
    ax.set_ylim(top=y_max * 1.12)

    # --- Save ---
    out_path = OUTPUT_DIR / "text_length_by_label_boxplot_final_v3.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
