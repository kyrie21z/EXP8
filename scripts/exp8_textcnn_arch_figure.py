#!/usr/bin/env python3
"""
Generate TextCNN architecture diagram as PNG using matplotlib.
Mimics academic TikZ style with rounded rectangles, orthogonal arrows, and Chinese text.

Usage:
    conda run -n datasci python scripts/exp8_textcnn_arch_figure.py
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Chinese font setup ──
import matplotlib.font_manager as fm

font_candidates = [
    "Microsoft YaHei", "Noto Sans CJK SC",
    "WenQuanYi Micro Hei", "SimHei", "AR PL UMing CN",
]
chinese_font = None
for fname in font_candidates:
    matches = [f for f in fm.fontManager.ttflist if f.name == fname]
    if matches:
        chinese_font = matches[0]
        break
if chinese_font is None:
    chinese_font = fm.FontProperties()
FONT_FAMILY = chinese_font.name if chinese_font.name else "sans-serif"
print(f"Using font: {FONT_FAMILY}")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, "DejaVu Sans", "Arial"],
    "font.size": 11,
    "axes.unicode_minus": False,
    "text.usetex": False,
})

# ── Color scheme: Blue-Gray (Academic) ──
C = {
    "bgPrimary":     "#DAE8FC",
    "bgSecondary":   "#E8EEF7",
    "bgInput":       "#F0F4F8",
    "bgConv":        "#D5E8D4",
    "bgPool":        "#E1D5E7",
    "bgMerge":       "#FFF2CC",
    "borderPrimary": "#6C8EBF",
    "borderAccent":  "#3A6EA5",
    "borderConv":    "#82B366",
    "borderPool":    "#9673A6",
    "borderMerge":   "#D6B656",
    "arrowColor":    "#4A6A8A",
    "textMain":      "#2C3E50",
    "textLight":     "#7F8C8D",
}


def draw_rounded_box(ax, x, y, w, h, fc, ec, lw=0.7, cr=0.08, zorder=2):
    """Draw a centered rounded-rectangle box."""
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0,rounding_size={cr}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)


def draw_straight_arrow(ax, x1, y1, x2, y2, lw=0.7, zorder=1):
    """Draw a straight arrow using FancyArrowPatch (robust)."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=12,
        color=C["arrowColor"], linewidth=lw,
        connectionstyle="arc3,rad=0",
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_ortho_arrow(ax, x1, y1, x2, y2, lw=0.7, zorder=1):
    """
    Draw an orthogonal elbow arrow: horizontal out from (x1,y1),
    then horizontal into (x2,y2) with a vertical turn in between.
    Uses manual polyline + arrowhead for reliability.
    """
    # Horizontal stub length before turning
    stub = 0.55
    mid_x = x1 + (x2 - x1) * 0.6

    # Path: (x1,y1) → (mid_x, y1) → (mid_x, y2) → (x2, y2)
    xs = [x1, mid_x, mid_x, x2]
    ys = [y1, y1, y2, y2]

    # Draw the polyline (without arrowhead on the line itself)
    ax.plot(xs, ys, color=C["arrowColor"], linewidth=lw,
            solid_capstyle="round", solid_joinstyle="round", zorder=zorder)

    # Draw arrowhead triangle at (x2, y2), pointing right (last segment is horizontal →)
    head_w = 0.15  # half-width of arrowhead base
    head_l = 0.25  # length of arrowhead

    # The last segment goes from (mid_x, y2) to (x2, y2), which is horizontal rightward.
    # Arrowhead points right: tip at (x2, y2), base at (x2-head_l, y2±head_w)
    arrowhead = Polygon([
        (x2, y2),                          # tip
        (x2 - head_l, y2 + head_w),        # top of base
        (x2 - head_l, y2 - head_w),        # bottom of base
    ], closed=True, facecolor=C["arrowColor"], edgecolor='none', zorder=zorder + 1)
    ax.add_patch(arrowhead)


def add_text(ax, x, y, text, size=10, color=C["textMain"], bold=False,
             ha="center", va="center", zorder=3):
    weight = "bold" if bold else "normal"
    ax.text(x, y, text, fontsize=size, color=color, weight=weight,
            ha=ha, va=va, zorder=zorder)


def main():
    fig_w, fig_h = 16, 9.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(-1.0, 15.0)
    ax.set_ylim(-3.5, 8.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # ═══════════════════════════════════════════════════
    # TITLE
    # ═══════════════════════════════════════════════════
    add_text(ax, 7.0, 7.2, "TextCNN 模型结构示意图",
             size=18, color=C["textMain"], bold=True)

    # ═══════════════════════════════════════════════════
    # MODULE GEOMETRY: (cx, cy, w, h)
    # ═══════════════════════════════════════════════════

    # -- LEFT: Input preprocessing (vertical chain, centered at x=1.0) --
    input_b  = (1.0, 5.5,  2.0, 0.85)
    token_b  = (1.0, 4.05, 2.4, 0.85)
    embed_b  = (1.0, 2.4,  2.7, 1.25)

    # -- CENTER: Three parallel Conv1D branches --
    conv4_b  = (5.0,  2.4,  2.4, 1.05)   # middle (aligned with embed)
    conv3_b  = (5.0,  4.05, 2.4, 1.05)   # top
    conv5_b  = (5.0,  0.75, 2.4, 1.05)   # bottom

    # -- CENTER-RIGHT: Max Pooling (one per branch) --
    pool4_b  = (7.9,  2.4,  2.1, 1.05)   # middle
    pool3_b  = (7.9,  4.05, 2.1, 1.05)   # top
    pool5_b  = (7.9,  0.75, 2.1, 1.05)   # bottom

    # -- RIGHT: Merge + Classification --
    concat_b = (11.2, 2.4,   2.8, 1.3)
    dropout_b= (11.2, 0.35,  2.2, 0.9)
    fc_b     = (11.2, -1.05, 2.7, 1.15)
    output_b = (11.2, -2.4,  2.0, 0.85)

    # ═══════════════════════════════════════════════════
    # GROUP BOX around parallel branches
    # ═══════════════════════════════════════════════════
    margin = 0.55
    branch_boxes = [conv3_b, conv4_b, conv5_b, pool3_b, pool4_b, pool5_b]
    gx1 = min(b[0]-b[2]/2 for b in branch_boxes) - margin
    gx2 = max(b[0]+b[2]/2 for b in branch_boxes) + margin
    gy1 = min(b[1]-b[3]/2 for b in branch_boxes) - margin
    gy2 = max(b[1]+b[3]/2 for b in branch_boxes) + margin

    group_rect = FancyBboxPatch(
        (gx1, gy1), gx2 - gx1, gy2 - gy1,
        boxstyle="round,pad=0,rounding_size=0.25",
        facecolor=C["bgSecondary"], edgecolor=C["borderPrimary"],
        linewidth=0.6, linestyle="--", alpha=0.35, zorder=0,
    )
    ax.add_patch(group_rect)
    add_text(ax, (gx1+gx2)/2, gy2 + 0.28, "多尺度并行卷积特征提取",
             size=9, color=C["borderAccent"], bold=True, zorder=1)

    # ═══════════════════════════════════════════════════
    # DRAW ALL BOXES + TEXT
    # ═══════════════════════════════════════════════════

    # Input
    draw_rounded_box(ax, *input_b, C["bgInput"], C["borderPrimary"], 0.6, 0.06)
    add_text(ax, input_b[0], input_b[1], "输入文本", size=11)

    # Tokenization
    draw_rounded_box(ax, *token_b, C["bgPrimary"], C["borderPrimary"], 0.7, 0.08)
    add_text(ax, token_b[0], token_b[1], "分词与词索引", size=11)

    # Embedding
    draw_rounded_box(ax, *embed_b, C["bgPrimary"], C["borderPrimary"], 0.7, 0.08)
    add_text(ax, embed_b[0], embed_b[1]+0.20, "Embedding", size=11, bold=True)
    add_text(ax, embed_b[0], embed_b[1]-0.24, "128d", size=8.5, color=C["textLight"])

    # Conv1D branches
    for b, k in [(conv3_b, 3), (conv4_b, 4), (conv5_b, 5)]:
        draw_rounded_box(ax, *b, C["bgConv"], C["borderConv"], 0.7, 0.08)
        add_text(ax, b[0], b[1]+0.17, "Conv1D", size=11, bold=True)
        add_text(ax, b[0], b[1]-0.20, f"kernel = {k}", size=8.5, color=C["textLight"])

    # Max Pooling
    for b in [pool3_b, pool4_b, pool5_b]:
        draw_rounded_box(ax, *b, C["bgPool"], C["borderPool"], 0.7, 0.08)
        add_text(ax, b[0], b[1], "Max Pooling", size=10.5, bold=True)

    # Concatenate
    draw_rounded_box(ax, *concat_b, C["bgMerge"], C["borderMerge"], 0.9, 0.08)
    add_text(ax, concat_b[0], concat_b[1]+0.17, "特征拼接", size=11, bold=True)
    add_text(ax, concat_b[0], concat_b[1]-0.20, "Concatenate", size=8.5, color=C["textLight"])

    # Dropout
    draw_rounded_box(ax, *dropout_b, C["bgPrimary"], C["borderPrimary"], 0.7, 0.08)
    add_text(ax, dropout_b[0], dropout_b[1], "Dropout", size=11, bold=True)

    # Fully Connected
    draw_rounded_box(ax, *fc_b, C["bgPrimary"], C["borderPrimary"], 0.7, 0.08)
    add_text(ax, fc_b[0], fc_b[1]+0.17, "全连接分类", size=11, bold=True)
    add_text(ax, fc_b[0], fc_b[1]-0.20, "Fully Connected", size=8.5, color=C["textLight"])

    # Output
    draw_rounded_box(ax, *output_b, C["bgInput"], C["borderPrimary"], 0.6, 0.06)
    add_text(ax, output_b[0], output_b[1], "输出 0 / 1", size=11, bold=True)

    # ═══════════════════════════════════════════════════
    # DRAW ARROWS
    # ═══════════════════════════════════════════════════
    def R(box): return box[0] + box[2]/2   # right edge x
    def L(box): return box[0] - box[2]/2   # left edge x
    def T(box): return box[1] + box[3]/2   # top edge y
    def B(box): return box[1] - box[3]/2   # bottom edge y
    def CX(box): return box[0]             # center x
    def CY(box): return box[1]             # center y

    # -- Input → Token → Embed (vertical chain) --
    draw_straight_arrow(ax, CX(input_b), B(input_b), CX(token_b), T(token_b))
    draw_straight_arrow(ax, CX(token_b), B(token_b), CX(embed_b), T(embed_b))

    # -- FORK: Embedding → three Conv1D --
    # Middle (same y): direct horizontal
    draw_straight_arrow(ax, R(embed_b), CY(embed_b), L(conv4_b), CY(conv4_b))

    # Top: orthogonal (right → up → right)
    draw_ortho_arrow(ax, R(embed_b), CY(embed_b), L(conv3_b), CY(conv3_b))

    # Bottom: orthogonal (right → down → right)
    draw_ortho_arrow(ax, R(embed_b), CY(embed_b), L(conv5_b), CY(conv5_b))

    # -- Conv → Pool (horizontal) --
    for cb, pb in [(conv3_b, pool3_b), (conv4_b, pool4_b), (conv5_b, pool5_b)]:
        draw_straight_arrow(ax, R(cb), CY(cb), L(pb), CY(pb))

    # -- MERGE: three Pool → Concatenate --
    # Middle: direct horizontal
    draw_straight_arrow(ax, R(pool4_b), CY(pool4_b), L(concat_b), CY(concat_b))

    # Top: orthogonal (right → down → right), enter concat upper-left
    concat_entry_y_top = CY(concat_b) + 0.32
    draw_ortho_arrow(ax, R(pool3_b), CY(pool3_b), L(concat_b), concat_entry_y_top)

    # Bottom: orthogonal (right → up → right), enter concat lower-left
    concat_entry_y_bot = CY(concat_b) - 0.32
    draw_ortho_arrow(ax, R(pool5_b), CY(pool5_b), L(concat_b), concat_entry_y_bot)

    # -- Classification chain (vertical) --
    draw_straight_arrow(ax, CX(concat_b), B(concat_b), CX(dropout_b), T(dropout_b))
    draw_straight_arrow(ax, CX(dropout_b), B(dropout_b), CX(fc_b), T(fc_b))
    draw_straight_arrow(ax, CX(fc_b), B(fc_b), CX(output_b), T(output_b))

    # ═══════════════════════════════════════════════════
    # SAVE
    # ═══════════════════════════════════════════════════
    plt.tight_layout(pad=0.3)

    png_path = OUTPUT_DIR / "figure_3_13_textcnn_architecture.png"
    fig.savefig(str(png_path), dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"PNG saved to: {png_path}")


if __name__ == "__main__":
    main()
