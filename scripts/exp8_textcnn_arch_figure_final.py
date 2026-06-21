#!/usr/bin/env python3
"""
Optimized TextCNN architecture diagram — final version for course report Figure 3-13.
Academic TikZ-like style with rounded rectangles, orthogonal arrows, and Chinese labels.

Output: PNG (300dpi) + matching .tex source
Usage: conda run -n datasci python scripts/exp8_textcnn_arch_figure_final.py
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_figures" / "batch2a_textcnn"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Chinese font ──
import matplotlib.font_manager as fm
font_candidates = [
    "Microsoft YaHei", "Noto Sans CJK SC",
    "WenQuanYi Micro Hei", "SimHei", "AR PL UMing CN",
]
chinese_font = None
for fname in font_candidates:
    matches = [f for f in fm.fontManager.ttflist if f.name == fname]
    if matches:
        chinese_font = matches[0]; break
if chinese_font is None:
    chinese_font = fm.FontProperties()
FONT_FAMILY = chinese_font.name if chinese_font.name else "sans-serif"
print(f"Using font: {FONT_FAMILY}")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, "DejaVu Sans", "Arial"],
    "font.size": 10.5,
    "axes.unicode_minus": False,
    "text.usetex": False,
})

# ── Academic Color Scheme: Blue-Gray ──
C = {
    "bgPrimary":     "#DAE8FC",
    "bgSecondary":   "#E8EEF7",
    "bgInput":       "#F0F4F8",
    "bgConv":        "#D5E8D4",
    "bgPool":        "#E1D5E7",
    "bgMerge":       "#FFF2CC",
    "borderPrimary": "#6C8EBF",
    "borderConv":    "#82B366",
    "borderPool":    "#9673A6",
    "borderMerge":   "#C4A43A",
    "arrowColor":    "#3D5A73",
    "textMain":      "#2C3E50",
    "textLight":     "#6B7B8D",
    "groupBorder":   "#7A9CC6",
    "groupFill":     "#E4ECF5",
}


# ── Drawing helpers ──

def draw_rounded_box(ax, x, y, w, h, fc, ec, lw=0.7, cr=0.08, zorder=2):
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0,rounding_size={cr}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)


def draw_straight_arrow(ax, x1, y1, x2, y2, lw=0.6, zorder=1):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=11,
        color=C["arrowColor"], linewidth=lw,
        connectionstyle="arc3,rad=0",
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_ortho_arrow(ax, x1, y1, x2, y2, lw=0.6, zorder=1):
    """Orthogonal elbow arrow: horizontal out, vertical turn, horizontal in."""
    mid_x = x1 + (x2 - x1) * 0.6
    xs = [x1, mid_x, mid_x, x2]
    ys = [y1, y1, y2, y2]

    ax.plot(xs, ys, color=C["arrowColor"], linewidth=lw,
            solid_capstyle="round", solid_joinstyle="round", zorder=zorder)

    # Arrowhead (right-pointing triangle)
    hw, hl = 0.14, 0.22
    arrowhead = Polygon([
        (x2, y2), (x2 - hl, y2 + hw), (x2 - hl, y2 - hw),
    ], closed=True, facecolor=C["arrowColor"], edgecolor='none', zorder=zorder + 1)
    ax.add_patch(arrowhead)


def add_text(ax, x, y, text, size=10.5, color=None, bold=False,
             ha="center", va="center", zorder=3):
    if color is None:
        color = C["textMain"]
    weight = "bold" if bold else "normal"
    ax.text(x, y, text, fontsize=size, color=color, weight=weight,
            ha=ha, va=va, zorder=zorder)


def main():
    # ── Figure canvas: 4:3 aspect, compact margins ──
    fig, ax = plt.subplots(figsize=(12.5, 9.0))
    ax.set_xlim(-1.2, 14.2)
    ax.set_ylim(-3.2, 7.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # ═══════════════════════════════════════════════════════
    # TITLE — strictly centered, close to body
    # ═══════════════════════════════════════════════════════
    title_x = (-1.2 + 14.2) / 2  # = 6.5 — dead center of canvas
    add_text(ax, title_x, 6.45, "TextCNN 模型结构示意图",
             size=16.5, color=C["textMain"], bold=True)

    # ═══════════════════════════════════════════════════════
    # MODULE GEOMETRY: (cx, cy, w, h)
    # ═══════════════════════════════════════════════════════

    # -- LEFT column: preprocessing (x ≈ 1.3) --
    input_b   = (1.3, 5.15,  2.0, 0.85)
    token_b   = (1.3, 3.75,  2.4, 0.85)
    embed_b   = (1.3, 2.25,  2.7, 1.2)

    # -- CENTER column: three parallel Conv1D (x ≈ 5.3) --
    conv3_b   = (5.3, 3.75,  2.4, 1.0)
    conv4_b   = (5.3, 2.25,  2.4, 1.0)
    conv5_b   = (5.3, 0.75,  2.4, 1.0)

    # -- CENTER-RIGHT: Max Pooling (x ≈ 8.3) --
    pool3_b   = (8.3, 3.75,  2.1, 1.0)
    pool4_b   = (8.3, 2.25,  2.1, 1.0)
    pool5_b   = (8.3, 0.75,  2.1, 1.0)

    # -- RIGHT column: classification chain (x ≈ 11.6) --
    concat_b  = (11.6, 2.25,  2.8, 1.25)
    dropout_b = (11.6, 0.55,  2.2, 0.88)
    fc_b      = (11.6, -0.65, 2.7, 1.1)
    output_b  = (11.6, -1.9,  2.0, 0.85)

    # ═══════════════════════════════════════════════════════
    # GROUP BOX — tight fit around parallel branches
    # ═══════════════════════════════════════════════════════
    margin = 0.42
    branch_boxes = [conv3_b, conv4_b, conv5_b, pool3_b, pool4_b, pool5_b]
    gx1 = min(b[0] - b[2]/2 for b in branch_boxes) - margin
    gx2 = max(b[0] + b[2]/2 for b in branch_boxes) + margin
    gy1 = min(b[1] - b[3]/2 for b in branch_boxes) - margin
    gy2 = max(b[1] + b[3]/2 for b in branch_boxes) + margin

    group_rect = FancyBboxPatch(
        (gx1, gy1), gx2 - gx1, gy2 - gy1,
        boxstyle="round,pad=0,rounding_size=0.20",
        facecolor=C["groupFill"], edgecolor=C["groupBorder"],
        linewidth=0.55, linestyle=(0, (4, 3)), alpha=0.30, zorder=0,
    )
    ax.add_patch(group_rect)
    add_text(ax, (gx1 + gx2) / 2, gy2 + 0.22,
             "多尺度并行卷积特征提取",
             size=9, color="#4A6E9B", bold=True, zorder=1)

    # ═══════════════════════════════════════════════════════
    # BOXES + TEXT
    # ═══════════════════════════════════════════════════════

    # -- Input --
    draw_rounded_box(ax, *input_b, C["bgInput"], C["borderPrimary"], 0.55, 0.06)
    add_text(ax, input_b[0], input_b[1], "输入文本", size=11)

    # -- Tokenization --
    draw_rounded_box(ax, *token_b, C["bgPrimary"], C["borderPrimary"], 0.65, 0.08)
    add_text(ax, token_b[0], token_b[1], "分词与词索引", size=11)

    # -- Embedding --
    draw_rounded_box(ax, *embed_b, C["bgPrimary"], C["borderPrimary"], 0.65, 0.08)
    add_text(ax, embed_b[0], embed_b[1] + 0.18, "Embedding", size=11, bold=True)
    add_text(ax, embed_b[0], embed_b[1] - 0.22, "128d", size=9, color=C["textLight"])

    # -- Conv1D branches --
    for b, k in [(conv3_b, 3), (conv4_b, 4), (conv5_b, 5)]:
        draw_rounded_box(ax, *b, C["bgConv"], C["borderConv"], 0.65, 0.08)
        add_text(ax, b[0], b[1] + 0.17, "Conv1D", size=11, bold=True)
        add_text(ax, b[0], b[1] - 0.18, f"kernel = {k}", size=9, color=C["textLight"])

    # -- Max Pooling --
    for b in [pool3_b, pool4_b, pool5_b]:
        draw_rounded_box(ax, *b, C["bgPool"], C["borderPool"], 0.65, 0.08)
        add_text(ax, b[0], b[1], "Max Pooling", size=10.5, bold=True)

    # -- Concatenate (warm highlight) --
    draw_rounded_box(ax, *concat_b, C["bgMerge"], C["borderMerge"], 0.85, 0.08)
    add_text(ax, concat_b[0], concat_b[1] + 0.18, "特征拼接", size=11, bold=True)
    add_text(ax, concat_b[0], concat_b[1] - 0.20, "Concatenate", size=9, color=C["textLight"])

    # -- Dropout --
    draw_rounded_box(ax, *dropout_b, C["bgPrimary"], C["borderPrimary"], 0.65, 0.08)
    add_text(ax, dropout_b[0], dropout_b[1], "Dropout", size=11, bold=True)

    # -- Fully Connected --
    draw_rounded_box(ax, *fc_b, C["bgPrimary"], C["borderPrimary"], 0.65, 0.08)
    add_text(ax, fc_b[0], fc_b[1] + 0.17, "全连接分类", size=11, bold=True)
    add_text(ax, fc_b[0], fc_b[1] - 0.20, "Fully Connected", size=9, color=C["textLight"])

    # -- Output --
    draw_rounded_box(ax, *output_b, C["bgInput"], C["borderPrimary"], 0.55, 0.06)
    add_text(ax, output_b[0], output_b[1], "输出 0 / 1", size=11, bold=True)

    # ═══════════════════════════════════════════════════════
    # ARROWS
    # ═══════════════════════════════════════════════════════
    def R(b):  return b[0] + b[2]/2
    def L(b):  return b[0] - b[2]/2
    def T(b):  return b[1] + b[3]/2
    def B(b):  return b[1] - b[3]/2
    def CX(b): return b[0]
    def CY(b): return b[1]

    ALW = 0.6  # arrow line width

    # -- Input → Token → Embed --
    draw_straight_arrow(ax, CX(input_b), B(input_b), CX(token_b), T(token_b), lw=ALW)
    draw_straight_arrow(ax, CX(token_b), B(token_b), CX(embed_b), T(embed_b), lw=ALW)

    # -- FORK: Embedding → three Conv1D --
    # Middle: direct horizontal (same y)
    draw_straight_arrow(ax, R(embed_b), CY(embed_b), L(conv4_b), CY(conv4_b), lw=ALW)
    # Top: orthogonal (right → up → right)
    draw_ortho_arrow(ax, R(embed_b), CY(embed_b), L(conv3_b), CY(conv3_b), lw=ALW)
    # Bottom: orthogonal (right → down → right)
    draw_ortho_arrow(ax, R(embed_b), CY(embed_b), L(conv5_b), CY(conv5_b), lw=ALW)

    # -- Conv → Pool (horizontal) --
    for cb, pb in [(conv3_b, pool3_b), (conv4_b, pool4_b), (conv5_b, pool5_b)]:
        draw_straight_arrow(ax, R(cb), CY(cb), L(pb), CY(pb), lw=ALW)

    # -- MERGE: three Pool → Concatenate --
    # Middle: direct horizontal
    draw_straight_arrow(ax, R(pool4_b), CY(pool4_b), L(concat_b), CY(concat_b), lw=ALW)
    # Top: orthogonal (right → down → right), enter concat upper-left
    draw_ortho_arrow(ax, R(pool3_b), CY(pool3_b), L(concat_b), CY(concat_b) + 0.30, lw=ALW)
    # Bottom: orthogonal (right → up → right), enter concat lower-left
    draw_ortho_arrow(ax, R(pool5_b), CY(pool5_b), L(concat_b), CY(concat_b) - 0.30, lw=ALW)

    # -- Classification chain (vertical) --
    draw_straight_arrow(ax, CX(concat_b), B(concat_b), CX(dropout_b), T(dropout_b), lw=ALW)
    draw_straight_arrow(ax, CX(dropout_b), B(dropout_b), CX(fc_b), T(fc_b), lw=ALW)
    draw_straight_arrow(ax, CX(fc_b), B(fc_b), CX(output_b), T(output_b), lw=ALW)

    # ═══════════════════════════════════════════════════════
    # SAVE
    # ═══════════════════════════════════════════════════════
    png_path = OUTPUT_DIR / "figure_3_13_textcnn_architecture_final.png"
    fig.savefig(str(png_path), dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none", pad_inches=0.15)
    plt.close(fig)
    print(f"PNG saved to: {png_path}")
    return png_path


if __name__ == "__main__":
    main()
