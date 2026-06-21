"""
Generate the experiment pipeline flowchart (Figure 3-5) for Chapter 3 report.
Four phases, vertical layout, rounded rectangles, arrows, Chinese labels.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_section32"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Font: Microsoft YaHei ---
font_path = Path.home() / ".fonts" / "msyh.ttc"
if font_path.exists():
    fm.fontManager.addfont(str(font_path))
    fp = fm.FontProperties(fname=str(font_path))
    plt.rcParams["font.family"] = fp.get_name()
else:
    for name in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]:
        if name in {f.name for f in fm.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            break
plt.rcParams["axes.unicode_minus"] = False


def rounded_box(ax, x, y, w, h, facecolor, edgecolor="#888888", linewidth=1.0, corner_radius=0.12):
    """Draw a rounded rectangle and return it."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={corner_radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(box)
    return box


def node_text(ax, x, y, w, h, text, fontsize=10, color="#1a1a1a", weight="normal"):
    """Center text inside a node box."""
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=color, fontweight=weight, zorder=3,
    )


def arrow_down(ax, x_from, y_from, x_to, y_to, color="#666666", lw=1.2):
    """Draw a downward arrow."""
    ax.annotate(
        "", xy=(x_to, y_to), xytext=(x_from, y_from),
        arrowprops=dict(
            arrowstyle="->", color=color, lw=lw,
            connectionstyle="arc3,rad=0",
        ),
        zorder=1,
    )


def arrow_right(ax, x_from, y_from, x_to, y_to, color="#666666", lw=1.2):
    """Draw a rightward arrow."""
    ax.annotate(
        "", xy=(x_to, y_to), xytext=(x_from, y_from),
        arrowprops=dict(
            arrowstyle="->", color=color, lw=lw,
            connectionstyle="arc3,rad=0",
        ),
        zorder=1,
    )


def phase_label(ax, x, y, text, color="#1a1a1a"):
    """Draw a phase label on the left side."""
    ax.text(x, y, text, fontsize=13, fontweight="bold", color=color,
            ha="left", va="center", zorder=4)


def main():
    DPI = 300
    # Canvas: wide enough for Word, tall for vertical flow
    fig, ax = plt.subplots(figsize=(11, 12.5), dpi=DPI, facecolor="white")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 25)
    ax.set_aspect("equal")
    ax.axis("off")

    # Color palette — subdued, consistent with report
    PHASE_COLORS = [
        "#E8F0FE",  # Phase 1: light blue
        "#E6F3E6",  # Phase 2: light green
        "#FEF3E2",  # Phase 3: light orange
        "#F3E8F9",  # Phase 4: light purple
    ]
    PHASE_BORDER = ["#A0B4D0", "#A0C4A0", "#D0B890", "#C0A8D0"]
    NODE_COLORS = [
        "#FFFFFF",  # nodes: white
    ]
    NODE_EDGE = "#777777"

    NW, NH = 2.3, 0.52   # node width, height
    NODE_GAP_X = 0.25    # horizontal gap between nodes
    NODE_GAP_Y = 0.40    # vertical gap between rows within phase
    MARGIN_LEFT = 0.55   # left margin for phase labels
    MARGIN_PHASE = 0.40  # internal phase padding

    title_color = "#1a1a1a"

    # === Title ===
    ax.text(5.5, 24.0, "文本AI检测实验整体流程",
            ha="center", va="center", fontsize=18, fontweight="bold", color=title_color)

    # ================================================================
    # Phase 1: Data Preparation  (y: 19.5 ~ 22.2)
    # ================================================================
    py1 = 19.2
    ph1 = 2.8
    pw = 9.9  # phase width
    px = 0.55  # phase x

    # Phase background
    phase_bg1 = rounded_box(ax, px, py1, pw, ph1, PHASE_COLORS[0], PHASE_BORDER[0], linewidth=1.2, corner_radius=0.04)
    phase_label(ax, px + 0.15, py1 + ph1 - 0.3, "阶段一：数据准备", title_color)

    # Nodes in phase 1 — 3 nodes in a row
    n1_labels = ["原始数据", "数据检查", "文本预处理"]
    n1_centers = [2.4, 5.5, 8.6]
    n1_row_y = py1 + 0.85

    for i, (label, cx) in enumerate(zip(n1_labels, n1_centers)):
        nx = cx - NW / 2
        rounded_box(ax, nx, n1_row_y, NW, NH, NODE_COLORS[0], NODE_EDGE, linewidth=1.0)
        node_text(ax, nx, n1_row_y, NW, NH, label, fontsize=11, weight="normal")

    # Arrows between phase 1 nodes
    for i in range(len(n1_centers) - 1):
        x_from = n1_centers[i] + NW / 2 + 0.05
        x_to = n1_centers[i + 1] - NW / 2 - 0.05
        arrow_y = n1_row_y + NH / 2
        arrow_right(ax, x_from, arrow_y, x_to, arrow_y)

    # ================================================================
    # Phase 2: Traditional ML  (y: 14.0 ~ 18.8)
    # ================================================================
    py2 = 13.5
    ph2 = 5.3

    rounded_box(ax, px, py2, pw, ph2, PHASE_COLORS[1], PHASE_BORDER[1], linewidth=1.2, corner_radius=0.04)
    phase_label(ax, px + 0.15, py2 + ph2 - 0.3, "阶段二：传统机器学习", title_color)

    # Row 1: 2 nodes
    r2_row1_y = py2 + ph2 - 1.6
    n2_r1 = ["TF-IDF特征表示", "sklearn模型baseline"]
    for i, label in enumerate(n2_r1):
        nx = 1.9 + i * 4.0 - NW / 2
        rounded_box(ax, nx, r2_row1_y, NW, NH, NODE_COLORS[0], NODE_EDGE)
        node_text(ax, nx, r2_row1_y, NW, NH, label, fontsize=11)

    # Arrow between row 1 nodes
    arrow_right(ax, 1.9 + NW / 2 + 0.05, r2_row1_y + NH / 2,
                5.9 - NW / 2 - 0.05, r2_row1_y + NH / 2)

    # Row 2: 2 nodes
    r2_row2_y = py2 + 0.75
    n2_r2 = ["LinearSVC参数调优", "5折交叉验证"]
    for i, label in enumerate(n2_r2):
        nx = 1.9 + i * 4.0 - NW / 2
        rounded_box(ax, nx, r2_row2_y, NW, NH, NODE_COLORS[0], NODE_EDGE)
        node_text(ax, nx, r2_row2_y, NW, NH, label, fontsize=11)

    # Arrow between row 2 nodes
    arrow_right(ax, 1.9 + NW / 2 + 0.05, r2_row2_y + NH / 2,
                5.9 - NW / 2 - 0.05, r2_row2_y + NH / 2)

    # Vertical arrows: row1 → row2
    for cx in [1.9, 5.9]:
        arrow_down(ax, cx, r2_row1_y - 0.05, cx, r2_row2_y + NH + 0.05)

    # ================================================================
    # Phase 3: Deep Learning & Open-Source Detector  (y: 8.0 ~ 13.1)
    # ================================================================
    py3 = 7.5
    ph3 = 5.6

    rounded_box(ax, px, py3, pw, ph3, PHASE_COLORS[2], PHASE_BORDER[2], linewidth=1.2, corner_radius=0.04)
    phase_label(ax, px + 0.15, py3 + ph3 - 0.3, "阶段三：深度学习与开源检测模型", title_color)

    # Row 1: TextCNN (centered)
    r3_row1_y = py3 + ph3 - 2.6
    n3_labels = ["TextCNN对照实验", "Desklib直接迁移", "Desklib监督微调"]
    n3_centers = [2.0, 5.5, 9.0]  # left, center, right

    for i, (label, cx) in enumerate(zip(n3_labels, n3_centers)):
        nx = cx - NW / 2
        rounded_box(ax, nx, r3_row1_y, NW, NH, NODE_COLORS[0], NODE_EDGE)
        node_text(ax, nx, r3_row1_y, NW, NH, label, fontsize=11)

    # Arrows between nodes
    for i in range(len(n3_centers) - 1):
        x_from = n3_centers[i] + NW / 2 + 0.05
        x_to = n3_centers[i + 1] - NW / 2 - 0.05
        arrow_right(ax, x_from, r3_row1_y + NH / 2, x_to, r3_row1_y + NH / 2)

    # Phase-2 to Phase-3 arrow: from "5折交叉验证" down to middle of phase 3
    arrow_down(ax, 5.9, py2 + 0.75 - 0.05, 5.5, py3 + ph3 + 0.1, color="#888888", lw=1.4)

    # ================================================================
    # Phase 4: Validation & Submission  (y: 2.5 ~ 7.1)
    # ================================================================
    py4 = 1.8
    ph4 = 5.3

    rounded_box(ax, px, py4, pw, ph4, PHASE_COLORS[3], PHASE_BORDER[3], linewidth=1.2, corner_radius=0.04)
    phase_label(ax, px + 0.15, py4 + ph4 - 0.3, "阶段四：模型验证与提交", title_color)

    # Row 1: Desklib CV + 模型对比
    r4_row1_y = py4 + ph4 - 1.9
    n4_r1 = ["Desklib 5折验证", "模型综合对比"]
    for i, label in enumerate(n4_r1):
        nx = 2.8 + i * 3.8 - NW / 2
        rounded_box(ax, nx, r4_row1_y, NW, NH, NODE_COLORS[0], NODE_EDGE)
        node_text(ax, nx, r4_row1_y, NW, NH, label, fontsize=11)

    arrow_right(ax, 2.8 + NW / 2 + 0.05, r4_row1_y + NH / 2,
                6.6 - NW / 2 - 0.05, r4_row1_y + NH / 2)

    # Row 2: final output centered
    r4_row2_y = py4 + 0.65
    r4_nx = 5.5 - NW / 2
    rounded_box(ax, r4_nx, r4_row2_y, NW, NH, "#FFF9E6", "#C0A030", linewidth=1.2)
    node_text(ax, r4_nx, r4_row2_y, NW, NH, "最终预测文件\npred.txt", fontsize=11, weight="bold")

    # Arrow from row1 center to row2
    arrow_down(ax, 5.5, r4_row1_y - 0.05, 5.5, r4_row2_y + NH + 0.05, color="#888888", lw=1.4)

    # Phase-3 to Phase-4 arrow: from "Desklib监督微调" in phase 3 down to phase 4
    arrow_down(ax, 5.5, py3 + 0.5, 5.5, py4 + ph4 + 0.1, color="#888888", lw=1.4)

    # ================================================================
    # Big vertical arrows between phases (already drawn above)

    # Phase 1→2 arrow
    arrow_down(ax, 5.5, py1 + 0.2, 5.5, py2 + ph2 + 0.1, color="#888888", lw=1.8)
    # Phase 2→3 arrow (already drawn above)
    # Phase 3→4 arrow (already drawn above)

    # --- Save ---
    out_path = OUTPUT_DIR / "figure_3_5_experiment_pipeline.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
