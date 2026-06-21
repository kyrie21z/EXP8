"""
Experiment pipeline flowchart (Figure 3-5) using matplotlib.
Follows research-figure skill design principles:
card-based layout, low-saturation colors, compact alignment.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_section32"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Font setup ---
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


def draw_card(ax, x, y, w, h, text, subtitle=None, facecolor="#ffffff",
              edgecolor="#999999", lw=1.2, text_color="#1a1a1a",
              fontsize=12, highlight=False):
    """Draw a rounded-rectangle card with centered text."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.08",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw if not highlight else 2.0, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w/2, y + h/2 + 6, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=text_color, zorder=4)
        ax.text(x + w/2, y + h/2 - 10, subtitle, ha="center", va="center",
                fontsize=8, color="#888888", zorder=4)
    else:
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=text_color, zorder=4)
    return box


def draw_arrow(ax, x1, y1, x2, y2, color="#666666", lw=1.5):
    """Draw an arrow from (x1,y1) to (x2,y2)."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                connectionstyle="arc3,rad=0"), zorder=2)


def draw_phase_bg(ax, x, y, w, h, colors, label_text):
    """Draw a phase background box with label.
    colors: (facecolor, edgecolor, label_color) tuple.
    """
    facecolor, edgecolor, label_color = colors
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=1.2, zorder=0,
    )
    ax.add_patch(box)
    ax.text(x + 0.25, y + h - 0.25, label_text, fontsize=13, fontweight="bold",
            color=label_color, ha="left", va="top", zorder=1)


def main():
    DPI = 300
    fig, ax = plt.subplots(figsize=(12.5, 10.5), dpi=DPI, facecolor="white")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 10.5)
    ax.set_aspect("auto")
    ax.axis("off")

    # Color palette — low saturation, academic style
    PHASE_COLORS = [
        ("#E8F0FE", "#A0B4D0", "#2a4a7f"),  # Phase 1: blue
        ("#E6F3E6", "#A0C4A0", "#2a5f2a"),  # Phase 2: green
        ("#FEF3E2", "#D0B890", "#7f5a20"),  # Phase 3: orange
        ("#F3E8F9", "#C0A8D0", "#4a2070"),  # Phase 4: purple
    ]
    NODE_W, NODE_H = 2.3, 0.55
    TEXT_COLOR = "#1a1a1a"
    PHASE_X, PHASE_W = 0.4, 11.7
    DETAIL_COLOR = "#666666"

    # === Title ===
    ax.text(6.25, 9.95, "文本AI检测实验整体流程",
            ha="center", va="center", fontsize=20, fontweight="bold", color=TEXT_COLOR)

    # ================================================================
    # Phase 1: Data Preparation (y: 7.8 ~ 9.5)
    # ================================================================
    py1, ph1 = 7.65, 1.85
    draw_phase_bg(ax, PHASE_X, py1, PHASE_W, ph1, PHASE_COLORS[0], "阶段一：数据准备")

    nodes_p1 = [
        ("原始数据", "30,000训练集 + 20,000测试集"),
        ("数据检查", "缺失值·标签分布·文本长度"),
        ("文本预处理", "分词·清洗·标准化"),
    ]
    n1_y = py1 + 0.55
    for i, (title, sub) in enumerate(nodes_p1):
        nx = 0.85 + i * 4.0
        draw_card(ax, nx, n1_y, NODE_W, NODE_H, title, sub)
    # Arrows
    for i in range(2):
        draw_arrow(ax, 0.85 + i*4.0 + NODE_W, n1_y + NODE_H/2,
                   0.85 + (i+1)*4.0, n1_y + NODE_H/2)

    # Phase 1 -> 2 arrow
    draw_arrow(ax, 6.25, py1 - 0.08, 6.25, py1 - 0.45, color="#999999", lw=2.0)

    # ================================================================
    # Phase 2: Traditional ML (y: 5.1 ~ 7.35)
    # ================================================================
    py2, ph2 = 4.95, 2.4
    draw_phase_bg(ax, PHASE_X, py2, PHASE_W, ph2, PHASE_COLORS[1], "阶段二：传统机器学习")

    # Row 1
    r2_y1 = py2 + 1.15
    draw_card(ax, 1.1, r2_y1, 2.5, NODE_H, "TF-IDF特征表示", "词级 + 字符级 N-gram")
    draw_card(ax, 4.4, r2_y1, 2.8, NODE_H, "sklearn模型baseline", "7种模型·最优 LinearSVC (F1=0.9973)")
    draw_arrow(ax, 3.6, r2_y1 + NODE_H/2, 4.4, r2_y1 + NODE_H/2)

    # Row 2
    r2_y2 = py2 + 0.4
    draw_card(ax, 1.1, r2_y2, 2.5, NODE_H, "LinearSVC参数调优", "5折CV·9个配置网格搜索")
    draw_card(ax, 4.4, r2_y2, 2.8, NODE_H, "5折交叉验证", "最佳配置 LSVC-Cfg9·acc=0.998233")
    draw_arrow(ax, 3.6, r2_y2 + NODE_H/2, 4.4, r2_y2 + NODE_H/2)

    # Vertical arrows within phase 2
    draw_arrow(ax, 2.35, r2_y1 - 0.05, 2.35, r2_y2 + NODE_H + 0.05, color="#888888")
    draw_arrow(ax, 5.8, r2_y1 - 0.05, 5.8, r2_y2 + NODE_H + 0.05, color="#888888")

    # Detail annotation
    ax.text(8.2, py2 + 1.7, "基线对比：7种分类器 × 2种特征", fontsize=8.5, color=DETAIL_COLOR)
    ax.text(8.2, py2 + 1.43, "→ 确认传统方法上限", fontsize=8.5, color=DETAIL_COLOR)
    ax.text(8.2, py2 + 0.95, "调优：C·惩罚·损失·正则化", fontsize=8.5, color=DETAIL_COLOR)
    ax.text(8.2, py2 + 0.68, "→ 取得强基线 (acc>0.998)", fontsize=8.5, color=DETAIL_COLOR)

    # Phase 2 -> 3 arrow
    draw_arrow(ax, 6.25, py2 - 0.08, 6.25, py2 - 0.45, color="#999999", lw=2.0)

    # ================================================================
    # Phase 3: Deep Learning (y: 2.5 ~ 4.65)
    # ================================================================
    py3, ph3 = 2.35, 2.3
    draw_phase_bg(ax, PHASE_X, py3, PHASE_W, ph3, PHASE_COLORS[2], "阶段三：深度学习与开源检测模型")

    n3_y = py3 + 0.85
    n3_data = [
        ("TextCNN对照实验", "多尺度卷积·全局池化", "#ffffff", "#999999",
         ax.text(1.9, py3 + 0.6, "acc=0.994667", ha="center", fontsize=7.5, color="#999999")),
        ("Desklib直接迁移", "DeBERTa-v3·权重映射", "#ffffff", "#999999",
         ax.text(5.05, py3 + 0.6, "acc=0.996200", ha="center", fontsize=7.5, color="#999999")),
        ("Desklib监督微调", "head-tail-512·AdamW·BF16", "#FFFDE7", "#B08830",
         ax.text(8.2, py3 + 0.6, "★ 最优 acc=0.999800", ha="center", fontsize=7.5, color="#b08020")),
    ]
    for i, (title, sub, fc, ec, _) in enumerate(n3_data):
        nx = 0.7 + i * 4.15
        w = 3.6 if i == 0 else (3.6 if i == 1 else 3.6)
        draw_card(ax, nx, n3_y, w, NODE_H, title, sub, facecolor=fc, edgecolor=ec,
                  highlight=(i == 2))
    for i in range(2):
        draw_arrow(ax, 0.7 + i*4.15 + 3.6, n3_y + NODE_H/2,
                   0.7 + (i+1)*4.15, n3_y + NODE_H/2)

    # Phase 3 -> 4 arrow
    draw_arrow(ax, 6.25, py3 - 0.08, 6.25, py3 - 0.45, color="#999999", lw=2.0)

    # ================================================================
    # Phase 4: Validation & Submission (y: 0.3 ~ 2.05)
    # ================================================================
    py4, ph4 = 0.15, 1.9
    draw_phase_bg(ax, PHASE_X, py4, PHASE_W, ph4, PHASE_COLORS[3], "阶段四：模型验证与提交")

    n4_y = py4 + 0.65
    n4_data = [
        ("Desklib 5折验证", "分层K折·OOF预测·阈值搜索"),
        ("模型综合对比", "TF-IDF vs TextCNN vs Desklib"),
    ]
    for i, (title, sub) in enumerate(n4_data):
        nx = 1.3 + i * 4.5
        draw_card(ax, nx, n4_y, 2.8, NODE_H, title, sub)
    draw_arrow(ax, 4.1, n4_y + NODE_H/2, 5.8, n4_y + NODE_H/2)

    # Final output node
    draw_card(ax, 4.0, py4 + 0.1, 3.5, 0.45, "最终预测文件 pred.txt",
              facecolor="#FFF9E6", edgecolor="#C0A030", fontsize=11, highlight=True)
    draw_arrow(ax, 5.75, n4_y - 0.05, 5.75, py4 + 0.55 + 0.05, color="#888888")

    # --- Save ---
    out_path = OUTPUT_DIR / "figure_3_5_experiment_pipeline.png"
    fig.savefig(out_path, dpi=DPI, facecolor="white", edgecolor="none", pad_inches=0.2)
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
