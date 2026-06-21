"""
Clean experiment pipeline flowchart — v5: external phase labels, truly centered nodes.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_section32"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Font ---
fp = Path.home() / ".fonts" / "msyh.ttc"
if fp.exists():
    fm.fontManager.addfont(str(fp))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
else:
    for n in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]:
        if n in {f.name for f in fm.fontManager.ttflist}:
            plt.rcParams["font.family"] = n; break
plt.rcParams["axes.unicode_minus"] = False


def draw_node(ax, x, y, w, h, title, sub=None, fc="#FFF", ec="#999", lw=1.0, tc="#1a1a1a"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    if sub:
        ax.text(x + w/2, y + h*0.62, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w/2, y + h*0.25, sub, ha="center", va="center",
                fontsize=7.5, color="#777", zorder=4)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, c="#666", lw=1.2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=c, lw=lw), zorder=2)


def main():
    DPI = 300
    XW, YH = 13.0, 7.8
    fig, ax = plt.subplots(figsize=(13, 7.8), dpi=DPI, facecolor="white")
    ax.set_xlim(0, XW)
    ax.set_ylim(0, YH)
    ax.set_aspect("auto")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # ── Colors ──
    PC = [
        ("#E8F0FE", "#A0B4D0", "#2a4a7f"),
        ("#E6F3E6", "#A0C4A0", "#2a5f2a"),
        ("#FEF3E2", "#D0B890", "#7f5a20"),
        ("#F3E8F9", "#C0A8D0", "#4a2070"),
    ]
    TEXT = "#1a1a1a"

    # ── Layout constants ──
    NW, NH = 2.3, 0.48         # node width, height
    NODE_GAP = 0.35            # gap between nodes
    PHASE_H = 1.28             # uniform phase height
    PHASE_GAP = 0.48           # gap between phases (room for external labels)
    PHASE_MARGIN_X = 0.5       # phase box x-margin from canvas edges
    LABEL_OFFSET = 0.08        # label placed this far above phase box top

    # ── Phases ──
    phases = [
        ("阶段一：数据准备", [
            ("原始数据", None),
            ("数据检查", None),
            ("文本预处理", None),
        ]),
        ("阶段二：传统机器学习", [
            ("TF-IDF特征", None),
            ("sklearn baseline", None),
            ("LinearSVC调参", None),
            ("传统强基线", "LSVC-Cfg9，Acc=0.9982"),
        ]),
        ("阶段三：深度学习与开源检测模型", [
            ("TextCNN对照", None),
            ("Desklib直接迁移", None),
            ("Desklib监督微调", "验证集 Acc=0.9998"),
        ]),
        ("阶段四：模型验证与提交", [
            ("Desklib 5折验证", None),
            ("模型综合对比", None),
            ("生成pred.txt", None),
        ]),
    ]

    # ── Title ──
    title_y = YH - 0.30
    ax.text(XW / 2, title_y, "文本AI检测实验整体流程",
            ha="center", va="center", fontsize=17, fontweight="bold", color=TEXT)

    # phase1_top: first phase box top y-coordinate
    phase1_top = title_y - 0.45

    for pi in range(4):
        plabel, nodes_data = phases[pi]
        pc = PC[pi]

        phase_top = phase1_top - pi * (PHASE_H + PHASE_GAP)
        phase_bottom = phase_top - PHASE_H

        # ── Phase background box ──
        bg = FancyBboxPatch(
            (PHASE_MARGIN_X, phase_bottom), XW - 2 * PHASE_MARGIN_X, PHASE_H,
            boxstyle="round,pad=0.03",
            facecolor=pc[0], edgecolor=pc[1], linewidth=1.2, zorder=0)
        ax.add_patch(bg)

        # ── External phase label (above top-left corner of box) ──
        ax.text(PHASE_MARGIN_X + 0.25, phase_top + LABEL_OFFSET, plabel,
                fontsize=12, fontweight="bold", color=pc[2],
                ha="left", va="bottom", zorder=5)

        # ── Nodes: truly centered within the phase box ──
        n = len(nodes_data)
        total_w = n * NW + (n - 1) * NODE_GAP
        box_w = XW - 2 * PHASE_MARGIN_X         # phase box internal width
        start_x = PHASE_MARGIN_X + (box_w - total_w) / 2
        node_y = phase_top - 0.42 - NH           # uniform top margin within box

        for ni, (title, sub) in enumerate(nodes_data):
            nx = start_x + ni * (NW + NODE_GAP)
            if title == "Desklib监督微调":
                draw_node(ax, nx, node_y, NW, NH, title, sub,
                          fc="#FFFDE8", ec="#C0A030", lw=1.3)
            else:
                draw_node(ax, nx, node_y, NW, NH, title, sub)

        # ── Horizontal arrows ──
        for ni in range(n - 1):
            x1 = start_x + ni * (NW + NODE_GAP) + NW
            x2 = start_x + (ni + 1) * (NW + NODE_GAP)
            ay = node_y + NH / 2
            draw_arrow(ax, x1 + 0.02, ay, x2 - 0.02, ay)

        # ── Vertical arrow between phases ──
        if pi < 3:
            ay1 = phase_bottom - 0.05
            ay2 = phase_bottom - PHASE_GAP + 0.05
            draw_arrow(ax, XW / 2, ay1, XW / 2, ay2, c="#888", lw=1.8)

    # ── Verify ──
    p4_bottom = phase1_top - 3 * (PHASE_H + PHASE_GAP) - PHASE_H
    assert p4_bottom > 0.05, f"Phase 4 bottom {p4_bottom:.2f}"

    # ── Save ──
    out = OUTPUT_DIR / "figure_3_7_experiment_pipeline_v5.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.15,
                facecolor="white", edgecolor="none")
    print(f"Saved: {out}")
    print(f"Box area: {XW-2*PHASE_MARGIN_X:.1f} wide; P4 bottom={p4_bottom:.2f}; "
          f"max total_w={max(len(n[1]) for n in phases)*NW + (max(len(n[1]) for n in phases)-1)*NODE_GAP:.2f}")
    plt.close(fig)


if __name__ == "__main__":
    main()
