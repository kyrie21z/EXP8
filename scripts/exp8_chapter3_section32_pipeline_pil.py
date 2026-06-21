"""
Generate experiment pipeline flowchart (Figure 3-5) using PIL/Pillow.
Complete control over text rendering with Microsoft YaHei font.
"""

from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_section32"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Font loading ---
FONT_PATH = Path.home() / ".fonts" / "msyh.ttc"
FONT_BOLD_PATH = Path.home() / ".fonts" / "msyhbd.ttc"

def load_font(size, bold=False):
    path = FONT_BOLD_PATH if bold and FONT_BOLD_PATH.exists() else FONT_PATH
    return ImageFont.truetype(str(path), size)


def main():
    W, H = 3900, 3150  # ~13x10.5 inches at 300 DPI
    DPI = 300

    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Color palette
    PHASE_BG = ["#E8F0FE", "#E6F3E6", "#FEF3E2", "#F3E8F9"]
    PHASE_BORDER = ["#A0B4D0", "#A0C4A0", "#D0B890", "#C0A8D0"]
    PHASE_TEXT = ["#2a4a7f", "#2a5f2a", "#7f5a20", "#4a2070"]
    NODE_FILL = "#FFFFFF"
    NODE_BORDER = "#999999"
    NODE_HL_FILL = "#FFF9E6"
    NODE_HL_BORDER = "#C0A030"
    TEXT_DARK = "#1a1a1a"
    TEXT_GREY = "#666666"
    TEXT_MEDIUM = "#777777"

    # --- Helper functions ---
    def draw_rounded_rect(x1, y1, x2, y2, radius, fill, outline, width=2):
        """Draw a rounded rectangle."""
        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=fill, outline=outline, width=width)

    def draw_arrow(x1, y1, x2, y2, color=TEXT_GREY, width=3):
        """Draw a line with arrowhead."""
        import math
        draw.line([x1, y1, x2, y2], fill=color, width=width)
        # Arrowhead
        angle = math.atan2(y2 - y1, x2 - x1)
        arrow_len = 18
        ax1 = x2 - arrow_len * math.cos(angle - 0.4)
        ay1 = y2 - arrow_len * math.sin(angle - 0.4)
        ax2 = x2 - arrow_len * math.cos(angle + 0.4)
        ay2 = y2 - arrow_len * math.sin(angle + 0.4)
        draw.polygon([(x2, y2), (ax1, ay1), (ax2, ay2)], fill=color)

    def text_center(x, y, text, font_size=26, bold=True, color=TEXT_DARK):
        """Draw centered text."""
        font = load_font(font_size, bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x - tw // 2, y - th // 2), text, fill=color, font=font)

    def text_left(x, y, text, font_size=22, bold=False, color=TEXT_DARK):
        """Draw left-aligned text."""
        font = load_font(font_size, bold)
        draw.text((x, y), text, fill=color, font=font)

    def text_center_sub(x, y, title, subtitle, title_size=26, sub_size=18, color=TEXT_DARK):
        """Draw centered title with subtitle below."""
        text_center(x, y - 14, title, title_size, True, color)
        text_center(x, y + 16, subtitle, sub_size, False, TEXT_MEDIUM)

    # Margins
    ML, MR, MT, MB = 160, 160, 120, 80
    usable_w = W - ML - MR
    usable_h = H - MT - MB

    # Phase layout
    phase_gap = 60
    n_phases = 4
    phase_h = (usable_h - phase_gap * 3) // 4
    phase_x = ML
    phase_w = usable_w

    # Phase data: (label, nodes, detail_texts)
    phases = [
        ("阶段一：数据准备", [
            ("原始数据", "30,000训练集 + 20,000测试集"),
            ("数据检查", "缺失值·标签分布·文本长度"),
            ("文本预处理", "分词·清洗·标准化"),
        ], None),
        ("阶段二：传统机器学习", [
            [("TF-IDF特征表示", "词级 + 字符级 N-gram"),
             ("sklearn模型baseline", "7种模型·最优 LinearSVC (F1=0.9973)")],
            [("LinearSVC参数调优", "5折CV·9个配置网格搜索"),
             ("5折交叉验证", "最佳配置 acc=0.998233")],
        ], ["基线对比：7种分类器 × 2种特征 → 确认传统方法上限",
            "调优：C·惩罚·损失·正则化 → 取得强基线 (acc>0.998)"]),
        ("阶段三：深度学习与开源检测模型", [
            ("TextCNN对照实验", "多尺度卷积·全局池化\nacc=0.994667"),
            ("Desklib直接迁移", "DeBERTa-v3-large·权重映射\nacc=0.996200"),
            ("★ Desklib监督微调", "head-tail-512·AdamW·BF16\nacc=0.999800"),
        ], None),
        ("阶段四：模型验证与提交", [
            ("Desklib 5折验证", "分层K折·OOF预测·阈值搜索"),
            ("模型综合对比", "TF-IDF vs TextCNN vs Desklib"),
        ], None),
    ]

    # --- Draw title ---
    text_center(ML + usable_w // 2, MT // 2, "文本AI检测实验整体流程", font_size=44, bold=True)

    for p_idx, (phase_label, nodes, details) in enumerate(phases):
        py = MT + p_idx * (phase_h + phase_gap)
        px = phase_x
        pw = phase_w
        ph = phase_h

        # Phase background
        draw_rounded_rect(px, py, px + pw, py + ph, 20,
                         PHASE_BG[p_idx], PHASE_BORDER[p_idx], width=3)

        # Phase label
        text_left(px + 30, py + 20, phase_label, font_size=28, bold=True, color=PHASE_TEXT[p_idx])

        if p_idx == 0:
            # Phase 1: 3 nodes in a row
            n_nodes = len(nodes)
            node_w = 520
            node_h = 130
            total_w = n_nodes * node_w + (n_nodes - 1) * 100
            start_x = px + (pw - total_w) // 2
            node_y = py + (ph - node_h) // 2 + 15

            for i, (title, sub) in enumerate(nodes):
                nx = start_x + i * (node_w + 100)
                draw_rounded_rect(nx, node_y, nx + node_w, node_y + node_h, 15,
                                 NODE_FILL, NODE_BORDER, width=3)
                text_center_sub(nx + node_w // 2, node_y + node_h // 2, title, sub)

                if i < n_nodes - 1:
                    ax1 = nx + node_w + 10
                    ax2 = nx + node_w + 90
                    ay = node_y + node_h // 2
                    draw_arrow(ax1, ay, ax2, ay)

        elif p_idx == 1:
            # Phase 2: 2 rows × 2 cols
            node_w = 580
            node_h = 120
            row_gap = 60
            col1_x = px + 140
            col2_x = col1_x + node_w + 120

            for row_i, row_nodes in enumerate(nodes):
                row_y = py + 55 + row_i * (node_h + row_gap)
                for col_i, (title, sub) in enumerate(row_nodes):
                    nx = col1_x if col_i == 0 else col2_x
                    ny = row_y
                    draw_rounded_rect(nx, ny, nx + node_w, ny + node_h, 15,
                                     NODE_FILL, NODE_BORDER, width=3)
                    text_center_sub(nx + node_w // 2, ny + node_h // 2, title, sub)

                # Horizontal arrow
                draw_arrow(col1_x + node_w + 10, row_y + node_h // 2,
                          col2_x - 10, row_y + node_h // 2)

            # Vertical arrows
            for cx in [col1_x + node_w // 2, col2_x + node_w // 2]:
                draw_arrow(cx, py + 55 + node_h + 10, cx, py + 55 + node_h + row_gap - 10,
                          color=TEXT_GREY)

            # Detail text on right
            if details:
                dx = col2_x + node_w + 40
                for di, dtext in enumerate(details):
                    text_left(dx, py + 70 + di * 65, dtext, font_size=20, color=TEXT_GREY)

        elif p_idx == 2:
            # Phase 3: 3 nodes in a row + accuracy annotations
            n_nodes = len(nodes)
            node_w = 620
            node_h = 140
            total_w = n_nodes * node_w + (n_nodes - 1) * 80
            start_x = px + (pw - total_w) // 2
            node_y = py + (ph - node_h) // 2 + 10

            for i, (title, sub) in enumerate(nodes):
                nx = start_x + i * (node_w + 80)
                is_highlight = "★" in title
                fill_c = NODE_HL_FILL if is_highlight else NODE_FILL
                border_c = NODE_HL_BORDER if is_highlight else NODE_BORDER
                border_w = 4 if is_highlight else 3

                draw_rounded_rect(nx, node_y, nx + node_w, node_y + node_h, 15,
                                 fill_c, border_c, width=border_w)
                # Title with possible star prefix
                display_title = title.replace("★ ", "")
                text_center(nx + node_w // 2, node_y + node_h // 2 - 16,
                          display_title, font_size=26, bold=True)
                # Subtitle may have multiple lines
                sub_lines = sub.split("\n")
                for li, line in enumerate(sub_lines):
                    sub_color = TEXT_MEDIUM if "acc=" in line else TEXT_MEDIUM
                    if "0.999800" in line:
                        sub_color = "#8b6914"
                    text_center(nx + node_w // 2, node_y + node_h // 2 + 14 + li * 26,
                              line, font_size=18, bold=False, color=sub_color)

                # Star indicator for highlight
                if is_highlight and "★" in title:
                    text_center(nx + node_w - 30, node_y + 20, "★", font_size=28, bold=True, color="#C0A030")

                if i < n_nodes - 1:
                    draw_arrow(nx + node_w + 8, node_y + node_h // 2,
                              nx + node_w + 72, node_y + node_h // 2)

        elif p_idx == 3:
            # Phase 4: 2 nodes + final output
            node_w = 620
            node_h = 120
            col1_x = px + (pw - node_w * 2 - 100) // 2
            col2_x = col1_x + node_w + 100
            row1_y = py + 55
            row2_y = py + ph - 110

            for col_i, (title, sub) in enumerate(nodes):
                nx = col1_x if col_i == 0 else col2_x
                draw_rounded_rect(nx, row1_y, nx + node_w, row1_y + node_h, 15,
                                 NODE_FILL, NODE_BORDER, width=3)
                text_center_sub(nx + node_w // 2, row1_y + node_h // 2, title, sub)

            draw_arrow(col1_x + node_w + 10, row1_y + node_h // 2,
                      col2_x - 10, row1_y + node_h // 2)

            # Final output node (centered below)
            final_w = 700
            final_x = px + (pw - final_w) // 2
            draw_rounded_rect(final_x, row2_y, final_x + final_w, row2_y + 80, 15,
                             NODE_HL_FILL, NODE_HL_BORDER, width=4)
            text_center(final_x + final_w // 2, row2_y + 40,
                       "最终预测文件 pred.txt", font_size=28, bold=True, color="#8b6914")

            # Arrow from row1 center to final
            draw_arrow((col1_x + node_w // 2 + col2_x + node_w // 2) // 2,
                      row1_y + node_h + 5,
                      final_x + final_w // 2,
                      row2_y - 5, color=TEXT_GREY)

        # Inter-phase arrows
        if p_idx < n_phases - 1:
            center_x = px + pw // 2
            arrow_y1 = py + ph + 5
            arrow_y2 = py + ph + phase_gap - 10
            draw_arrow(center_x, arrow_y1, center_x, arrow_y2, color="#999999", width=4)

    # --- Save ---
    out_path = OUTPUT_DIR / "figure_3_5_experiment_pipeline.png"
    img.save(out_path, dpi=(DPI, DPI), format="PNG")
    print(f"Saved: {out_path}")
    print(f"Size: {W}x{H}, DPI: {DPI}")


if __name__ == "__main__":
    main()
