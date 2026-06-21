#!/usr/bin/env python3
"""
实验8 Step 2 图表优化脚本（v2）
================================
读取已有 metrics.csv 和混淆矩阵数据，不重新训练，仅重新生成图表。

变更（v2）：
  - 准确率图和 F1 图改为按指标降序排列（左侧最高）
  - 风格与 Step 3 最新图表保持一致
  - 优化 y 轴范围，减少留白
  - 模型标签使用双行规范格式
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step2_baselines"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 最优模型 (LinearSVC + word) 混淆矩阵 (来自训练报告)
BEST_CM = np.array([[3216, 3], [12, 2769]])

# ---------------------------------------------------------------------------
# 中文字体
# ---------------------------------------------------------------------------

def setup_font():
    chosen = None
    for fp, key in [
        (str(Path.home() / ".fonts" / "msyh.ttc"), "Microsoft YaHei"),
        (str(Path.home() / ".fonts" / "msyhbd.ttc"), "Microsoft YaHei"),
        ("/usr/share/fonts/truetype/arphic/uming.ttc", "UMing CN"),
        ("/usr/share/fonts/truetype/arphic/ukai.ttc", "UKai CN"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "CJK SC"),
    ]:
        try:
            fm.fontManager.addfont(fp)
            for f in fm.fontManager.ttflist:
                if key in f.name:
                    chosen = f.name
                    break
            if chosen:
                break
        except Exception:
            continue
    if chosen:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        print(f"[font] {chosen}")
        return chosen
    else:
        print("[font] 警告：未找到中文字体")
        return None


# ---------------------------------------------------------------------------
# 模型标签
# ---------------------------------------------------------------------------

def make_label(model_name, feature_type):
    """生成双行横轴标签。"""
    feat_map = {
        "word": "词级TF-IDF",
        "char": "字符级TF-IDF",
        "dummy": "多数类基准",
    }
    return f"{model_name}\n{feat_map.get(feature_type, feature_type)}"


# ---------------------------------------------------------------------------
# 统一样式
# ---------------------------------------------------------------------------

def style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8)
    ax.tick_params(axis="both", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)


# ---------------------------------------------------------------------------
# 准确率对比图（降序）
# ---------------------------------------------------------------------------

def plot_accuracy(df):
    path = OUTPUT_DIR / "accuracy_comparison.png"
    df_sorted = df.sort_values("accuracy", ascending=False)  # 降序

    labels = [make_label(r["model_name"], r["feature_type"]) for _, r in df_sorted.iterrows()]
    values = df_sorted["accuracy"].values

    fig, ax = plt.subplots(figsize=(13, 6.5))
    n = len(values)
    x = np.arange(n)
    colors = plt.cm.Blues(np.linspace(0.35, 0.90, n + 1))[1:]
    bars = ax.bar(x, values, width=0.55, color=colors, edgecolor="#555555", linewidth=0.6)

    for bar, val in zip(bars, values):
        offset = 0.020 if val < 0.6 else 0.003  # Dummy 值低，加大偏移
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.5)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    # y 轴：从略低于 Dummy (0.5365) 处开始，上限略高于最高值
    y_min = values.min() - 0.03  # Dummy ~0.5365 → y_min ≈ 0.5065
    y_max = values.max() + 0.008
    ax.set_ylim(y_min, min(y_max, 1.005))

    style_ax(ax, "各模型准确率对比（验证集）", "模型", "准确率")

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ 准确率对比图: {path}")


# ---------------------------------------------------------------------------
# F1 值对比图（降序）
# ---------------------------------------------------------------------------

def plot_f1(df):
    path = OUTPUT_DIR / "f1_comparison.png"
    df_sorted = df.sort_values("f1", ascending=False)  # 降序

    labels = [make_label(r["model_name"], r["feature_type"]) for _, r in df_sorted.iterrows()]
    values = df_sorted["f1"].values

    fig, ax = plt.subplots(figsize=(13, 6.5))
    n = len(values)
    x = np.arange(n)
    colors = plt.cm.Greens(np.linspace(0.35, 0.90, n + 1))[1:]
    bars = ax.bar(x, values, width=0.55, color=colors, edgecolor="#555555", linewidth=0.6)

    for bar, val in zip(bars, values):
        if val == 0.0:
            # Dummy F1=0：标注放在 x 轴略上方，避免与基线重叠
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                0.018,
                "0.0000",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#cc0000",
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.5)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    # y 轴下限固定为 0，上限略高于最高值
    ax.set_ylim(0.0, min(values.max() + 0.008, 1.005))

    style_ax(ax, "各模型F1值对比（验证集）", "模型", "F1值")

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ F1值对比图: {path}")


# ---------------------------------------------------------------------------
# 混淆矩阵图
# ---------------------------------------------------------------------------

def plot_confusion_matrix():
    path = OUTPUT_DIR / "confusion_matrix_best.png"
    cm = BEST_CM

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, labelpad=8)
    cbar.ax.tick_params(labelsize=10)

    class_labels = ["人工撰写（0）", "AI生成（1）"]
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=class_labels, yticklabels=class_labels)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#222222",
                fontsize=18, fontweight="bold",
            )

    style_ax(ax, "混淆矩阵 — LinearSVC（词级TF-IDF）", "预测标签", "真实标签")
    ax.set_title("混淆矩阵 — LinearSVC（词级TF-IDF）", fontsize=14, fontweight="bold", pad=12)

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ 混淆矩阵图: {path}")


# ---------------------------------------------------------------------------
# 说明文件
# ---------------------------------------------------------------------------

def write_notes(font_name):
    path = OUTPUT_DIR / "plot_style_notes.txt"
    lines = [
        "实验8 Step 2 图表优化说明 (v2)",
        "=" * 50,
        "",
        "本次更新内容:",
        "  - 准确率图和F1图改为按指标降序排列（左侧最高），与Step 3一致",
        "  - 优化y轴范围，减少上方留白",
        "  - 模型标签统一使用双行规范格式",
        "  - 图表风格与Step 3最新图表保持一致",
        "",
        "是否重新训练模型: 否",
        "是否重新做验证: 否",
        "数据来源:",
        "  - outputs/exp8_step2_baselines/metrics.csv",
        "  - 混淆矩阵: [[3216,3],[12,2769]] (来自训练报告)",
        "",
        "中文标注:",
        "  准确率图标题: 各模型准确率对比（验证集）",
        "  准确率图纵轴: 准确率",
        "  F1图标题:     各模型F1值对比（验证集）",
        "  F1图纵轴:     F1值",
        "  混淆矩阵标题: 混淆矩阵 — LinearSVC（词级TF-IDF）",
        "  混淆矩阵纵轴: 真实标签",
        "  混淆矩阵横轴: 预测标签",
        "  颜色条:       样本数量",
        "",
        "模型标签格式 (双行):",
        "  模型名",
        "  词级TF-IDF / 字符级TF-IDF / 多数类基准",
        "",
        "中文字体:",
        f"  {font_name}",
        "",
        "图表风格: 与Step 3统一 (300 dpi, Blues/Greens配色,",
        "  隐藏上/右边线, 淡化网格线)",
        "=" * 50,
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ 优化说明: {path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("实验8 Step 2 图表优化 v2（降序排列，不重训练）")
    print("=" * 60)

    print("\n[1] 配置字体")
    fname = setup_font()

    print("\n[2] 读取 metrics.csv")
    if not METRICS_PATH.exists():
        print(f"错误：{METRICS_PATH} 不存在")
        sys.exit(1)
    df = pd.read_csv(METRICS_PATH)
    print(f"  共 {len(df)} 个模型:")
    for _, r in df.iterrows():
        print(f"    {r['model_name']:20s} {r['feature_type']:6s}  "
              f"acc={r['accuracy']:.4f}  f1={r['f1']:.4f}")

    print("\n[3] 生成图表 (降序)")
    plot_accuracy(df)
    plot_f1(df)
    plot_confusion_matrix()

    print("\n[4] 写优化说明")
    write_notes(fname or "未知")

    print("\n" + "=" * 60)
    print("Step 2 图表优化完成！")
    print(f"输出: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
