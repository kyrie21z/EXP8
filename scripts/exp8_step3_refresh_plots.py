#!/usr/bin/env python3
"""
实验8 Step 3 图表优化脚本
==========================
读取已有 cv_summary.csv，不重新训练，仅重新生成两张 CV 对比图。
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
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step3_tuning"
CSV_PATH = OUTPUT_DIR / "cv_summary.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
        print(f"[font] 已加载: {chosen}")
        return chosen
    else:
        print("[font] 警告：未找到中文字体")
        return None


# ---------------------------------------------------------------------------
# 配置名称 → 图表横轴标签
# ---------------------------------------------------------------------------

CONFIG_LABELS = {
    "LSVC-Cfg9":     "Cfg9\n1-3gram, 20万特征\nC=2",
    "LSVC-Cfg6":     "Cfg6\nC=2.0",
    "LSVC-Cfg8":     "Cfg8\n20万特征\nC=2",
    "LSVC-Cfg3":     "Cfg3\n1-3gram, 15万特征",
    "LSVC-Cfg7":     "Cfg7\n1-3gram, 20万特征",
    "LSVC-Cfg1":     "Cfg1\n基准配置",
    "LSVC-Cfg4":     "Cfg4\nmin_df=3",
    "LSVC-Cfg2":     "Cfg2\n15万特征",
    "LSVC-Cfg5":     "Cfg5\nC=0.5",
    "SGD-Baseline":  "SGD\n备用模型",
}


# ---------------------------------------------------------------------------
# 统一风格
# ---------------------------------------------------------------------------

def style_ax(ax, title, xlabel, ylabel, y_lim):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8)
    ax.tick_params(axis="both", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.set_ylim(*y_lim)


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def plot_comparison(df, metric_col, std_col, title, ylabel, ylim, save_path, cmap_name):
    fig, ax = plt.subplots(figsize=(14, 7))

    n = len(df)
    x = np.arange(n)
    means = df[metric_col].values
    stds = df[std_col].values
    labels = [CONFIG_LABELS.get(r["config_name"], r["config_name"]) for _, r in df.iterrows()]
    colors = plt.get_cmap(cmap_name)(np.linspace(0.35, 0.90, n + 1))[1:]

    bars = ax.bar(
        x, means, width=0.55, color=colors, edgecolor="#555555", linewidth=0.6,
        yerr=stds, capsize=4, error_kw={"linewidth": 1.0, "ecolor": "#444444"},
    )

    # 柱顶数值标注
    for bar, val, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.00008,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.5)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=10))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))

    style_ax(ax, title, "候选配置", ylabel, ylim)

    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {save_path}")


# ---------------------------------------------------------------------------
# 说明文件
# ---------------------------------------------------------------------------

def write_notes(font_name):
    path = OUTPUT_DIR / "plot_style_notes.txt"
    lines = [
        "实验8 Step 3 图表优化说明",
        "=" * 50,
        "",
        "本次重绘的图表:",
        "  - cv_accuracy_comparison.png",
        "  - cv_f1_comparison.png",
        "",
        "是否重新训练模型: 否",
        "是否重新做交叉验证: 否",
        "数据来源: outputs/exp8_step3_tuning/cv_summary.csv",
        "",
        "中文标题与坐标轴:",
        "  准确率图标题: 各候选配置交叉验证准确率对比",
        "  准确率图纵轴: 准确率",
        "  F1 图标题:    各候选配置交叉验证F1值对比",
        "  F1 图纵轴:    F1值",
        "  横轴:         候选配置",
        "",
        "Y 轴范围:",
        "  准确率图: [0.9950, 1.0005]",
        "  F1 图:    [0.9945, 1.0005]",
        "  解决之前上方留白过大的问题，聚焦高分区间。",
        "",
        "中文字体:",
        f"  使用: {font_name}",
        "  已解决中英混合问题。",
        "",
        "横轴标签:",
        "  每个配置名下方附简短参数说明（如 1-3gram, C=2 等），",
        "  三行显示，避免文字重叠。",
        "",
        "=" * 50,
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ {path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("实验8 Step 3 图表优化（不重新训练）")
    print("=" * 60)

    # 字体
    print("\n[1] 配置字体")
    font_name = setup_font()

    # 读数据
    print("\n[2] 读取 cv_summary.csv")
    if not CSV_PATH.exists():
        print(f"错误：{CSV_PATH} 不存在")
        sys.exit(1)
    df = pd.read_csv(CSV_PATH)
    # 已按 mean_accuracy 降序
    print(f"  共 {len(df)} 个配置:")
    for _, r in df.iterrows():
        print(f"    {r['config_name']:16s}  acc={r['mean_accuracy']:.6f}±{r['std_accuracy']:.6f}  "
              f"f1={r['mean_f1']:.6f}±{r['std_f1']:.6f}")

    # 准确率图
    print("\n[3] 生成准确率对比图")
    plot_comparison(
        df, "mean_accuracy", "std_accuracy",
        "各候选配置交叉验证准确率对比",
        "准确率",
        (0.9950, 1.0005),
        OUTPUT_DIR / "cv_accuracy_comparison.png",
        "Blues",
    )

    # F1 图
    print("\n[4] 生成F1值对比图")
    plot_comparison(
        df, "mean_f1", "std_f1",
        "各候选配置交叉验证F1值对比",
        "F1值",
        (0.9945, 1.0005),
        OUTPUT_DIR / "cv_f1_comparison.png",
        "Greens",
    )

    # 说明
    print("\n[5] 写优化说明")
    write_notes(font_name or "未知")

    print("\n" + "=" * 60)
    print("图表优化完成！")
    print(f"输出: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
