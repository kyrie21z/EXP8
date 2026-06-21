"""
实验8 第3章第1节：数据集统计与可视化
生成基础统计、文本长度分布、标签分布等图表。
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_chapter3_section31"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "ai_generated_train.parquet"
TEST_PATH = DATA_DIR / "ai_generated_test.parquet"

# ── Chinese font setup ─────────────────────────────────────────
def setup_chinese_font():
    font_path = Path.home() / ".fonts" / "msyh.ttc"
    if font_path.exists():
        fm.fontManager.addfont(str(font_path))
        font_prop = fm.FontProperties(fname=str(font_path))
        family = font_prop.get_name()
        plt.rcParams["font.family"] = family
    else:
        candidates = [
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "AR PL UMing CN",
            "SimHei",
        ]
        available = {f.name for f in fm.fontManager.ttflist}
        for name in candidates:
            if name in available:
                plt.rcParams["font.family"] = name
                break
    # Suppress glyph warnings for MathText
    plt.rcParams["axes.unicode_minus"] = False


def label_to_name(label: int) -> str:
    return "AI生成" if label == 1 else "人工撰写"


def compute_stats(series: pd.Series, name: str = "") -> dict:
    """Compute descriptive statistics for a numeric series."""
    vals = series.dropna()
    return {
        "name": name,
        "count": len(vals),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": int(vals.min()),
        "q25": float(vals.quantile(0.25)),
        "median": float(vals.median()),
        "q75": float(vals.quantile(0.75)),
        "max": int(vals.max()),
    }


def main():
    setup_chinese_font()

    # ── 1. Read data ──────────────────────────────────────────
    print("Reading data...")
    df_train = pd.read_parquet(TRAIN_PATH)
    df_test = pd.read_parquet(TEST_PATH)

    # Convert ArrowDtype to numpy strings
    texts_train = df_train["text"].to_numpy(dtype=str, na_value="")
    labels_train = df_train["generated"].to_numpy(dtype=int, na_value=0)
    texts_test = df_test["text"].to_numpy(dtype=str, na_value="")

    n_train = len(texts_train)
    n_test = len(texts_test)

    human_mask = labels_train == 0
    ai_mask = labels_train == 1
    n_human = human_mask.sum()
    n_ai = ai_mask.sum()

    # ── 2. Text length statistics ─────────────────────────────
    print("Computing text lengths...")
    # Character length (chinese chars count each char)
    char_len_train = np.array([len(t) for t in texts_train])
    char_len_test = np.array([len(t) for t in texts_test])

    # Word count (split by whitespace)
    word_count_train = np.array([len(t.split()) for t in texts_train])
    word_count_test = np.array([len(t.split()) for t in texts_test])

    # Stats dicts
    char_train_stats = compute_stats(pd.Series(char_len_train), "训练集-字符长度")
    char_test_stats = compute_stats(pd.Series(char_len_test), "测试集-字符长度")
    word_train_stats = compute_stats(pd.Series(word_count_train), "训练集-词数")
    word_test_stats = compute_stats(pd.Series(word_count_test), "测试集-词数")

    char_train_human_stats = compute_stats(
        pd.Series(char_len_train[human_mask]), "训练集-人工撰写-字符长度"
    )
    char_train_ai_stats = compute_stats(
        pd.Series(char_len_train[ai_mask]), "训练集-AI生成-字符长度"
    )

    # ── 3. Data quality checks ────────────────────────────────
    print("Checking data quality...")
    blank_texts_train = np.sum(char_len_train == 0)
    blank_texts_test = np.sum(char_len_test == 0)
    very_short_train = np.sum(char_len_train < 10)
    very_short_test = np.sum(char_len_test < 10)
    very_short_threshold_human = np.sum(char_len_train[human_mask] < 10)
    very_short_threshold_ai = np.sum(char_len_train[ai_mask] < 10)

    # ── 4. Save text summary ─────────────────────────────────
    print("Saving section31_dataset_summary.txt...")
    summary_path = OUTPUT_DIR / "section31_dataset_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("实验8 第3.1节：实验任务与数据集说明 — 基础统计\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"训练集样本数：{n_train:,}\n")
        f.write(f"测试集样本数：{n_test:,}\n\n")

        f.write("【标签分布】\n")
        f.write(f"  人工撰写(0)：{n_human:,} ({n_human / n_train * 100:.2f}%)\n")
        f.write(f"  AI生成(1)：  {n_ai:,} ({n_ai / n_train * 100:.2f}%)\n")
        f.write(f"  标签平衡性：{'基本均衡' if 0.4 < n_ai / n_train < 0.6 else '不均衡'}\n\n")

        f.write("【文本长度统计 — 字符数】\n")
        for s in [char_train_stats, char_test_stats,
                  char_train_human_stats, char_train_ai_stats]:
            f.write(f"  {s['name']}：\n")
            f.write(f"    样本数: {s['count']:,}\n")
            f.write(f"    均值:   {s['mean']:.1f}\n")
            f.write(f"    中位数: {s['median']:.1f}\n")
            f.write(f"    标准差: {s['std']:.1f}\n")
            f.write(f"    最小值: {s['min']}\n")
            f.write(f"    最大值: {s['max']}\n")
            f.write(f"    Q1:     {s['q25']:.1f}\n")
            f.write(f"    Q3:     {s['q75']:.1f}\n\n")

        f.write("【文本长度统计 — 词数】\n")
        for s in [word_train_stats, word_test_stats]:
            f.write(f"  {s['name']}：\n")
            f.write(f"    样本数: {s['count']:,}\n")
            f.write(f"    均值:   {s['mean']:.1f}\n")
            f.write(f"    中位数: {s['median']:.1f}\n")
            f.write(f"    标准差: {s['std']:.1f}\n")
            f.write(f"    最小值: {s['min']}\n")
            f.write(f"    最大值: {s['max']}\n\n")

        f.write("【数据质量检查】\n")
        f.write(f"  训练集空白文本（字符=0）：{blank_texts_train}\n")
        f.write(f"  测试集空白文本（字符=0）：{blank_texts_test}\n")
        f.write(f"  训练集极短文本（<10字符）：{very_short_train}\n")
        f.write(f"    - 其中人工撰写：{very_short_threshold_human}\n")
        f.write(f"    - 其中AI生成：{very_short_threshold_ai}\n")
        f.write(f"  测试集极短文本（<10字符）：{very_short_test}\n")
        f.write(f"  缺失文本（NaN/None）：\n")
        f.write(f"    训练集: {df_train['text'].isna().sum()}\n")
        f.write(f"    测试集: {df_test['text'].isna().sum()}\n")

    # ── 5. Save summary CSV ──────────────────────────────────
    print("Saving section31_dataset_summary.csv...")
    csv_path = OUTPUT_DIR / "section31_dataset_summary.csv"
    all_stats = [
        char_train_stats, char_test_stats,
        char_train_human_stats, char_train_ai_stats,
        word_train_stats, word_test_stats,
    ]
    df_stats = pd.DataFrame(all_stats)
    df_stats.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # ── 6. Save basic info table ─────────────────────────────
    print("Saving section31_basic_info_table.csv...")
    info_table_path = OUTPUT_DIR / "section31_basic_info_table.csv"
    info_rows = [
        {
            "数据集": "ai_generated_train.parquet",
            "样本数": n_train,
            "主要字段": "text, generated",
            "标签情况": f"二分类(0=人工撰写:{n_human}, 1=AI生成:{n_ai})",
            "用途": "模型训练与验证",
        },
        {
            "数据集": "ai_generated_test.parquet",
            "样本数": n_test,
            "主要字段": "text",
            "标签情况": "无标签(竞赛测试集)",
            "用途": "最终预测提交",
        },
    ]
    df_info = pd.DataFrame(info_rows)
    df_info.to_csv(info_table_path, index=False, encoding="utf-8-sig")

    # ── 7. Figure settings ───────────────────────────────────
    DPI = 300
    BAR_COLORS = ["#5B9BD5", "#ED7D31"]  # Blue for train, Orange for test
    LABEL_COLORS = ["#4472C4", "#C0504D"]  # Blue for human, Red for AI

    def save_fig(fig, name):
        path = OUTPUT_DIR / name
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"Saved: {path}")
        plt.close(fig)

    # ── 图3-1：dataset_size_comparison.png ──────────────────
    print("Creating 图3-1: dataset_size_comparison...")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    datasets = ["训练集", "测试集"]
    sizes = [n_train, n_test]
    bars = ax.bar(datasets, sizes, color=BAR_COLORS, width=0.45, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + n_train * 0.01,
                f"{val:,}", ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.set_title("文本AI检测数据集样本规模", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("数据集", fontsize=12)
    ax.set_ylabel("样本数", fontsize=12)
    ax.set_ylim(0, max(sizes) * 1.15)
    ax.tick_params(labelsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "dataset_size_comparison.png")

    # ── 图3-2：train_label_distribution.png ─────────────────
    print("Creating 图3-2: train_label_distribution...")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    categories = ["人工撰写", "AI生成"]
    counts = [n_human, n_ai]
    bars = ax.bar(categories, counts, color=LABEL_COLORS, width=0.45, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + n_train * 0.01,
                f"{val:,}\n({val / n_train * 100:.1f}%)",
                ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_title("训练集标签分布情况", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("类别", fontsize=12)
    ax.set_ylabel("样本数", fontsize=12)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.tick_params(labelsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "train_label_distribution.png")

    # ── 图3-3：text_length_distribution_train_test.png ───────
    print("Creating 图3-3: text_length_distribution_train_test...")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)

    # Determine bins based on all data
    all_lens = np.concatenate([char_len_train, char_len_test])
    p99 = np.percentile(all_lens, 99)
    bins = 60

    for ax, lengths, label, color in zip(
        axes,
        [char_len_train, char_len_test],
        ["训练集", "测试集"],
        BAR_COLORS,
    ):
        ax.hist(lengths, bins=bins, color=color, alpha=0.75, edgecolor="white", linewidth=0.3)
        ax.axvline(np.median(lengths), color="darkred", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_title(f"{label}文本长度分布", fontsize=13, fontweight="bold")
        ax.set_xlabel("文本长度（字符数）", fontsize=11)
        ax.set_ylabel("样本数量", fontsize=11)
        ax.set_xlim(0, p99)
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Annotate median
        med_val = np.median(lengths)
        ax.annotate(f"中位数: {med_val:.0f}",
                    xy=(med_val, ax.get_ylim()[1] * 0.92),
                    fontsize=10, color="darkred", fontweight="bold",
                    ha="left", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    figspl = fig.suptitle("文本长度分布情况", fontsize=15, fontweight="bold", y=0.99)
    fig.tight_layout(pad=2.5)
    save_fig(fig, "text_length_distribution_train_test.png")

    # ── 图3-4（可选）：text_length_by_label_boxplot.png ─────
    print("Creating 图3-4(可选): text_length_by_label_boxplot...")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    human_lengths = char_len_train[human_mask]
    ai_lengths = char_len_train[ai_mask]

    bp = ax.boxplot(
        [human_lengths, ai_lengths],
        labels=["人工撰写", "AI生成"],
        patch_artist=True,
        widths=0.4,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=7),
        medianprops=dict(color="darkred", linewidth=2),
    )
    bp["boxes"][0].set_facecolor(LABEL_COLORS[0])
    bp["boxes"][1].set_facecolor(LABEL_COLORS[1])
    for patch in bp["boxes"]:
        patch.set_alpha(0.7)

    # Add mean value text
    for i, lens in enumerate([human_lengths, ai_lengths]):
        mean_val = lens.mean()
        ax.text(i + 1, ax.get_ylim()[1] * 0.95,
                f"均值: {mean_val:.0f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_title("不同类别文本长度分布对比", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("类别", fontsize=12)
    ax.set_ylabel("文本长度（字符数）", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "text_length_by_label_boxplot.png")

    # ── 8. Summary ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("生成完成！文件列表：")
    print(f"  1. {OUTPUT_DIR}/section31_dataset_summary.txt")
    print(f"  2. {OUTPUT_DIR}/section31_dataset_summary.csv")
    print(f"  3. {OUTPUT_DIR}/dataset_size_comparison.png")
    print(f"  4. {OUTPUT_DIR}/train_label_distribution.png")
    print(f"  5. {OUTPUT_DIR}/text_length_distribution_train_test.png")
    print(f"  6. {OUTPUT_DIR}/text_length_by_label_boxplot.png")
    print(f"  7. {OUTPUT_DIR}/section31_basic_info_table.csv")
    print(f"\n训练集: {n_train:,} | 测试集: {n_test:,}")
    print(f"标签分布: 人工撰写={n_human:,} ({n_human/n_train*100:.1f}%) | "
          f"AI生成={n_ai:,} ({n_ai/n_train*100:.1f}%)")
    print(f"训练集字符长度 — 均值: {char_train_stats['mean']:.0f} | "
          f"中位: {char_train_stats['median']:.0f} | "
          f"min: {char_train_stats['min']} | max: {char_train_stats['max']}")
    print(f"训练集词数 — 均值: {word_train_stats['mean']:.0f} | "
          f"中位: {word_train_stats['median']:.0f}")
    print(f"空白文本: 训练集={blank_texts_train} | 测试集={blank_texts_test}")
    print(f"极短文本(<10字符): 训练集={very_short_train} | 测试集={very_short_test}")


if __name__ == "__main__":
    main()
