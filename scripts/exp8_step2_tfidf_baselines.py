#!/usr/bin/env python3
"""
实验8：文本AI检测二分类任务 —— 第二阶段：TF-IDF + 传统机器学习 Baseline
========================================================================
功能：
  1. 读取训练集/测试集 parquet
  2. 80/20 分层划分训练集和验证集
  3. 构建 7 个 baseline 模型（word-level & char-level TF-IDF）
  4. 验证集评价（accuracy, precision, recall, f1, confusion matrix, classification_report）
  5. 保存 metrics.csv、综合报告、最优模型信息、图表

注意：
  - 本阶段只做验证集 baseline，不生成 pred.txt，不训练最终模型
  - 不修改原始 parquet 文件
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 非交互后端，不弹窗
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---- 配置中文字体（优先微软雅黑 → 文鼎明体/楷体 → Noto Sans CJK） ----
_font_name = None
for _fp, _key in [
    (str(Path.home() / ".fonts" / "msyh.ttc"), "Microsoft YaHei"),
    (str(Path.home() / ".fonts" / "msyhbd.ttc"), "Microsoft YaHei"),
    ("/usr/share/fonts/truetype/arphic/uming.ttc", "UMing CN"),
    ("/usr/share/fonts/truetype/arphic/ukai.ttc", "UKai CN"),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "CJK SC"),
]:
    try:
        fm.fontManager.addfont(_fp)
        for _f in fm.fontManager.ttflist:
            if _key in _f.name:
                _font_name = _f.name
                break
        if _font_name:
            break
    except Exception:
        continue
if _font_name:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    print(f"[font] 已加载中文字体: {_font_name}")
else:
    print("[font] 警告：未找到中文字体")
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# 全局常量
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
TEST_PATH = BASE_DIR / "ai_generated_test.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step2_baselines"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. 数据读取与清洗
# ---------------------------------------------------------------------------

def load_and_clean_data():
    """读取 parquet 文件并做基本清洗，返回 (df_train, df_test)。"""
    print("=" * 70)
    print("[1] 读取数据")
    print("-" * 40)

    if not TRAIN_PATH.exists():
        print(f"错误：训练集文件不存在: {TRAIN_PATH}")
        sys.exit(1)
    if not TEST_PATH.exists():
        print(f"错误：测试集文件不存在: {TEST_PATH}")
        sys.exit(1)

    try:
        df_train = pd.read_parquet(TRAIN_PATH)
        df_test = pd.read_parquet(TEST_PATH)
    except Exception as e:
        print(f"错误：读取 parquet 失败: {e}")
        sys.exit(1)

    print(f"  训练集 shape: {df_train.shape}")
    print(f"  测试集 shape: {df_test.shape}")

    # 清洗文本列
    for df, name in [(df_train, "训练集"), (df_test, "测试集")]:
        col = df.columns[0]
        # 转为字符串
        df[col] = df[col].astype(str)
        # NaN 替换为空字符串
        df[col] = df[col].fillna("")
        # 去除首尾空白
        df[col] = df[col].str.strip()
        # 纯空白文本替换为空字符串
        blank_mask = df[col].str.strip() == ""
        n_blank = blank_mask.sum()
        if n_blank > 0:
            df.loc[blank_mask, col] = ""
            print(f"  {name} 中 {n_blank} 条纯空白文本已替换为空字符串")

    # 训练集标签统一为 int（0/1）
    label_col = df_train.columns[1]
    df_train[label_col] = df_train[label_col].astype(float).astype(int)

    print("  ✓ 数据清洗完成")
    return df_train, df_test


# ---------------------------------------------------------------------------
# 2. 训练/验证集划分
# ---------------------------------------------------------------------------

def split_train_val(df_train):
    """80/20 分层划分，返回 X_train, X_val, y_train, y_val。"""
    print("\n" + "=" * 70)
    print("[2] 训练集/验证集划分")
    print("-" * 40)

    text_col = df_train.columns[0]
    label_col = df_train.columns[1]

    # 转为 numpy array，避免 pyarrow string 类型导致的索引问题
    X = df_train[text_col].to_numpy(dtype=str, na_value="")
    y = df_train[label_col].to_numpy(dtype=int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"  训练子集 shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"  验证子集 shape: X_val={X_val.shape}, y_val={y_val.shape}")

    # 标签分布
    train_unique, train_counts = np.unique(y_train, return_counts=True)
    val_unique, val_counts = np.unique(y_val, return_counts=True)

    print(f"\n  训练子集标签分布:")
    for lbl, cnt in zip(train_unique, train_counts):
        print(f"    标签 {lbl}: {cnt} 条  ({cnt / len(y_train) * 100:.2f}%)")
    print(f"  验证子集标签分布:")
    for lbl, cnt in zip(val_unique, val_counts):
        print(f"    标签 {lbl}: {cnt} 条  ({cnt / len(y_val) * 100:.2f}%)")

    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# 3. 定义模型
# ---------------------------------------------------------------------------

def build_models():
    """构建所有 baseline 模型 Pipeline 字典。

    返回 list of (model_name, feature_type, pipeline)
    feature_type: "word" 或 "char" 或 "dummy"
    """
    # TF-IDF 参数
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=100000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
        stop_words=None,
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=120000,
        min_df=2,
        sublinear_tf=True,
        lowercase=True,
    )

    models = []

    # 1) DummyClassifier (most_frequent)
    models.append((
        "DummyClassifier",
        "dummy",
        Pipeline([
            ("tfidf", TfidfVectorizer(max_features=100)),
            ("clf", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
        ]),
    ))

    # 2) MultinomialNB + word TF-IDF
    models.append((
        "MultinomialNB",
        "word",
        Pipeline([
            ("tfidf", word_tfidf),
            ("clf", MultinomialNB()),
        ]),
    ))

    # 3) LogisticRegression + word TF-IDF
    models.append((
        "LogisticRegression",
        "word",
        Pipeline([
            ("tfidf", word_tfidf),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
    ))

    # 4) LinearSVC + word TF-IDF
    models.append((
        "LinearSVC",
        "word",
        Pipeline([
            ("tfidf", word_tfidf),
            ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
        ]),
    ))

    # 5) LogisticRegression + char TF-IDF
    models.append((
        "LogisticRegression",
        "char",
        Pipeline([
            ("tfidf", char_tfidf),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
    ))

    # 6) LinearSVC + char TF-IDF
    models.append((
        "LinearSVC",
        "char",
        Pipeline([
            ("tfidf", char_tfidf),
            ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
        ]),
    ))

    # 7) SGDClassifier + word TF-IDF
    models.append((
        "SGDClassifier",
        "word",
        Pipeline([
            ("tfidf", word_tfidf),
            ("clf", SGDClassifier(loss="hinge", random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
    ))

    return models


# ---------------------------------------------------------------------------
# 4. 训练与评价
# ---------------------------------------------------------------------------

def evaluate_model(model_name, feature_type, pipeline, X_train, y_train, X_val, y_val):
    """训练并评价单个模型，返回结果字典。"""
    print(f"\n{'─' * 50}")
    print(f"  模型: {model_name}  |  特征: {feature_type}")
    print(f"{'─' * 50}")

    # 训练计时
    t0 = time.time()
    try:
        pipeline.fit(X_train, y_train)
    except Exception as e:
        print(f"  ✗ 训练失败: {e}")
        return None
    train_time = time.time() - t0

    # 预测计时
    t0 = time.time()
    try:
        y_pred = pipeline.predict(X_val)
    except Exception as e:
        print(f"  ✗ 预测失败: {e}")
        return None
    predict_time = time.time() - t0

    # 指标
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average="binary", pos_label=1, zero_division=0)
    rec = recall_score(y_val, y_pred, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(y_val, y_pred, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    report = classification_report(y_val, y_pred, labels=[0, 1], target_names=["Human(0)", "AI(1)"], zero_division=0)

    print(f"    train_time:  {train_time:.2f} s")
    print(f"    predict_time: {predict_time:.2f} s")
    print(f"    accuracy:   {acc:.6f}")
    print(f"    precision:  {prec:.6f}")
    print(f"    recall:     {rec:.6f}")
    print(f"    f1:         {f1:.6f}")
    print(f"    confusion_matrix:\n{cm}")
    print(f"\n{classification_report(y_val, y_pred, labels=[0, 1], target_names=['Human(0)','AI(1)'], zero_division=0)}")

    return {
        "model_name": model_name,
        "feature_type": feature_type,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "train_time_sec": train_time,
        "predict_time_sec": predict_time,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# 5. 绘图
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, model_name, save_path):
    """绘制混淆矩阵并保存（中文标注，300 dpi）。"""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.set_label("样本数量", fontsize=13)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["人工撰写(0)", "AI生成(1)"],
        yticklabels=["人工撰写(0)", "AI生成(1)"],
        ylabel="真实标签",
        xlabel="预测标签",
        title=f"混淆矩阵 — {model_name}",
    )
    ax.tick_params(labelsize=13)
    ax.set_ylabel("真实标签", fontsize=14)
    ax.set_xlabel("预测标签", fontsize=14)
    ax.set_title(f"混淆矩阵 — {model_name}", fontsize=15, fontweight="bold")
    # 在格子上标注数字
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=16, fontweight="bold",
            )
    fig.tight_layout(pad=2.0)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ 混淆矩阵已保存: {save_path}")


def plot_bar_comparison(df_metrics, metric_col, title, ylabel, save_path):
    """绘制模型指标对比柱状图（中文标注，300 dpi）。"""
    # 按 metric 降序排列
    df_sorted = df_metrics.sort_values(metric_col, ascending=False)
    labels = [f"{r['model_name']}\n({r['feature_type']})" for _, r in df_sorted.iterrows()]
    values = df_sorted[metric_col].values

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.Blues(np.linspace(0.35, 0.90, len(values)))
    bars = ax.bar(range(len(values)), values, color=colors, edgecolor="gray", linewidth=0.6)

    # 在柱子上标注数值
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.15)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout(pad=2.0)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ 柱状图已保存: {save_path}")


# ---------------------------------------------------------------------------
# 6. 生成报告
# ---------------------------------------------------------------------------

def generate_report(df_metrics, best_row, X_train, y_train, X_val, y_val):
    """生成完整的文本报告。"""
    report_path = OUTPUT_DIR / "exp8_step2_baseline_report.txt"

    # 标签分布统计
    train_unique, train_counts = np.unique(y_train, return_counts=True)
    val_unique, val_counts = np.unique(y_val, return_counts=True)

    lines = []
    lines.append("=" * 70)
    lines.append("实验8 第二阶段：TF-IDF + 传统机器学习 Baseline 报告")
    lines.append("=" * 70)

    # 数据划分信息
    lines.append("")
    lines.append("-" * 50)
    lines.append("一、数据划分信息")
    lines.append("-" * 50)
    lines.append(f"随机种子: {RANDOM_STATE}")
    lines.append(f"划分比例: 80% 训练 / 20% 验证 (stratified)")
    lines.append(f"训练子集 shape: X_train={X_train.shape}")
    lines.append(f"验证子集 shape: X_val={X_val.shape}")
    lines.append("训练子集标签分布:")
    for lbl, cnt in zip(train_unique, train_counts):
        lines.append(f"  标签 {lbl}: {cnt} 条  ({cnt / len(y_train) * 100:.2f}%)")
    lines.append("验证子集标签分布:")
    for lbl, cnt in zip(val_unique, val_counts):
        lines.append(f"  标签 {lbl}: {cnt} 条  ({cnt / len(y_val) * 100:.2f}%)")

    # 模型参数设置
    lines.append("")
    lines.append("-" * 50)
    lines.append("二、模型参数设置")
    lines.append("-" * 50)
    lines.append("")
    lines.append("word-level TF-IDF 参数:")
    lines.append("  analyzer=word, ngram_range=(1,2), max_features=100000")
    lines.append("  min_df=2, max_df=0.95, sublinear_tf=True, lowercase=True")
    lines.append("")
    lines.append("char-level TF-IDF 参数:")
    lines.append("  analyzer=char_wb, ngram_range=(3,5), max_features=120000")
    lines.append("  min_df=2, sublinear_tf=True, lowercase=True")
    lines.append("")
    lines.append("各模型超参数:")
    lines.append("  DummyClassifier: strategy=most_frequent")
    lines.append("  MultinomialNB: 默认参数")
    lines.append("  LogisticRegression: max_iter=2000")
    lines.append("  LinearSVC: max_iter=5000")
    lines.append("  SGDClassifier: loss=hinge")

    # 各模型评价结果
    lines.append("")
    lines.append("-" * 50)
    lines.append("三、各模型评价结果")
    lines.append("-" * 50)

    for _, row in df_metrics.iterrows():
        lines.append(f"\n  [{row['model_name']} | feature={row['feature_type']}]")
        lines.append(f"    accuracy:       {row['accuracy']:.6f}")
        lines.append(f"    precision:      {row['precision']:.6f}")
        lines.append(f"    recall:         {row['recall']:.6f}")
        lines.append(f"    f1-score:       {row['f1']:.6f}")
        lines.append(f"    train_time_sec:  {row['train_time_sec']:.2f}")
        lines.append(f"    predict_time_sec: {row['predict_time_sec']:.2f}")

    # Confusion matrix & classification_report
    lines.append("")
    lines.append("-" * 50)
    lines.append("四、混淆矩阵与分类报告")
    lines.append("-" * 50)

    for _, row in df_metrics.iterrows():
        lines.append(f"\n  [{row['model_name']} | feature={row['feature_type']}]")
        cm = row["confusion_matrix"]
        lines.append(f"  confusion_matrix:")
        lines.append(f"    [[{cm[0][0]}, {cm[0][1]}],")
        lines.append(f"     [{cm[1][0]}, {cm[1][1]}]]")
        lines.append(f"\n  classification_report:")
        for report_line in row["classification_report"].strip().split("\n"):
            lines.append(f"    {report_line}")

    # 最优模型
    lines.append("")
    lines.append("-" * 50)
    lines.append("五、最优模型")
    lines.append("-" * 50)
    lines.append(f"模型名称: {best_row['model_name']}")
    lines.append(f"特征类型: {best_row['feature_type']}")
    lines.append(f"accuracy:  {best_row['accuracy']:.6f}")
    lines.append(f"precision: {best_row['precision']:.6f}")
    lines.append(f"recall:    {best_row['recall']:.6f}")
    lines.append(f"f1-score:  {best_row['f1']:.6f}")

    # 六、分析
    lines.append("")
    lines.append("-" * 50)
    lines.append("六、分析总结")
    lines.append("-" * 50)

    word_models = df_metrics[df_metrics["feature_type"] == "word"]
    char_models = df_metrics[df_metrics["feature_type"] == "char"]
    if len(word_models) > 0 and len(char_models) > 0:
        word_best_f1 = word_models["f1"].max()
        char_best_f1 = char_models["f1"].max()
        if word_best_f1 > char_best_f1:
            lines.append(f"word-level TF-IDF 最佳 f1={word_best_f1:.4f} > char-level TF-IDF 最佳 f1={char_best_f1:.4f}")
            lines.append("word-level 特征在当前数据集上表现更优。")
        elif char_best_f1 > word_best_f1:
            lines.append(f"char-level TF-IDF 最佳 f1={char_best_f1:.4f} > word-level TF-IDF 最佳 f1={word_best_f1:.4f}")
            lines.append("char-level 特征在当前数据集上表现更优，说明写作风格特征（拼写、标点、词形）比主题词更具判别力。")
        else:
            lines.append(f"word-level 和 char-level TF-IDF 最佳 f1 均为 {word_best_f1:.4f}，性能相当。")

    lines.append(f"\n综上所述，最优模型 {best_row['model_name']}（{best_row['feature_type']} 特征）在验证集上 f1 达到 {best_row['f1']:.4f}。")

    lines.append("")
    lines.append("=" * 70)
    lines.append("报告结束")
    lines.append("=" * 70)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  ✓ 综合报告已保存: {report_path}")


def save_best_model_info(best_row):
    """保存最优模型信息。"""
    best_info_path = OUTPUT_DIR / "best_model_info.txt"
    lines = [
        "=" * 50,
        "最优模型信息",
        "=" * 50,
        f"模型名称: {best_row['model_name']}",
        f"特征类型: {best_row['feature_type']}",
        f"accuracy:  {best_row['accuracy']:.6f}",
        f"precision: {best_row['precision']:.6f}",
        f"recall:    {best_row['recall']:.6f}",
        f"f1-score:  {best_row['f1']:.6f}",
        "",
        "建议:",
    ]
    if best_row["f1"] >= 0.90:
        lines.append("  该模型在验证集上表现优良（f1 >= 0.90），")
        lines.append("  推荐用于下一阶段全量训练并生成 pred.txt。")
    elif best_row["f1"] >= 0.80:
        lines.append("  该模型在验证集上表现良好（f1 >= 0.80），")
        lines.append("  建议下一阶段先进行超参数调优，再用于全量训练。")
    else:
        lines.append("  该模型在验证集上表现一般（f1 < 0.80），")
        lines.append("  强烈建议下一阶段进行超参数调优并尝试深度学习模型。")

    lines.append("")
    lines.append("=" * 50)

    with open(best_info_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ 最优模型信息已保存: {best_info_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("实验8 第二阶段：TF-IDF + 传统机器学习 Baseline")
    print("=" * 70)

    # ---- 数据读取 ----
    df_train, df_test = load_and_clean_data()

    # ---- 数据划分 ----
    X_train, X_val, y_train, y_val = split_train_val(df_train)

    # ---- 构建模型 ----
    models = build_models()
    print(f"\n共构建 {len(models)} 个模型")

    # ---- 训练与评价 ----
    print("\n" + "=" * 70)
    print("[3] 训练与评价")
    print("=" * 70)

    results = []
    for model_name, feature_type, pipeline in models:
        result = evaluate_model(model_name, feature_type, pipeline, X_train, y_train, X_val, y_val)
        if result is not None:
            results.append(result)

    # ---- 构建 metrics DataFrame ----
    df_metrics = pd.DataFrame(results)
    # 按 f1 降序排列
    df_metrics = df_metrics.sort_values("f1", ascending=False).reset_index(drop=True)

    # 保存 metrics.csv
    csv_path = OUTPUT_DIR / "metrics.csv"
    csv_cols = ["model_name", "feature_type", "accuracy", "precision", "recall", "f1", "train_time_sec", "predict_time_sec"]
    df_metrics[csv_cols].to_csv(csv_path, index=False)
    print(f"\n  ✓ metrics 已保存: {csv_path}")

    # ---- 最优模型 ----
    best_row = df_metrics.iloc[0]
    print(f"\n{'=' * 70}")
    print(f"[4] 最优模型: {best_row['model_name']} ({best_row['feature_type']})")
    print(f"    f1={best_row['f1']:.6f}  accuracy={best_row['accuracy']:.6f}")

    # ---- 保存图表 ----
    print("\n" + "=" * 70)
    print("[5] 保存图表")
    print("=" * 70)

    # 最优模型混淆矩阵
    plot_confusion_matrix(
        best_row["confusion_matrix"],
        f"{best_row['model_name']} ({best_row['feature_type']})",
        OUTPUT_DIR / "confusion_matrix_best.png",
    )

    # accuracy 对比
    plot_bar_comparison(
        df_metrics, "accuracy",
        "各模型准确率对比（验证集）",
        "准确率（Accuracy）",
        OUTPUT_DIR / "accuracy_comparison.png",
    )

    # f1 对比
    plot_bar_comparison(
        df_metrics, "f1",
        "各模型F1分数对比（验证集）",
        "F1分数",
        OUTPUT_DIR / "f1_comparison.png",
    )

    # ---- 生成报告 ----
    print("\n" + "=" * 70)
    print("[6] 生成报告")
    print("=" * 70)
    generate_report(df_metrics, best_row, X_train, y_train, X_val, y_val)
    save_best_model_info(best_row)

    # ---- 完成 ----
    print("\n" + "=" * 70)
    print("第二阶段完成！所有结果已保存到:")
    print(f"  {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
