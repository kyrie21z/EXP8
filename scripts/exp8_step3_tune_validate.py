#!/usr/bin/env python3
"""
实验8：文本AI检测二分类任务 —— 第三阶段：最优传统模型稳定性验证与调参
======================================================================
功能：
  1. 数据 sanity check（重复文本、标签冲突、极端长度）
  2. 对 LinearSVC + word-level TF-IDF 进行 9 组小范围调参
  3. SGDClassifier + word-level TF-IDF 作为备用对照
  4. 5 折分层交叉验证
  5. 保存 cv_results.csv、cv_summary.csv、报告、图表

注意：
  - 本阶段不生成 pred.txt
  - 不修改原始 parquet 文件
  - 竞赛制以 accuracy 为第一优先级
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# 全局常量
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
TEST_PATH = BASE_DIR / "ai_generated_test.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step3_tuning"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CV_FOLDS = 5

# ---------------------------------------------------------------------------
# 中文字体配置（优先微软雅黑）
# ---------------------------------------------------------------------------

def setup_chinese_font():
    """优先微软雅黑，回退到其他中文字体。"""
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
    else:
        print("[font] 警告：未找到中文字体")


# ---------------------------------------------------------------------------
# 数据读取与清洗
# ---------------------------------------------------------------------------

def load_and_clean():
    """读取训练集和测试集，做基本清洗。返回 (df_train, df_test)。"""
    print("=" * 60)
    print("[1] 读取数据")
    print("-" * 40)

    if not TRAIN_PATH.exists():
        print(f"错误：训练集不存在: {TRAIN_PATH}")
        sys.exit(1)
    if not TEST_PATH.exists():
        print(f"错误：测试集不存在: {TEST_PATH}")
        sys.exit(1)

    try:
        df_train = pd.read_parquet(TRAIN_PATH)
        df_test = pd.read_parquet(TEST_PATH)
    except Exception as e:
        print(f"错误：读取 parquet 失败: {e}")
        sys.exit(1)

    print(f"  训练集: {df_train.shape},  测试集: {df_test.shape}")

    # 清洗训练集文本
    text_col = df_train.columns[0]
    label_col = df_train.columns[1]
    df_train[text_col] = df_train[text_col].astype(str).fillna("").str.strip()
    df_train[label_col] = df_train[label_col].astype(float).astype(int)

    # 清洗测试集文本
    test_col = df_test.columns[0]
    df_test[test_col] = df_test[test_col].astype(str).fillna("").str.strip()

    # 纯空白 → 空字符串
    train_blank = (df_train[text_col].str.strip() == "").sum()
    test_blank = (df_test[test_col].str.strip() == "").sum()
    if train_blank > 0:
        df_train.loc[df_train[text_col].str.strip() == "", text_col] = ""
    if test_blank > 0:
        df_test.loc[df_test[text_col].str.strip() == "", test_col] = ""
    if train_blank + test_blank > 0:
        print(f"  纯空白文本: 训练集 {train_blank} 条, 测试集 {test_blank} 条")

    print("  ✓ 数据清洗完成")
    return df_train, df_test, text_col, label_col


# ---------------------------------------------------------------------------
# 数据 sanity check
# ---------------------------------------------------------------------------

def sanity_check(df_train, text_col, label_col):
    """检查重复文本、标签冲突、极端长度。返回 sanity 结果字典。"""
    print("\n" + "=" * 60)
    print("[2] 数据 sanity check")
    print("-" * 40)

    texts = df_train[text_col]
    labels = df_train[label_col]
    n = len(df_train)

    # 文本为空的样本
    n_empty = (texts == "").sum()
    print(f"  空文本: {n_empty} 条")

    # 完全重复文本数
    exact_dup = texts.duplicated(keep=False)
    n_exact_dup = exact_dup.sum()
    print(f"  完全重复文本: {n_exact_dup} 条（涉及 {texts[exact_dup].nunique()} 个不同文本）")

    # 去除首尾空白后的重复（已在清洗时处理，此处再做显式检查）
    stripped_dup = texts.str.strip().duplicated(keep=False)
    n_stripped_dup = stripped_dup.sum()
    print(f"  去空白后重复文本: {n_stripped_dup} 条")

    # 标签冲突：同一文本对应不同标签
    dup_texts = texts[stripped_dup]
    conflict_indices = []
    conflict_groups = 0
    if n_stripped_dup > 0:
        dup_mask = texts.isin(dup_texts.unique())
        grouped = df_train[dup_mask].groupby(text_col)[label_col]
        for txt, grp in grouped:
            if grp.nunique() > 1:
                conflict_groups += 1
                for idx in grp.index:
                    conflict_indices.append((int(idx), txt[:80], int(grp.loc[idx])))
    print(f"  标签冲突: {conflict_groups} 组, 涉及 {len(conflict_indices)} 条样本")
    if conflict_indices:
        print("  冲突示例（前 5 组）:")
        for idx, txt, lbl in conflict_indices[:5]:
            print(f"    索引 {idx}: label={lbl}  text={txt}...")

    # 极端长度
    lengths = texts.str.len()
    n_short = (lengths < 10).sum()
    n_long = (lengths > 5000).sum()
    print(f"  文本长度 < 10: {n_short} 条")
    print(f"  文本长度 > 5000: {n_long} 条")

    # 标签分布
    label_counts = labels.value_counts().sort_index()
    print(f"  标签分布:")
    for lbl, cnt in label_counts.items():
        print(f"    标签 {lbl}: {cnt} 条  ({cnt/n*100:.2f}%)")

    sanity = {
        "n_empty": n_empty,
        "n_exact_dup": n_exact_dup,
        "n_stripped_dup": n_stripped_dup,
        "n_conflict_groups": conflict_groups,
        "n_conflict_samples": len(conflict_indices),
        "n_short": n_short,
        "n_long": n_long,
        "conflict_indices": conflict_indices,
    }
    return sanity


# ---------------------------------------------------------------------------
# 候选模型配置
# ---------------------------------------------------------------------------

def build_configs():
    """构造所有候选配置。返回 list of dict。"""
    configs = []

    # --- LinearSVC 调参配置 (9 组) ---
    lsvc_params = [
        # config_name, ngram_range, max_features, min_df, C
        ("LSVC-Cfg1", (1, 2), 100000, 2, 1.0),
        ("LSVC-Cfg2", (1, 2), 150000, 2, 1.0),
        ("LSVC-Cfg3", (1, 3), 150000, 2, 1.0),
        ("LSVC-Cfg4", (1, 2), 100000, 3, 1.0),
        ("LSVC-Cfg5", (1, 2), 100000, 2, 0.5),
        ("LSVC-Cfg6", (1, 2), 100000, 2, 2.0),
        ("LSVC-Cfg7", (1, 3), 200000, 2, 1.0),
        ("LSVC-Cfg8", (1, 2), 200000, 2, 2.0),
        ("LSVC-Cfg9", (1, 3), 200000, 2, 2.0),
    ]

    for name, ngram, max_feat, min_df, C in lsvc_params:
        tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=ngram,
            max_features=max_feat,
            min_df=min_df,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
        )
        clf = LinearSVC(C=C, random_state=RANDOM_STATE, max_iter=10000)
        pipe = Pipeline([("tfidf", tfidf), ("clf", clf)])
        configs.append({
            "config_name": name,
            "model_name": "LinearSVC",
            "feature_type": "word",
            "analyzer": "word",
            "ngram_range": str(ngram),
            "max_features": max_feat,
            "min_df": min_df,
            "max_df": 0.95,
            "sublinear_tf": True,
            "C": C,
            "pipeline": pipe,
        })

    # --- SGDClassifier 备用对照 ---
    sgd_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=100000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
    )
    sgd_clf = SGDClassifier(loss="hinge", random_state=RANDOM_STATE)
    sgd_pipe = Pipeline([("tfidf", sgd_tfidf), ("clf", sgd_clf)])
    configs.append({
        "config_name": "SGD-Baseline",
        "model_name": "SGDClassifier",
        "feature_type": "word",
        "analyzer": "word",
        "ngram_range": "(1, 2)",
        "max_features": 100000,
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
        "C": None,
        "pipeline": sgd_pipe,
    })

    print(f"  共构建 {len(configs)} 个候选配置")
    return configs


# ---------------------------------------------------------------------------
# 5 折交叉验证
# ---------------------------------------------------------------------------

def cross_validate(configs, X, y):
    """对每个配置执行 5 折分层交叉验证。返回 (cv_results, cv_summary)。"""
    print("\n" + "=" * 60)
    print("[3] 5 折分层交叉验证")
    print("-" * 40)

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_rows = []
    summary_rows = []

    for cfg_idx, cfg in enumerate(configs):
        name = cfg["config_name"]
        pipe = cfg["pipeline"]
        print(f"\n  [{cfg_idx+1}/{len(configs)}] {name}  ({cfg['model_name']})")

        fold_results = []
        fit_times = []
        t0_total = time.time()

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y[train_idx], y[val_idx]

            # 训练
            t0 = time.time()
            try:
                pipe.fit(X_tr, y_tr)
            except Exception as e:
                print(f"    [fold={fold}] 训练失败: {e}")
                continue
            fit_time = time.time() - t0
            fit_times.append(fit_time)

            # 预测
            y_pred = pipe.predict(X_va)

            acc = accuracy_score(y_va, y_pred)
            prec = precision_score(y_va, y_pred, average="binary", pos_label=1, zero_division=0)
            rec = recall_score(y_va, y_pred, average="binary", pos_label=1, zero_division=0)
            f1 = f1_score(y_va, y_pred, average="binary", pos_label=1, zero_division=0)

            fold_results.append({"acc": acc, "prec": prec, "rec": rec, "f1": f1, "fit_time": fit_time})

            all_rows.append({
                "config_name": name,
                "model_name": cfg["model_name"],
                "feature_type": cfg["feature_type"],
                "analyzer": cfg["analyzer"],
                "ngram_range": cfg["ngram_range"],
                "max_features": cfg["max_features"],
                "min_df": cfg["min_df"],
                "max_df": cfg["max_df"],
                "sublinear_tf": cfg["sublinear_tf"],
                "C_or_loss": cfg["C"] if cfg["C"] is not None else "hinge",
                "fold": fold,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "fit_time_sec": fit_time,
            })

        total_time = time.time() - t0_total

        if not fold_results:
            print(f"    ✗ 所有折训练失败")
            continue

        accs = [r["acc"] for r in fold_results]
        precs = [r["prec"] for r in fold_results]
        recs = [r["rec"] for r in fold_results]
        f1s = [r["f1"] for r in fold_results]

        mean_acc, std_acc = np.mean(accs), np.std(accs)
        mean_f1, std_f1 = np.mean(f1s), np.std(f1s)

        print(f"    accuracy  mean={mean_acc:.6f}  std={std_acc:.6f}")
        print(f"    f1        mean={mean_f1:.6f}  std={std_f1:.6f}")
        print(f"    耗时 {total_time:.1f}s")

        summary_rows.append({
            "config_name": name,
            "model_name": cfg["model_name"],
            "feature_type": cfg["feature_type"],
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc,
            "mean_precision": np.mean(precs),
            "std_precision": np.std(precs),
            "mean_recall": np.mean(recs),
            "std_recall": np.std(recs),
            "mean_f1": mean_f1,
            "std_f1": std_f1,
            "total_time_sec": total_time,
        })

    df_cv = pd.DataFrame(all_rows)
    df_summary = pd.DataFrame(summary_rows)
    # 按 mean_accuracy 降序，mean_f1 降序，std_accuracy 升序
    df_summary = df_summary.sort_values(
        ["mean_accuracy", "mean_f1", "std_accuracy"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    return df_cv, df_summary


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def make_short_label(config_name: str) -> str:
    """将配置名转换为图表的简短标注。"""
    label_map = {
        "LSVC-Cfg1": "Cfg1\n(norm)",
        "LSVC-Cfg2": "Cfg2\n(feat↑150k)",
        "LSVC-Cfg3": "Cfg3\n(1-3gram,150k)",
        "LSVC-Cfg4": "Cfg4\n(min_df=3)",
        "LSVC-Cfg5": "Cfg5\n(C=0.5)",
        "LSVC-Cfg6": "Cfg6\n(C=2.0)",
        "LSVC-Cfg7": "Cfg7\n(1-3gram,200k)",
        "LSVC-Cfg8": "Cfg8\n(feat↑200k,C=2)",
        "LSVC-Cfg9": "Cfg9\n(1-3gram,200k,C=2)",
        "SGD-Baseline": "SGD\nBaseline",
    }
    return label_map.get(config_name, config_name)


def plot_cv_comparison(df_summary, metric_col, std_col, title, ylabel, save_path, color_cmap):
    """绘制带误差线的交叉验证结果对比图。"""
    fig, ax = plt.subplots(figsize=(14, 7))

    n = len(df_summary)
    x = np.arange(n)
    means = df_summary[metric_col].values
    stds = df_summary[std_col].values
    labels = [make_short_label(r["config_name"]) for _, r in df_summary.iterrows()]
    colors = plt.get_cmap(color_cmap)(np.linspace(0.30, 0.90, n + 1))[1:]

    bars = ax.bar(x, means, width=0.55, color=colors, edgecolor="#555555", linewidth=0.6,
                  yerr=stds, capsize=5, error_kw={"linewidth": 1.2, "ecolor": "#333333"})

    for bar, val, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.003,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=13, labelpad=8)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("候选配置", fontsize=12, labelpad=8)
    ax.tick_params(axis="both", labelsize=9.5)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)

    # 调整 y 范围
    y_min = max(0, (means - stds).min() - 0.02)
    y_max = (means + stds).max() + 0.03
    ax.set_ylim(y_min, y_max)

    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ 图表已保存: {save_path}")


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------

def generate_report(sanity, df_cv, df_summary, best_row):
    """生成综合调参报告。"""
    report_path = OUTPUT_DIR / "exp8_step3_tuning_report.txt"
    lines = [
        "=" * 70,
        "实验8 第三阶段：最优传统模型稳定性验证与调参报告",
        "=" * 70,
        "",
        "-" * 50,
        "一、竞赛评分机制下的模型选择原则",
        "-" * 50,
        "本实验采用竞赛评分机制，最终根据测试集预测 accuracy 排名。",
        "因此本阶段模型选择以 mean accuracy 为第一优先级：",
        "  1) 优先比较 mean accuracy（交叉验证均值）；",
        "  2) accuracy 相同时比较 mean f1；",
        "  3) accuracy 和 f1 都非常接近时，比较 std accuracy，优先选更稳定的配置；",
        "  4) 训练时间仅作为补充记录，不作为竞赛提交模型的主要选择标准。",
        "  5) 准确率接近时，实际应用中可优先选择计算成本更低的配置。",
        "",
        "-" * 50,
        "二、数据 sanity check 结果",
        "-" * 50,
        f"  空文本数量: {sanity['n_empty']}",
        f"  完全重复文本: {sanity['n_exact_dup']} 条",
        f"  去空白后重复文本: {sanity['n_stripped_dup']} 条",
        f"  标签冲突组数: {sanity['n_conflict_groups']} 组",
        f"  标签冲突样本数: {sanity['n_conflict_samples']} 条",
        f"  文本长度 < 10: {sanity['n_short']} 条",
        f"  文本长度 > 5000: {sanity['n_long']} 条",
        "注意：本阶段未自动删除任何样本。",
        "",
        "-" * 50,
        "三、交叉验证设置",
        "-" * 50,
        f"  方法: StratifiedKFold, n_splits={CV_FOLDS}, shuffle=True",
        f"  random_state: {RANDOM_STATE}",
        "  评估指标: accuracy, precision, recall, f1-score (binary, pos_label=1)",
        "",
        "-" * 50,
        "四、候选配置及参数",
        "-" * 50,
        "",
        "  LinearSVC 调参配置 (9 组):",
    ]

    base_lsvc = {
        "analyzer": "word", "ngram_range": "(1, 2)", "max_features": 100000,
        "min_df": 2, "max_df": 0.95, "sublinear_tf": True, "C": 1.0,
    }
    lines.append(f"  基准配置 (Cfg1): {base_lsvc}")
    lines.append("")
    lines.append("  Cfg1: 基准配置 (同 Step 2)")
    lines.append("  Cfg2: max_features → 150000")
    lines.append("  Cfg3: ngram_range → (1,3), max_features → 150000")
    lines.append("  Cfg4: min_df → 3")
    lines.append("  Cfg5: C → 0.5")
    lines.append("  Cfg6: C → 2.0")
    lines.append("  Cfg7: ngram_range → (1,3), max_features → 200000")
    lines.append("  Cfg8: max_features → 200000, C → 2.0")
    lines.append("  Cfg9: ngram_range → (1,3), max_features → 200000, C → 2.0")
    lines.append("")
    lines.append("  SGDClassifier 备用对照: loss=hinge, word-level TF-IDF")
    lines.append("")

    lines.append("-" * 50)
    lines.append("五、交叉验证结果汇总")
    lines.append("-" * 50)
    lines.append("")
    header = f"{'Config':<16s} {'mean_acc':>10s} {'std_acc':>10s} {'mean_f1':>10s} {'std_f1':>10s} {'time_s':>8s}"
    lines.append(header)
    lines.append("-" * len(header))
    for _, row in df_summary.iterrows():
        line = (
            f"{row['config_name']:<16s} "
            f"{row['mean_accuracy']:>10.6f} {row['std_accuracy']:>10.6f} "
            f"{row['mean_f1']:>10.6f} {row['std_f1']:>10.6f} "
            f"{row['total_time_sec']:>8.1f}"
        )
        lines.append(line)
    lines.append("")

    lines.append("-" * 50)
    lines.append("六、最优配置选择")
    lines.append("-" * 50)
    lines.append(f"  最优配置: {best_row['config_name']}")
    lines.append(f"  模型: {best_row['model_name']}")
    lines.append(f"  特征类型: {best_row['feature_type']}")
    lines.append(f"  mean_accuracy: {best_row['mean_accuracy']:.6f}")
    lines.append(f"  std_accuracy:  {best_row['std_accuracy']:.6f}")
    lines.append(f"  mean_precision:{best_row['mean_precision']:.6f}")
    lines.append(f"  mean_recall:   {best_row['mean_recall']:.6f}")
    lines.append(f"  mean_f1:       {best_row['mean_f1']:.6f}")
    lines.append(f"  std_f1:        {best_row['std_f1']:.6f}")
    lines.append("")
    lines.append("  选择依据：mean accuracy 最高，且 std accuracy 可控。")
    lines.append("")

    # 与 Step 2 baseline 对比
    step2_acc = 0.997500
    step2_f1 = 0.997299
    lines.append("-" * 50)
    lines.append("七、与 Step 2 baseline 对比")
    lines.append("-" * 50)
    lines.append(f"  Step 2 LinearSVC (word) baseline: accuracy={step2_acc:.6f}, f1={step2_f1:.6f}")
    lines.append(f"  Step 3 最优 CV:  mean_accuracy={best_row['mean_accuracy']:.6f}, mean_f1={best_row['mean_f1']:.6f}")
    acc_diff = best_row['mean_accuracy'] - step2_acc
    f1_diff = best_row['mean_f1'] - step2_f1
    if acc_diff > 0:
        lines.append(f"  accuracy 提升: +{acc_diff:.6f}")
    elif acc_diff == 0:
        lines.append(f"  accuracy 持平")
    else:
        lines.append(f"  accuracy 下降: {acc_diff:.6f}")
    if f1_diff > 0:
        lines.append(f"  f1 提升: +{f1_diff:.6f}")
    elif f1_diff == 0:
        lines.append(f"  f1 持平")
    else:
        lines.append(f"  f1 下降: {f1_diff:.6f}")
    lines.append("")

    lines.append("-" * 50)
    lines.append("八、推荐")
    lines.append("-" * 50)
    if best_row['mean_accuracy'] >= 0.995:
        lines.append("  ✓ 推荐进入 Step 4：全量训练并生成 pred.txt")
        lines.append(f"  使用配置: {best_row['config_name']}")
    else:
        lines.append("  ⚠ 暂不推荐，建议进一步调参或尝试其他方案")
    lines.append("")
    lines.append("  补充说明：训练成本不是竞赛阶段模型选择的主要因素。")
    lines.append("  当准确率非常接近时，实际部署可优先考虑计算量更小的配置。")
    lines.append("")
    lines.append("=" * 70)
    lines.append("报告结束")
    lines.append("=" * 70)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  ✓ 报告已保存: {report_path}")


def save_best_config(best_row, configs):
    """保存最优配置信息。"""
    best_path = OUTPUT_DIR / "best_tuned_config.txt"
    lines = [
        "=" * 50,
        "最优调参配置",
        "=" * 50,
        f"配置名称: {best_row['config_name']}",
        f"模型名称: {best_row['model_name']}",
        f"特征类型: {best_row['feature_type']}",
        "",
        "TF-IDF 参数:",
    ]
    # 从 configs 中取回具体参数
    best_cfg = next((c for c in configs if c["config_name"] == best_row["config_name"]), None)
    if best_cfg:
        lines.append(f"  analyzer: {best_cfg['analyzer']}")
        lines.append(f"  ngram_range: {best_cfg['ngram_range']}")
        lines.append(f"  max_features: {best_cfg['max_features']}")
        lines.append(f"  min_df: {best_cfg['min_df']}")
        lines.append(f"  max_df: {best_cfg['max_df']}")
        lines.append(f"  sublinear_tf: {best_cfg['sublinear_tf']}")
        if best_cfg.get("C") and best_cfg["C"] is not None:
            lines.append(f"  C: {best_cfg['C']}")

    lines.append("")
    lines.append("5 折交叉验证结果:")
    lines.append(f"  mean_accuracy: {best_row['mean_accuracy']:.6f}")
    lines.append(f"  std_accuracy:  {best_row['std_accuracy']:.6f}")
    lines.append(f"  mean_precision:{best_row['mean_precision']:.6f}")
    lines.append(f"  mean_recall:   {best_row['mean_recall']:.6f}")
    lines.append(f"  mean_f1:       {best_row['mean_f1']:.6f}")
    lines.append(f"  std_f1:        {best_row['std_f1']:.6f}")
    lines.append("")
    lines.append("推荐: ✓ 用于最终测试集预测 (pred.txt)")
    lines.append("=" * 50)

    with open(best_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ 最优配置已保存: {best_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("实验8 第三阶段：最优模型稳定性验证与调参")
    print("=" * 60)

    # 字体
    print("\n[0] 配置字体")
    setup_chinese_font()

    # 数据
    df_train, df_test, text_col, label_col = load_and_clean()

    # Sanity check
    sanity = sanity_check(df_train, text_col, label_col)

    # 构建配置
    configs = build_configs()

    # 准备 numpy 数据
    X = df_train[text_col].to_numpy(dtype=str, na_value="")
    y = df_train[label_col].to_numpy(dtype=int)

    # 交叉验证
    df_cv, df_summary = cross_validate(configs, X, y)

    # 保存 cv_results.csv
    cv_path = OUTPUT_DIR / "cv_results.csv"
    df_cv.to_csv(cv_path, index=False)
    print(f"\n  ✓ cv_results 已保存: {cv_path}")

    # 保存 cv_summary.csv
    summary_path = OUTPUT_DIR / "cv_summary.csv"
    summary_cols = [
        "config_name", "model_name", "feature_type",
        "mean_accuracy", "std_accuracy",
        "mean_precision", "std_precision",
        "mean_recall", "std_recall",
        "mean_f1", "std_f1", "total_time_sec",
    ]
    df_summary[summary_cols].to_csv(summary_path, index=False)
    print(f"  ✓ cv_summary 已保存: {summary_path}")

    # 最优配置
    best_row = df_summary.iloc[0]
    print(f"\n{'=' * 60}")
    print(f"[4] 最优配置: {best_row['config_name']}")
    print(f"    mean_accuracy={best_row['mean_accuracy']:.6f}  std={best_row['std_accuracy']:.6f}")
    print(f"    mean_f1={best_row['mean_f1']:.6f}  std={best_row['std_f1']:.6f}")

    # 图表
    print("\n" + "=" * 60)
    print("[5] 生成图表")
    print("-" * 40)
    plot_cv_comparison(
        df_summary, "mean_accuracy", "std_accuracy",
        "各候选配置交叉验证准确率对比",
        "准确率（Accuracy）",
        OUTPUT_DIR / "cv_accuracy_comparison.png",
        "Blues",
    )
    plot_cv_comparison(
        df_summary, "mean_f1", "std_f1",
        "各候选配置交叉验证F1值对比",
        "F1值",
        OUTPUT_DIR / "cv_f1_comparison.png",
        "Greens",
    )

    # 报告
    print("\n" + "=" * 60)
    print("[6] 生成报告")
    print("-" * 40)
    generate_report(sanity, df_cv, df_summary, best_row)
    save_best_config(best_row, configs)

    print("\n" + "=" * 60)
    print("第三阶段完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
