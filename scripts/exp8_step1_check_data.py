#!/usr/bin/env python3
"""
实验8：文本AI检测二分类任务 —— 第一阶段：数据检查
====================================================
功能：
  1. 读取训练集和测试集 parquet 文件
  2. 检查数据结构（shape、列名、前5行）
  3. 检查缺失值与空文本
  4. 检查训练集标签分布
  5. 统计文本长度
  6. 保存检查报告到 outputs/exp8_data_check_report.txt

注意：
  - 本脚本只做数据检查，不训练模型，不生成 pred.txt，不修改原始数据。
"""

import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def check_package_availability():
    """检查必要的依赖是否可用，给出清晰的错误提示。"""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print(
            "错误：缺少 pyarrow 包。\n"
            "请运行: pip install pyarrow  或  conda install pyarrow"
        )
        sys.exit(1)
    try:
        import pandas  # noqa: F401
    except ImportError:
        print(
            "错误：缺少 pandas 包。\n"
            "请运行: pip install pandas  或  conda install pandas"
        )
        sys.exit(1)


def read_parquet_safe(path: Path, name: str) -> pd.DataFrame:
    """安全读取 parquet 文件，失败时给出清晰错误信息。"""
    if not path.exists():
        print(f"错误：{name} 文件不存在: {path}")
        sys.exit(1)
    if not path.is_file():
        print(f"错误：路径存在但不是文件: {path}")
        sys.exit(1)
    try:
        df = pd.read_parquet(path)
        print(f"✓ 成功读入 {name}: {path}  (shape={df.shape})")
        return df
    except Exception as e:
        print(f"错误：读取 {name} 失败: {e}")
        sys.exit(1)


def identify_columns(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """识别文本列和标签列。

    默认规则：
      - 训练集第一列 = 文本列，第二列 = 标签列
      - 测试集第一列 = 文本列
    """
    text_col = df_train.columns[0]
    label_col = df_train.columns[1] if len(df_train.columns) >= 2 else None
    test_text_col = df_test.columns[0]
    return text_col, label_col, test_text_col


def describe_series(series: pd.Series) -> dict:
    """返回一个数值序列的描述性统计字典。"""
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "25%": float(series.quantile(0.25)),
        "50%": float(series.quantile(0.50)),
        "75%": float(series.quantile(0.75)),
        "max": float(series.max()),
    }


def format_dict_table(d: dict, title: str = "") -> list[str]:
    """将字典格式化成对齐的文本表格行列表。"""
    lines = []
    if title:
        lines.append(f"\n{title}")
    for k, v in d.items():
        if isinstance(v, float):
            lines.append(f"  {k:>8s}: {v:,.6f}")
        else:
            lines.append(f"  {k:>8s}: {v}")
    return lines


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    # ---- 0. 路径定义 ----
    base_dir = Path(__file__).resolve().parent.parent  # 项目根目录
    train_path = base_dir / "ai_generated_train.parquet"
    test_path = base_dir / "ai_generated_test.parquet"
    report_path = base_dir / "outputs" / "exp8_data_check_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("实验8 第一阶段：数据检查")
    print("=" * 70)

    # ---- 1. 依赖检查 ----
    check_package_availability()

    # ---- 2. 读取数据 ----
    print("\n[1] 读取数据")
    print("-" * 40)
    df_train = read_parquet_safe(train_path, "训练集")
    df_test = read_parquet_safe(test_path, "测试集")

    # ---- 3. 识别列名 ----
    print("\n[2] 识别列名")
    print("-" * 40)
    text_col, label_col, test_text_col = identify_columns(df_train, df_test)
    print(f"  训练集文本列: {text_col}")
    print(f"  训练集标签列: {label_col}")
    print(f"  测试集文本列: {test_text_col}")

    # ---- 4. 检查数据结构 ----
    print("\n[3] 数据结构")
    print("-" * 40)
    print(f"  训练集 shape: {df_train.shape}")
    print(f"  测试集 shape: {df_test.shape}")
    print(f"  训练集列名: {list(df_train.columns)}")
    print(f"  测试集列名: {list(df_test.columns)}")
    print(f"\n  训练集前5行:")
    print(df_train.head(5).to_string())
    print(f"\n  测试集前5行:")
    print(df_test.head(5).to_string())

    print(f"\n  训练集数据类型:")
    print(df_train.dtypes.to_string())
    print(f"\n  测试集数据类型:")
    print(df_test.dtypes.to_string())

    # ---- 5. 缺失值检查 ----
    print("\n[4] 缺失值检查")
    print("-" * 40)

    print("  训练集每列缺失值数量:")
    train_missing = df_train.isnull().sum()
    for col in df_train.columns:
        print(f"    {col}: {train_missing[col]}")

    print("  测试集每列缺失值数量:")
    test_missing = df_test.isnull().sum()
    for col in df_test.columns:
        print(f"    {col}: {test_missing[col]}")

    # 文本列空字符串检查
    train_empty_str = (df_train[text_col].astype(str).str.len() == 0).sum()
    train_blank_str = (df_train[text_col].astype(str).str.strip().str.len() == 0).sum()
    test_empty_str = (df_test[test_text_col].astype(str).str.len() == 0).sum()
    test_blank_str = (df_test[test_text_col].astype(str).str.strip().str.len() == 0).sum()

    print(f"\n  训练集文本列空字符串数量: {train_empty_str}")
    print(f"  训练集文本列仅空白字符数量: {train_blank_str}")
    print(f"  测试集文本列空字符串数量: {test_empty_str}")
    print(f"  测试集文本列仅空白字符数量: {test_blank_str}")

    # ---- 6. 标签分布检查（仅训练集） ----
    print("\n[5] 训练集标签分布")
    print("-" * 40)

    label_counts = df_train[label_col].value_counts().sort_index()
    total = len(df_train)
    print(f"  标签类别及数量:")
    for lbl, cnt in label_counts.items():
        print(f"    标签 {lbl}: {cnt} 条  ({cnt / total * 100:.2f}%)")

    label_ratios = df_train[label_col].value_counts(normalize=True).sort_index()
    min_ratio = label_ratios.min()
    is_imbalanced = min_ratio < 0.30

    print(f"\n  少数类比例: {min_ratio:.6f}")
    if is_imbalanced:
        print("  → 判断: 类别明显不均衡（少数类比例 < 0.30）")
    else:
        print("  → 判断: 类别分布基本可接受")

    # ---- 7. 文本长度统计 ----
    print("\n[6] 文本长度统计")
    print("-" * 40)

    train_lengths = df_train[text_col].astype(str).apply(len)
    test_lengths = df_test[test_text_col].astype(str).apply(len)

    train_stats = describe_series(train_lengths)
    test_stats = describe_series(test_lengths)

    print("  训练集文本长度分布:")
    for k, v in train_stats.items():
        print(f"    {k:>8s}: {v:,.6f}" if isinstance(v, float)
              else f"    {k:>8s}: {v}")

    print("\n  测试集文本长度分布:")
    for k, v in test_stats.items():
        print(f"    {k:>8s}: {v:,.6f}" if isinstance(v, float)
              else f"    {k:>8s}: {v}")

    # 极端长度统计
    train_short = (train_lengths < 10).sum()
    train_long = (train_lengths > 5000).sum()
    test_short = (test_lengths < 10).sum()
    test_long = (test_lengths > 5000).sum()

    print(f"\n  训练集文本长度 < 10 的样本数: {train_short}")
    print(f"  训练集文本长度 > 5000 的样本数: {train_long}")
    print(f"  测试集文本长度 < 10 的样本数: {test_short}")
    print(f"  测试集文本长度 > 5000 的样本数: {test_long}")

    # 最长/最短前5
    train_top5_longest = train_lengths.nlargest(5)
    train_top5_shortest = train_lengths.nsmallest(5)
    test_top5_longest = test_lengths.nlargest(5)
    test_top5_shortest = test_lengths.nsmallest(5)

    print(f"\n  训练集文本长度最大的前5个样本:")
    for idx, val in train_top5_longest.items():
        print(f"    索引 {idx}: 长度 {val}")

    print(f"\n  训练集文本长度最小的前5个样本:")
    for idx, val in train_top5_shortest.items():
        print(f"    索引 {idx}: 长度 {val}")

    print(f"\n  测试集文本长度最大的前5个样本:")
    for idx, val in test_top5_longest.items():
        print(f"    索引 {idx}: 长度 {val}")

    print(f"\n  测试集文本长度最小的前5个样本:")
    for idx, val in test_top5_shortest.items():
        print(f"    索引 {idx}: 长度 {val}")

    # ---- 8. 保存报告 ----
    print(f"\n[7] 保存报告 -> {report_path}")
    print("-" * 40)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("实验8：文本AI检测二分类任务 —— 第一阶段 数据检查报告\n")
        f.write("=" * 70 + "\n")

        # 3. 数据结构
        f.write("\n" + "-" * 50 + "\n")
        f.write("一、数据结构\n")
        f.write("-" * 50 + "\n")
        f.write(f"训练集 shape: {df_train.shape}\n")
        f.write(f"测试集 shape: {df_test.shape}\n")
        f.write(f"训练集列名: {list(df_train.columns)}\n")
        f.write(f"测试集列名: {list(df_test.columns)}\n")
        f.write(f"训练集文本列: '{text_col}'\n")
        f.write(f"训练集标签列: '{label_col}'\n")
        f.write(f"测试集文本列: '{test_text_col}'\n")
        f.write(f"\n训练集数据类型:\n{df_train.dtypes.to_string()}\n")
        f.write(f"\n测试集数据类型:\n{df_test.dtypes.to_string()}\n")
        f.write(f"\n训练集前5行:\n{df_train.head(5).to_string()}\n")
        f.write(f"\n测试集前5行:\n{df_test.head(5).to_string()}\n")

        # 4. 缺失值
        f.write("\n" + "-" * 50 + "\n")
        f.write("二、缺失值检查\n")
        f.write("-" * 50 + "\n")
        f.write("训练集每列缺失值数量:\n")
        for col in df_train.columns:
            f.write(f"  {col}: {train_missing[col]}\n")
        f.write("测试集每列缺失值数量:\n")
        for col in df_test.columns:
            f.write(f"  {col}: {test_missing[col]}\n")
        f.write(f"\n训练集文本列空字符串数量: {train_empty_str}\n")
        f.write(f"训练集文本列仅空白字符数量: {train_blank_str}\n")
        f.write(f"测试集文本列空字符串数量: {test_empty_str}\n")
        f.write(f"测试集文本列仅空白字符数量: {test_blank_str}\n")

        # 5. 标签分布
        f.write("\n" + "-" * 50 + "\n")
        f.write("三、训练集标签分布\n")
        f.write("-" * 50 + "\n")
        f.write("标签类别及数量:\n")
        for lbl, cnt in label_counts.items():
            f.write(f"  标签 {lbl}: {cnt} 条  ({cnt / total * 100:.2f}%)\n")
        f.write(f"\n少数类比例: {min_ratio:.6f}\n")
        if is_imbalanced:
            f.write("判断: 类别明显不均衡（少数类比例 < 0.30）\n")
        else:
            f.write("判断: 类别分布基本可接受\n")

        # 6. 文本长度
        f.write("\n" + "-" * 50 + "\n")
        f.write("四、文本长度统计\n")
        f.write("-" * 50 + "\n")

        f.write("\n训练集文本长度分布:\n")
        for line in format_dict_table(train_stats, ""):
            f.write(line + "\n")

        f.write("\n测试集文本长度分布:\n")
        for line in format_dict_table(test_stats, ""):
            f.write(line + "\n")

        f.write(f"\n训练集文本长度 < 10 的样本数: {train_short}\n")
        f.write(f"训练集文本长度 > 5000 的样本数: {train_long}\n")
        f.write(f"测试集文本长度 < 10 的样本数: {test_short}\n")
        f.write(f"测试集文本长度 > 5000 的样本数: {test_long}\n")

        f.write(f"\n训练集文本长度最大的前5个样本:\n")
        for idx, val in train_top5_longest.items():
            f.write(f"  索引 {idx}: 长度 {val}\n")

        f.write(f"\n训练集文本长度最小的前5个样本:\n")
        for idx, val in train_top5_shortest.items():
            f.write(f"  索引 {idx}: 长度 {val}\n")

        f.write(f"\n测试集文本长度最大的前5个样本:\n")
        for idx, val in test_top5_longest.items():
            f.write(f"  索引 {idx}: 长度 {val}\n")

        f.write(f"\n测试集文本长度最小的前5个样本:\n")
        for idx, val in test_top5_shortest.items():
            f.write(f"  索引 {idx}: 长度 {val}\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("报告结束\n")
        f.write("=" * 70 + "\n")

    print("  ✓ 报告已保存")

    # ---- 9. 完成 ----
    print("\n" + "=" * 70)
    print("数据检查完成。未修改任何原始数据文件。")
    print("=" * 70)


if __name__ == "__main__":
    main()
