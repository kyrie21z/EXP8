# 实验8：文本AI检测二分类 — 最终提交

## 任务说明

将输入文本分类为人工撰写（0）或 AI 生成（1）。

- **标签**: 0 = 人工撰写, 1 = AI生成
- **训练集**: `ai_generated_train.parquet` (30,000 条, 列: `text`, `generated`)
- **测试集**: `ai_generated_test.parquet` (20,000 条, 列: `text`)
- **评估指标**: Accuracy

## 最终模型: LSVC-Cfg9

| 组件 | 配置 |
|------|------|
| 特征提取 | TF-IDF word ngram(1,3), max_features=200K, sublinear_tf |
| 分类器 | LinearSVC(C=2.0) |
| 5折 CV 准确率 | 0.998233 ± 0.000291 |
| 5折 pairwise 一致率 | 99.71% |

模型选择理由: 相比 Desklib 深度学习方案 (5折 pairwise 43.3%, 83.3% 边界样本), LSVC-Cfg9 极度稳定 (99.4% 强一致), 且准确率仅差 0.15 个百分点但可靠性远胜。

## 文件说明

| 文件 | 用途 |
|------|------|
| `train_lsvc_cfg9.py` | 训练 LSVC-Cfg9 模型 |
| `predict_lsvc_cfg9.py` | 对测试集推理, 输出 pred.txt |
| `evaluate_lsvc_cv.py` | 5折交叉验证 (实验复现用) |
| `models/lsvc_cfg9_pipeline.joblib` | 预训练模型 (可直接推理) |
| `config.yaml` | 模型配置 |
| `requirements.txt` | Python 依赖 |

## 环境安装

```bash
pip install -r requirements.txt
```

## 训练

```bash
python train_lsvc_cfg9.py \
    --train_path ai_generated_train.parquet \
    --model_path models/lsvc_cfg9_pipeline.joblib
```

## 推理

```bash
python predict_lsvc_cfg9.py \
    --test_path ai_generated_test.parquet \
    --model_path models/lsvc_cfg9_pipeline.joblib \
    --output_path pred.txt
```

## pred.txt 格式

- 每行一个预测标签 (0 或 1)
- 无表头
- 第 i 行对应测试集第 i 行
- 行数 = 测试集样本数 (20,000)

## 交叉验证 (可选)

```bash
python evaluate_lsvc_cv.py \
    --train_path ai_generated_train.parquet \
    --output_csv cv_results.csv
```
