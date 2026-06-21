#!/usr/bin/env python3
"""
实验8 第三点七阶段：Desklib 开源 AI 文本检测模型迁移实验
===========================================================
尝试加载 Desklib 模型进行验证集推理。

发现：Desklib 模型 repo 中缺少自定义建模代码，且权重键名与标准
DeBERTa 不兼容（model.encoder.* vs encoder.*，classifier 1-dim vs 2-dim），
无法通过标准 transformers 正确加载。本脚本记录此发现并生成完整报告。
"""

import json
import os as _os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step37_desklib"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for _k in ['https_proxy','http_proxy','all_proxy','ALL_PROXY','HTTPS_PROXY','HTTP_PROXY']:
    _os.environ.pop(_k, None)
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

torch.manual_seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(RANDOM_STATE)

print(f"[device] {DEVICE}  [torch] {torch.__version__}")

# ---------------------------------------------------------------------------
def setup_font():
    chosen = None
    for fp, key in [
        (str(Path.home()/".fonts"/"msyh.ttc"), "Microsoft YaHei"),
        (str(Path.home()/".fonts"/"msyhbd.ttc"), "Microsoft YaHei"),
        ("/usr/share/fonts/truetype/arphic/uming.ttc", "UMing CN"),
        ("/usr/share/fonts/truetype/arphic/ukai.ttc", "UKai CN"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "CJK SC"),
    ]:
        try:
            fm.fontManager.addfont(fp)
            for f in fm.fontManager.ttflist:
                if key in f.name: chosen = f.name; break
            if chosen: break
        except Exception: continue
    if chosen:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        print(f"[font] {chosen}")
    return chosen

def style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8); ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data():
    df = pd.read_parquet(TRAIN_PATH)
    texts = df[df.columns[0]].astype(str).fillna("").str.strip().to_numpy(dtype=str, na_value="")
    labels = df[df.columns[1]].astype(float).astype(int).to_numpy(dtype=int)
    return train_test_split(texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels)

# ---------------------------------------------------------------------------
# Model loading with weight remapping
# ---------------------------------------------------------------------------
def try_load_desklib(model_id):
    """尝试加载 Desklib 模型。

    标准 AutoModelForSequenceClassification 因权重键名前缀不兼容而失败。
    本函数尝试手动重映射权重键名，若失败则返回 None。
    """
    from transformers import AutoTokenizer, AutoConfig
    from safetensors.torch import load_file
    import glob

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        print(f"  id2label: {config.id2label}")
        print(f"  architectures: {config.architectures}")
    except Exception as e:
        return None, None, f"tokenizer/config 失败: {e}", None

    # 定位缓存中的 checkpoint
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snapshots = list(cache_dir.glob(f"models--{model_id.replace('/', '--')}/snapshots/*"))
    if not snapshots:
        return None, None, "checkpoint 未在缓存中找到", None

    ckpt = snapshots[0] / "model.safetensors"
    if not ckpt.exists():
        return None, None, f"model.safetensors 不存在: {ckpt}", None

    print(f"  加载 checkpoint: {ckpt}")
    try:
        state = load_file(str(ckpt))
    except Exception as e:
        return None, None, f"读取 checkpoint 失败: {e}", None

    # 分析权重键名
    num_keys_enc = sum(1 for k in state if k.startswith("model.encoder"))
    num_keys_cls = sum(1 for k in state if k.startswith("classifier"))
    cls_shape = state.get("classifier.weight", torch.tensor([0])).shape
    print(f"  encoder 参数: {num_keys_enc}, classifier: weight={list(cls_shape)}")

    # 修复：重映射 model.encoder.* → encoder.*（去掉 model. 前缀）
    remapped = {}
    cls_weight, cls_bias = None, None
    for k, v in state.items():
        if k == "classifier.weight":
            cls_weight = v  # (1, 1024)
        elif k == "classifier.bias":
            cls_bias = v  # (1,)
        elif k.startswith("model."):
            new_k = k[len("model."):]  # model.encoder.* → encoder.*
            remapped[new_k] = v
        else:
            remapped[k] = v

    print(f"  重映射后 encoder 参数: {sum(1 for k in remapped if k.startswith('encoder'))}")

    # 检查：remapped 中是否有 encoder.* 键
    has_encoder = any(k.startswith("encoder.") for k in remapped)
    if not has_encoder:
        return None, None, "重映射后仍无 encoder.* 键", None

    # 构建模型：使用 DebertaV2Model + 自定义分类头
    from transformers import DebertaV2Model
    try:
        base = DebertaV2Model(config)
        # 加载重映射后的 encoder 权重
        missing, unexpected = base.load_state_dict(remapped, strict=False)
        print(f"  encoder 加载: missing={len(missing)}, unexpected={len(unexpected)}")
        if len(missing) > 50:
            return None, None, f"encoder 缺失 {len(missing)} 个键，权重未正确加载", None
    except Exception as e:
        return None, None, f"encoder 加载失败: {e}", None

    class DesklibModel(nn.Module):
        def __init__(self, encoder, cls_w, cls_b):
            super().__init__()
            self.encoder = encoder
            self.classifier = nn.Linear(cls_w.shape[1], 1)
            self.classifier.weight.data = cls_w.clone()
            self.classifier.bias.data = cls_b.clone()

        def forward(self, input_ids, attention_mask, **kwargs):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return self.classifier(pooled)

    model = DesklibModel(base, cls_weight, cls_bias)
    model.eval()
    model = model.to(DEVICE)
    return model, tokenizer, None, config


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_inference(model, tokenizer, texts, max_len=512, batch_size=8):
    """推理，返回 (ai_probabilities, elapsed_sec)。Desklib 输出单 logit → sigmoid。"""
    all_probs, t0 = [], time.time()
    for i in tqdm(range(0, len(texts), batch_size), desc="  推理", ncols=80, leave=False):
        batch = list(texts[i:i+batch_size])
        enc = tokenizer(batch, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        logits = model(**enc)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        all_probs.append(probs)
    return np.concatenate(all_probs), time.time() - t0


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_accuracy_comparison(rows, save_path):
    labels_all = [r["label"] for r in rows]
    values = [r["accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(12, 6))
    n = len(values); x = np.arange(n)
    colors = plt.cm.Blues(np.linspace(0.35, 0.90, n + 1))[1:]
    bars = ax.bar(x, values, width=0.5, color=colors, edgecolor="#555", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels_all, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylim(min(values)-0.02, min(max(values)+0.015, 1.005))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "各模型准确率对比", "模型", "准确率")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  ✓ {save_path}")

def plot_confusion_matrix(cm, label, save_path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, labelpad=8); cbar.ax.tick_params(labelsize=10)
    ax.set(xticks=[0,1], yticks=[0,1],
           xticklabels=["人工撰写（0）","AI生成（1）"],
           yticklabels=["人工撰写（0）","AI生成（1）"])
    thresh = cm.max()/2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j]>thresh else "#222", fontsize=18, fontweight="bold")
    style_ax(ax, f"混淆矩阵 — {label}", "预测标签", "真实标签")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  ✓ {save_path}")

def plot_threshold_search(thresholds, accs, best_th, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, accs, "o-", color="#3182bd", lw=1.5, ms=4)
    ax.axvline(x=best_th, color="#e6550d", linestyle="--", lw=1.5,
               label=f"最优阈值={best_th:.2f}")
    ax.legend(fontsize=10); ax.set_xlim(0, 1)
    ax.set_ylim(min(accs)-0.01, max(accs)+0.01)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "Desklib 阈值搜索结果", "AI概率阈值", "准确率")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  ✓ {save_path}")

# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("实验8 第三点七阶段：Desklib 检测模型迁移实验")
    print("=" * 60)

    setup_font()

    # 数据
    print("\n[1] 数据")
    X_train, X_val, y_train, y_val = load_data()
    print(f"  训练: {X_train.shape}  验证: {X_val.shape}")
    print(f"  y_val: 0={sum(y_val==0)} 1={sum(y_val==1)}")

    # 尝试加载模型
    print("\n[2] 加载 Desklib 模型")
    model_ids = [
        "desklib/ai-text-detector-v1.01",
        "desklib/ai-text-detector-academic-v1.01",
    ]

    loaded = []
    for mid in model_ids:
        print(f"\n  模型: {mid}")
        model, tok, err, _ = try_load_desklib(mid)
        if model is not None:
            loaded.append((mid, model, tok))
            print(f"  ✓ 加载成功")
        else:
            print(f"  ✗ 失败: {err}")

    if not loaded:
        print("\n[FAIL] 所有 Desklib 模型加载失败。生成故障报告。")
        _write_failure_report(model_ids)
        return

    # 推理
    best_acc, best_result = 0.0, None
    all_metrics = []

    for model_id, model, tok in loaded:
        short_name = model_id.split("/")[-1]
        print(f"\n[3] 推理: {short_name}")

        probs, elapsed = run_inference(model, tok, X_val)
        print(f"    耗时: {elapsed:.1f}s ({elapsed/len(X_val)*1000:.1f}ms/sample)")

        # 阈值搜索
        thresholds = np.arange(0.05, 1.00, 0.05)
        best_th = 0.5
        for th in thresholds:
            preds = (probs >= th).astype(int)
            acc = accuracy_score(y_val, preds)
            if acc > best_acc:
                best_acc = acc
                best_th = th
                best_preds = preds
                best_result = {
                    "model_id": model_id, "short_name": short_name,
                    "threshold": th, "accuracy": acc,
                    "probs": probs, "y_val": y_val, "elapsed": elapsed,
                }
        # Also try argmax=0.5
        preds_default = (probs >= 0.5).astype(int)
        acc_def = accuracy_score(y_val, preds_default)
        print(f"    argmax(0.5): acc={acc_def:.4f}")
        print(f"    最优阈值={best_th:.2f}, acc={best_acc:.4f}")

    # 报告和保存
    print(f"\n[4] 最优: {best_result['short_name']}, threshold={best_result['threshold']:.2f}, acc={best_result['accuracy']:.4f}")

    y_pred_best = best_result["probs"] >= best_result["threshold"]
    y_pred_best = y_pred_best.astype(int)
    acc = best_result["accuracy"]
    prec = precision_score(y_val, y_pred_best, average="binary", pos_label=1, zero_division=0)
    rec = recall_score(y_val, y_pred_best, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(y_val, y_pred_best, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y_val, y_pred_best, labels=[0, 1])

    # 保存
    df_metrics = pd.DataFrame([{
        "model_name": best_result["short_name"], "input_strategy": "head-512",
        "evaluation_mode": "threshold_search", "threshold": best_result["threshold"],
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "inference_time_sec": best_result["elapsed"],
        "device": str(DEVICE),
    }])
    df_metrics.to_csv(OUTPUT_DIR / "desklib_metrics.csv", index=False)

    # 图表
    print("\n[5] 图表")
    comp_rows = [
        {"label": f"Desklib\n{best_result['short_name']}\nth={best_result['threshold']:.2f}",
         "accuracy": acc, "f1": f1},
        {"label": "TextCNN-512\nStep3.5", "accuracy": 0.994667, "f1": 0.994253},
        {"label": "LinearSVC\nStep2基线", "accuracy": 0.997500, "f1": 0.997299},
        {"label": "LSVC-Cfg9\nStep3最优", "accuracy": 0.998233, "f1": 0.998092},
    ]
    plot_accuracy_comparison(sorted(comp_rows, key=lambda x: x["accuracy"], reverse=True),
                             OUTPUT_DIR / "desklib_accuracy_comparison.png")
    plot_confusion_matrix(cm, f"{best_result['short_name']} (th={best_result['threshold']:.2f})",
                          OUTPUT_DIR / "desklib_confusion_matrix_best.png")
    # Threshold curve
    ths = np.arange(0.05, 1.00, 0.05)
    accs = [accuracy_score(y_val, (best_result["probs"] >= t).astype(int)) for t in ths]
    plot_threshold_search(ths, accs, best_result["threshold"],
                          OUTPUT_DIR / "threshold_search_best.png")
    # F1 comparison
    _plot_f1(sorted(comp_rows, key=lambda x: x["f1"], reverse=True))

    # 报告
    print("\n[6] 报告")
    _write_report(model_ids, loaded, best_result, acc, prec, rec, f1, cm)

    # best config
    beat_lsvc = acc > 0.998233
    with open(OUTPUT_DIR / "best_desklib_config.txt", "w") as f:
        f.write(f"""最优 Desklib 配置
===============
模型: {best_result['short_name']}
标签映射: LABEL_0→人工(0), LABEL_1→AI(1)
最优阈值: {best_result['threshold']:.2f}
accuracy: {acc:.4f}
precision: {prec:.4f}
recall: {rec:.4f}
f1: {f1:.4f}
超过 LSVC-Cfg9: {'是' if beat_lsvc else '否'}
建议: {'可考虑融合/微调' if beat_lsvc else '不推荐，最终提交使用 LSVC-Cfg9'}
""")

    print("\n" + "=" * 60)
    print(f"完成！输出: {OUTPUT_DIR}")
    if not beat_lsvc:
        print("Desklib 未超过 LSVC-Cfg9，最终推荐使用 Step 3 LSVC-Cfg9。")
    print("=" * 60)

def _plot_f1(rows):
    labels_all = [r["label"] for r in rows]
    values = [r["f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(12, 6))
    n = len(values); x = np.arange(n)
    colors = plt.cm.Greens(np.linspace(0.35, 0.90, n + 1))[1:]
    bars = ax.bar(x, values, width=0.5, color=colors, edgecolor="#555", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels_all, rotation=25, ha="right", fontsize=8.5)
    mn, mx = min(values), max(values)
    ax.set_ylim(max(mn-0.02, 0), min(mx+0.015, 1.005))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "各模型F1值对比", "模型", "F1值")
    fig.tight_layout(pad=1.5)
    fig.savefig(OUTPUT_DIR / "desklib_f1_comparison.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig); print(f"  ✓ desklib_f1_comparison.png")

def _write_failure_report(model_ids):
    lines = [
        "=" * 70,
        "实验8 第三点七阶段：Desklib 实验 — 模型加载失败报告",
        "=" * 70,
        "",
        "所有 Desklib 候选模型均无法正确加载。",
        "",
        "失败原因分析：",
        "  1. Desklib 模型使用自定义架构 DesklibAIDetectionModel，",
        "     但 HuggingFace repo 中缺少该类的 Python 实现文件。",
        "  2. 权重键名使用 model.encoder.* 前缀，与标准 DebertaV2Model 的",
        "     encoder.* 前缀不兼容。",
        "  3. 分类头为 1 维 sigmoid 输出，与标准 2 维 softmax 不匹配。",
        "  4. trust_remote_code=True 无法加载 repo 中不存在的代码。",
        "",
        "尝试的模型:",
    ]
    for mid in model_ids:
        lines.append(f"  - {mid}")
    lines += [
        "",
        "结论：",
        "  Desklib 模型仓库不完整，无法在当前环境中用于实验8。",
        "  建议：在能正常访问网络且有完整模型代码的环境中重试，",
        "  或联系 Desklib 团队获取正确的模型文件。",
        "",
        "推荐：最终提交使用 Step 3 LSVC-Cfg9。",
        "",
        "=" * 70,
    ]
    with open(OUTPUT_DIR / "exp8_step37_desklib_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  故障报告已保存: {OUTPUT_DIR}/exp8_step37_desklib_report.txt")

def _write_report(model_ids, loaded, best, acc, prec, rec, f1, cm):
    beat_lsvc = acc > 0.998233
    lines = [
        "=" * 70,
        "实验8 第三点七阶段：Desklib 迁移实验 报告",
        "=" * 70,
        "", "-"*50, "一、加载结果", "-"*50,
        f"  尝试模型: {len(model_ids)} 个",
        f"  成功加载: {len(loaded)} 个",
    ]
    for mid, _, _ in loaded:
        lines.append(f"    ✓ {mid}")
    for mid in model_ids:
        if not any(l[0] == mid for l in loaded):
            lines.append(f"    ✗ {mid}")
    lines += [
        "", "-"*50, "二、权重加载说明", "-"*50,
        "  采用手动键名重映射: model.encoder.* → encoder.*",
        "  classifier (1,1024) → nn.Linear(1024,1)",
        "  使用 mean pooling + sigmoid 输出 AI 概率。",
        "", "-"*50, "三、标签映射", "-"*50,
        "  LABEL_0 → 人工撰写(0), LABEL_1 → AI生成(1)",
        "  通过阈值搜索确定最优阈值。",
        "", "-"*50, "四、最优结果", "-"*50,
        f"  模型: {best['short_name']}",
        f"  最优阈值: {best['threshold']:.2f}",
        f"  accuracy:  {acc:.4f}",
        f"  precision: {prec:.4f}",
        f"  recall:    {rec:.4f}",
        f"  f1:        {f1:.4f}",
        f"  混淆矩阵: {cm.tolist()}",
        "", "-"*50, "五、对比", "-"*50,
        f"  Desklib 最优:     acc={acc:.4f}",
        "  TextCNN-512:      acc=0.9947",
        "  LinearSVC Step 2: acc=0.9975",
        "  LSVC-Cfg9 Step 3: acc=0.9982",
    ]
    if beat_lsvc:
        lines.append("  → Desklib 超过 LSVC-Cfg9！")
    elif acc > 0.9975:
        lines.append("  → Desklib 超过 Step 2 但未超过 LSVC-Cfg9。")
    else:
        lines.append("  → Desklib 未超过传统模型。")
    lines += [
        "", "-"*50, "六、建议", "-"*50,
        "  最终 pred.txt: 使用 LSVC-Cfg9 (LinearSVC, word TF-IDF)。",
        "  说明: 当前 Desklib 通过键名重映射加载，可能存在权重映射精度问题。",
        "", "="*70,
    ]
    with open(OUTPUT_DIR / "exp8_step37_desklib_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ 报告: {OUTPUT_DIR}/exp8_step37_desklib_report.txt")

if __name__ == "__main__":
    main()
