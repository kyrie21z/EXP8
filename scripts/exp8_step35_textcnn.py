#!/usr/bin/env python3
"""
实验8 第三点五阶段：TextCNN 深度学习补充实验
=============================================
使用 TextCNN 进行 AI/人类文本二分类，与传统模型对比。
"""

import json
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

# ---------------------------------------------------------------------------
# 全局常量
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step35_textcnn"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_VOCAB = 50000
MIN_FREQ = 2
SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1}

# 随机种子
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print(f"[device] {DEVICE}")
print(f"[torch] {torch.__version__}, CUDA={torch.cuda.is_available()}, "
      f"GPU_count={torch.cuda.device_count()}")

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


def style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def simple_tokenize(text: str) -> list:
    """简单英文分词：小写 + 正则提取单词/数字。"""
    text = text.lower().strip()
    tokens = re.findall(r"[a-z]+|\d+", text)
    return tokens


def build_vocab(texts, max_vocab=MAX_VOCAB, min_freq=MIN_FREQ):
    """仅使用训练集文本构建词表。"""
    counter = Counter()
    for i, txt in enumerate(texts):
        counter.update(simple_tokenize(txt))
        if (i + 1) % 5000 == 0:
            print(f"    词表构建进度: {i+1}/{len(texts)}")
    # 按频率降序
    vocab = {}
    for token, _ in [("<PAD>", None), ("<UNK>", None)]:
        vocab[token] = len(vocab)
    for token, freq in counter.most_common(max_vocab - len(vocab)):
        if freq >= min_freq:
            vocab[token] = len(vocab)
    print(f"    词表大小: {len(vocab)} (max={max_vocab}, min_freq={min_freq})")
    return vocab


def encode_text(text: str, vocab: dict, max_len: int) -> list:
    """将文本编码为 token id 序列，截断/补齐到 max_len。"""
    tokens = simple_tokenize(text)
    ids = [vocab.get(t, 1) for t in tokens]  # <UNK>=1
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids = ids + [0] * (max_len - len(ids))  # <PAD>=0
    return ids


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EssayDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = encode_text(self.texts[idx], self.vocab, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


# ---------------------------------------------------------------------------
# TextCNN Model
# ---------------------------------------------------------------------------

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, filter_sizes=(3, 4, 5),
                 num_filters=128, dropout=0.5, num_classes=2, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embedding_dim, out_channels=num_filters,
                      kernel_size=fs, padding=0)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        x = self.embedding(x)           # (batch, seq_len, emb_dim)
        x = x.permute(0, 2, 1)          # (batch, emb_dim, seq_len)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))         # (batch, num_filters, seq_len - kernel_size + 1)
            p = F.max_pool1d(c, kernel_size=c.size(2)).squeeze(2)  # (batch, num_filters)
            pooled.append(p)
        x = torch.cat(pooled, dim=1)    # (batch, num_filters * len(filter_sizes))
        x = self.dropout(x)
        x = self.fc(x)                  # (batch, num_classes)
        return x


# ---------------------------------------------------------------------------
# Training / Evaluation
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    criterion = nn.CrossEntropyLoss()
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
    loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, average="binary", pos_label=1, zero_division=0)
    rec = recall_score(all_targets, all_preds, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(all_targets, all_preds, average="binary", pos_label=1, zero_division=0)
    return loss, acc, prec, rec, f1, all_preds, all_targets


def train_model(config_name, model, train_loader, val_loader, epochs=10,
                lr=1e-3, weight_decay=1e-5, patience=2):
    """训练循环，记录历史，early stopping。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    history = []
    best_acc = 0.0
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    best_preds = None
    best_targets = None
    no_improve = 0

    t0_total = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc, val_prec, val_rec, val_f1, preds, targets = evaluate(model, val_loader)
        epoch_time = time.time() - t0

        scheduler.step(val_loss)

        history.append({
            "config_name": config_name, "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss,
            "val_accuracy": val_acc, "val_precision": val_prec,
            "val_recall": val_rec, "val_f1": val_f1,
            "epoch_time_sec": epoch_time,
        })

        print(f"    Epoch {epoch:2d} | "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  time={epoch_time:.1f}s")

        # 以 accuracy 为第一优先级保存最佳模型
        improved = False
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            improved = True
            best_acc = val_acc
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_preds = preds
            best_targets = targets
            no_improve = 0
        else:
            no_improve += 1

        if improved:
            print(f"      ← 最佳模型 (acc={best_acc:.4f})")

        if no_improve >= patience:
            print(f"    Early stopping at epoch {epoch} (patience={patience})")
            break

    total_time = time.time() - t0_total
    print(f"    训练完成, 耗时 {total_time:.1f}s, 最佳 epoch={best_epoch}")

    return {
        "best_epoch": best_epoch,
        "best_acc": best_acc,
        "best_loss": best_loss,
        "best_state": best_state,
        "best_preds": best_preds,
        "best_targets": best_targets,
        "history": history,
        "total_time": total_time,
    }


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------

def plot_training_curve(history, save_path):
    """训练/验证损失曲线。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["train_loss"] for h in history], "o-", color="#3182bd", linewidth=1.5, markersize=4, label="训练损失")
    ax.plot(epochs, [h["val_loss"] for h in history], "s-", color="#e6550d", linewidth=1.5, markersize=4, label="验证损失")
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    style_ax(ax, "TextCNN 训练损失曲线", "训练轮次", "损失值")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {save_path}")


def plot_accuracy_curve(history, save_path):
    """验证集准确率曲线。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["val_accuracy"] for h in history], "o-", color="#238b45",
            linewidth=1.8, markersize=5)
    ax.tick_params(labelsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "TextCNN 验证集准确率曲线", "训练轮次", "准确率")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {save_path}")


def plot_confusion_matrix(cm, model_label, save_path):
    """混淆矩阵。"""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, labelpad=8)
    cbar.ax.tick_params(labelsize=10)
    class_labels = ["人工撰写（0）", "AI生成（1）"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=class_labels, yticklabels=class_labels)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#222222",
                    fontsize=18, fontweight="bold")
    style_ax(ax, f"TextCNN 验证集混淆矩阵 — {model_label}", "预测标签", "真实标签")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {save_path}")


def plot_vs_traditional(textcnn_acc, textcnn_label, save_path):
    """TextCNN vs 传统模型准确率对比。"""
    labels = [textcnn_label, "LinearSVC\nStep2基线", "LSVC-Cfg9\nStep3最优"]
    values = [textcnn_acc, 0.997500, 0.998233]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    n = len(values)
    x = np.arange(n)
    colors = ["#d94801", "#3182bd", "#08519c"]
    bars = ax.bar(x, values, width=0.45, color=colors, edgecolor="#555555", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=10)
    ax.set_ylim(min(values) - 0.01, max(values) + 0.012)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "TextCNN 与传统模型准确率对比", "模型", "准确率")
    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {save_path}")


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def generate_report(configs_results, df_metrics, best_cfg):
    path = OUTPUT_DIR / "exp8_step35_textcnn_report.txt"
    best = best_cfg

    lines = [
        "=" * 70,
        "实验8 第三点五阶段：TextCNN 深度学习补充实验 报告",
        "=" * 70,
        "",
        "-" * 50,
        "一、阶段说明",
        "-" * 50,
        "本阶段尝试 TextCNN 深度学习模型，判断其是否能超过传统最优模型。",
        "竞赛制以 accuracy 为第一优先级。",
        "",
        "-" * 50,
        "二、环境信息",
        "-" * 50,
        f"  Python: {sys.version.split()[0]}",
        f"  PyTorch: {torch.__version__}",
        f"  CUDA available: {torch.cuda.is_available()}",
        f"  Device: {DEVICE}",
        f"  Random seed: {RANDOM_STATE}",
        "",
        "-" * 50,
        "三、数据划分",
        "-" * 50,
        "  来源: ai_generated_train.parquet (30000 条)",
        "  划分: 80%/20% 分层 (random_state=42, stratify=y)",
        f"  训练子集: 24000 条",
        f"  验证子集: 6000 条",
        "  标签: 0=人工撰写, 1=AI生成",
        "",
        "-" * 50,
        "四、Tokenizer 与词表",
        "-" * 50,
        "  Tokenizer: 小写 + 正则提取 [a-z]+ 和 \\d+",
        f"  词表大小上限: {MAX_VOCAB}",
        f"  min_freq: {MIN_FREQ}",
        "  特殊 token: <PAD>=0, <UNK>=1",
        f"  实际词表大小: {best['vocab_size']}",
        "",
        "-" * 50,
        "五、TextCNN 模型结构",
        "-" * 50,
        "  Embedding: embedding_dim=128, padding_idx=0",
        "  Conv1d: filter_sizes=[3,4,5], num_filters=128",
        "  每个卷积: ReLU → Global Max Pooling",
        "  Dropout: 0.5",
        "  FC: (128*3) → 2",
        "  Loss: CrossEntropyLoss",
        "  Optimizer: Adam (lr=1e-3, weight_decay=1e-5)",
        "  Early stopping: patience=2",
        "",
        "-" * 50,
        "六、各配置验证集结果",
        "-" * 50,
    ]

    for _, r in df_metrics.iterrows():
        lines.append(f"  [{r['config_name']}]")
        lines.append(f"    max_len={r['max_len']}, embedding_dim={r['embedding_dim']}, "
                     f"filter_sizes={r['filter_sizes']}, num_filters={r['num_filters']}")
        lines.append(f"    vocab_size={r['vocab_size']}, best_epoch={r['best_epoch']}")
        lines.append(f"    val_accuracy={r['val_accuracy']:.6f}  val_f1={r['val_f1']:.6f}")
        lines.append(f"    val_precision={r['val_precision']:.6f}  val_recall={r['val_recall']:.6f}")
        lines.append(f"    best_val_loss={r['best_val_loss']:.4f}  train_time={r['train_time_sec']:.1f}s")
        lines.append("")

    lines += [
        "-" * 50,
        "七、最优 TextCNN 配置",
        "-" * 50,
        f"  配置: {best['config_name']}",
        f"  max_len={best['max_len']}, embedding_dim={best['embedding_dim']}",
        f"  filter_sizes={best['filter_sizes']}, num_filters={best['num_filters']}",
        f"  验证集 accuracy: {best['val_accuracy']:.6f}",
        f"  验证集 f1:       {best['val_f1']:.6f}",
        "",
        "-" * 50,
        "八、与传统模型对比",
        "-" * 50,
        f"  TextCNN 最优:            accuracy={best['val_accuracy']:.6f}",
        "  Step 2 LinearSVC baseline: accuracy=0.997500",
        "  Step 3 LSVC-Cfg9:           mean_accuracy=0.998233",
    ]

    if best['val_accuracy'] > 0.998233:
        lines.append("  → TextCNN 超过了传统最优模型！")
        lines.append("  → 建议：进入融合实验 / 最终 pred.txt 生成阶段。")
    else:
        lines.append("  → TextCNN 未超过传统最优模型。")
        lines.append("  → 原因分析：TF-IDF + n-gram 特征在短文本拼写/风格检测上已足够强，")
        lines.append("     TextCNN 的优势更体现在长文本语义理解，而本任务更依赖浅层特征。")
        lines.append("  → 建议：最终提交仍使用 LinearSVC (LSVC-Cfg9)。")

    lines += [
        "",
        "-" * 50,
        "九、推荐",
        "-" * 50,
    ]
    if best['val_accuracy'] > 0.997500:
        lines.append("  TextCNN 超过 Step 2 baseline，可考虑作为融合备选。")
    else:
        lines.append("  TextCNN 未超过传统 baseline，不推荐进入融合。")
    lines.append("  最终提交建议：优先使用 Step 3 LSVC-Cfg9。")
    lines.append("")
    lines.append("=" * 70)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ 报告: {path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("实验8 第三点五阶段：TextCNN 深度学习补充实验")
    print("=" * 60)

    # 字体
    print("\n[0] 字体")
    setup_font()

    # ---- 读数据 ----
    print("\n[1] 读取数据")
    if not TRAIN_PATH.exists():
        print(f"错误：训练集不存在: {TRAIN_PATH}")
        sys.exit(1)
    df = pd.read_parquet(TRAIN_PATH)
    text_col, label_col = df.columns[0], df.columns[1]
    texts = df[text_col].astype(str).fillna("").str.strip().to_numpy(dtype=str, na_value="")
    labels = df[label_col].astype(float).astype(int).to_numpy(dtype=int)
    print(f"  训练集: {df.shape}, 标签: 0={sum(labels==0)}, 1={sum(labels==1)}")

    # ---- 划分 ----
    print("\n[2] 80/20 划分")
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels,
    )
    print(f"  X_train={X_train.shape}, X_val={X_val.shape}")
    print(f"  y_train: 0={sum(y_train==0)}, 1={sum(y_train==1)}")
    print(f"  y_val:   0={sum(y_val==0)}, 1={sum(y_val==1)}")

    # ---- 构建词表 ----
    print("\n[3] 构建词表")
    vocab = build_vocab(X_train)
    vocab_path = OUTPUT_DIR / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    print(f"  ✓ 词表已保存: {vocab_path} ({len(vocab)} tokens)")

    # ---- 训练配置 ----
    configs = [
        {"config_name": "TextCNN-512", "max_len": 512, "embedding_dim": 128,
         "filter_sizes": [3, 4, 5], "num_filters": 128, "dropout": 0.5},
        {"config_name": "TextCNN-1024", "max_len": 1024, "embedding_dim": 128,
         "filter_sizes": [3, 4, 5], "num_filters": 128, "dropout": 0.5},
    ]

    all_results = []
    all_metrics = []
    all_history = []

    for cfg in configs:
        name = cfg["config_name"]
        max_len = cfg["max_len"]
        print(f"\n[4] 训练 {name} (max_len={max_len})")
        print("-" * 40)

        # 创建 DataLoader
        train_ds = EssayDataset(list(X_train), list(y_train), vocab, max_len)
        val_ds = EssayDataset(list(X_val), list(y_val), vocab, max_len)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, drop_last=False)

        # 创建模型
        model = TextCNN(
            vocab_size=len(vocab),
            embedding_dim=cfg["embedding_dim"],
            filter_sizes=cfg["filter_sizes"],
            num_filters=cfg["num_filters"],
            dropout=cfg["dropout"],
        ).to(DEVICE)

        print(f"    参数量: {sum(p.numel() for p in model.parameters()):,}")

        result = train_model(
            name, model, train_loader, val_loader,
            epochs=10, lr=1e-3, weight_decay=1e-5, patience=2,
        )

        all_results.append({"config_name": name, **cfg, **result,
                            "vocab_size": len(vocab), "device": str(DEVICE)})

        # 计算最终指标
        best_preds = result["best_preds"]
        best_targets = result["best_targets"]
        cm = confusion_matrix(best_targets, best_preds, labels=[0, 1])
        report = classification_report(best_targets, best_preds, labels=[0, 1],
                                       target_names=["Human(0)", "AI(1)"], zero_division=0)
        print(f"\n    最佳 epoch {result['best_epoch']} 验证集结果:")
        print(f"    accuracy={result['best_acc']:.6f}  f1={f1_score(best_targets, best_preds, average='binary', pos_label=1, zero_division=0):.6f}")
        print(f"    confusion_matrix:\n{cm}")
        print(f"\n{report}")

        # 保存模型
        model_path = OUTPUT_DIR / f"{name}_best.pt"
        torch.save(result["best_state"], model_path)
        print(f"    ✓ 模型: {model_path}")

        all_metrics.append({
            "config_name": name, "max_len": cfg["max_len"],
            "vocab_size": len(vocab), "embedding_dim": cfg["embedding_dim"],
            "filter_sizes": str(cfg["filter_sizes"]),
            "num_filters": cfg["num_filters"], "dropout": cfg["dropout"],
            "best_epoch": result["best_epoch"],
            "val_accuracy": result["best_acc"],
            "val_precision": precision_score(best_targets, best_preds, average="binary", pos_label=1, zero_division=0),
            "val_recall": recall_score(best_targets, best_preds, average="binary", pos_label=1, zero_division=0),
            "val_f1": f1_score(best_targets, best_preds, average="binary", pos_label=1, zero_division=0),
            "best_val_loss": result["best_loss"],
            "train_time_sec": result["total_time"],
            "device": str(DEVICE),
        })
        all_history.extend(result["history"])
        all_results[-1]["confusion_matrix"] = cm
        all_results[-1]["classification_report"] = report

    # ---- 保存结果 ----
    print("\n[5] 保存结果")
    df_metrics = pd.DataFrame(all_metrics).sort_values("val_accuracy", ascending=False).reset_index(drop=True)
    df_metrics.to_csv(OUTPUT_DIR / "textcnn_metrics.csv", index=False)
    df_history = pd.DataFrame(all_history)
    df_history.to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    print(f"  ✓ textcnn_metrics.csv ({len(df_metrics)} 行)")
    print(f"  ✓ training_history.csv ({len(df_history)} 行)")

    # 最优配置
    best_cfg = df_metrics.iloc[0]
    best_result = next(r for r in all_results if r["config_name"] == best_cfg["config_name"])
    print(f"\n  最优: {best_cfg['config_name']}  acc={best_cfg['val_accuracy']:.6f}  f1={best_cfg['val_f1']:.6f}")

    # ---- 图表 ----
    print("\n[6] 生成图表")
    best_history = [h for h in all_history if h["config_name"] == best_cfg["config_name"]]
    plot_training_curve(best_history, OUTPUT_DIR / "textcnn_training_curve.png")
    plot_accuracy_curve(best_history, OUTPUT_DIR / "textcnn_accuracy_curve.png")
    plot_confusion_matrix(
        best_result["confusion_matrix"],
        best_cfg["config_name"],
        OUTPUT_DIR / "textcnn_confusion_matrix_best.png",
    )
    plot_vs_traditional(
        best_cfg["val_accuracy"], best_cfg["config_name"],
        OUTPUT_DIR / "textcnn_vs_traditional.png",
    )

    # ---- 报告 ----
    print("\n[7] 生成报告")
    generate_report(all_results, df_metrics, best_cfg)

    # ---- 保存最优模型到 best_textcnn_model.pt ----
    best_state = best_result["best_state"]
    torch.save(best_state, OUTPUT_DIR / "best_textcnn_model.pt")
    print(f"  ✓ best_textcnn_model.pt")

    print("\n" + "=" * 60)
    print("第三点五阶段完成！")
    print(f"输出: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
