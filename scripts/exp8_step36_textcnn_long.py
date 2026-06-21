#!/usr/bin/env python3
"""
实验8 第三点六阶段：TextCNN 长训练补充验证
=============================================
目的：验证 Step 3.5 TextCNN 是否因训练轮次不足而未充分发挥。
策略：max_epochs=20, patience=4, ReduceLROnPlateau。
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
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step36_textcnn_long"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_VOCAB = 50000
MIN_FREQ = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print(f"[device] {DEVICE}  [torch] {torch.__version__}  CUDA={torch.cuda.is_available()}")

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
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)

# ---------------------------------------------------------------------------
# Tokenizer & Vocab
# ---------------------------------------------------------------------------
def simple_tokenize(text):
    return re.findall(r"[a-z]+|\d+", text.lower().strip())

def build_vocab(texts, max_vocab=MAX_VOCAB, min_freq=MIN_FREQ):
    counter = Counter()
    for i, txt in enumerate(texts):
        counter.update(simple_tokenize(txt))
        if (i+1) % 5000 == 0: print(f"    进度: {i+1}/{len(texts)}")
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token, freq in counter.most_common(max_vocab - 2):
        if freq >= min_freq: vocab[token] = len(vocab)
    print(f"    词表: {len(vocab)} tokens")
    return vocab

def encode_text(text, vocab, max_len):
    ids = [vocab.get(t, 1) for t in simple_tokenize(text)]
    if len(ids) > max_len: ids = ids[:max_len]
    else: ids += [0] * (max_len - len(ids))
    return ids

# ---------------------------------------------------------------------------
# Dataset & Model
# ---------------------------------------------------------------------------
class EssayDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts; self.labels = labels; self.vocab = vocab; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        ids = encode_text(self.texts[idx], self.vocab, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, filter_sizes=(3,4,5),
                 num_filters=128, dropout=0.5, num_classes=2, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, fs, padding=0) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        x = self.embedding(x).permute(0, 2, 1)
        pooled = [F.max_pool1d(F.relu(conv(x)), kernel_size=conv(x).size(2)).squeeze(2)
                  for conv in self.convs]
        x = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(x))

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, all_preds, all_targets = 0.0, [], []
    criterion = nn.CrossEntropyLoss()
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        outputs = model(inputs)
        total_loss += criterion(outputs, targets).item() * inputs.size(0)
        all_preds.extend(outputs.argmax(1).cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
    loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, average="binary", pos_label=1, zero_division=0)
    rec = recall_score(all_targets, all_preds, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(all_targets, all_preds, average="binary", pos_label=1, zero_division=0)
    return loss, acc, prec, rec, f1, all_preds, all_targets

def train_model(config_name, model, train_loader, val_loader,
                max_epochs=20, lr=1e-3, weight_decay=1e-5, patience=4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5)

    history, best_acc, best_loss = [], 0.0, float("inf")
    best_epoch, best_state, best_preds, best_targets = 0, None, None, None
    no_improve = 0
    t0_total = time.time()

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc, val_prec, val_rec, val_f1, preds, targets = evaluate(model, val_loader)
        epoch_time = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_accuracy": val_acc, "val_precision": val_prec, "val_recall": val_rec,
            "val_f1": val_f1, "learning_rate": current_lr, "epoch_time_sec": epoch_time,
        })

        print(f"    Epoch {epoch:2d} | lr={current_lr:.2e} | "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  time={epoch_time:.1f}s")

        improved = (val_acc > best_acc) or (val_acc == best_acc and val_loss < best_loss)
        if improved:
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_preds, best_targets = preds, targets
            no_improve = 0
            print(f"      ← 最佳 (acc={best_acc:.4f})")
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"    Early stopping at epoch {epoch}")
            break

    total_time = time.time() - t0_total
    print(f"    总耗时 {total_time:.1f}s, 最佳 epoch={best_epoch}")
    return {"best_epoch": best_epoch, "best_acc": best_acc, "best_loss": best_loss,
            "best_state": best_state, "best_preds": best_preds, "best_targets": best_targets,
            "history": history, "total_time": total_time}

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_loss(history, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["train_loss"] for h in history], "o-", color="#3182bd", lw=1.5, ms=4, label="训练损失")
    ax.plot(epochs, [h["val_loss"] for h in history], "s-", color="#e6550d", lw=1.5, ms=4, label="验证损失")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    style_ax(ax, "TextCNN 长训练损失曲线", "训练轮次", "损失值")
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")

def plot_accuracy(history, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["val_accuracy"] for h in history], "o-", color="#238b45", lw=1.8, ms=5)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "TextCNN 长训练验证集准确率曲线", "训练轮次", "准确率")
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")

def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, labelpad=8)
    cbar.ax.tick_params(labelsize=10)
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=["人工撰写（0）", "AI生成（1）"],
           yticklabels=["人工撰写（0）", "AI生成（1）"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#222222", fontsize=18, fontweight="bold")
    style_ax(ax, "TextCNN 长训练验证集混淆矩阵", "预测标签", "真实标签")
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")

def plot_vs(texcnn_long_acc, path):
    labels = ["TextCNN-512\nStep3.5短训练", "TextCNN-512-long\nStep3.6长训练",
              "LinearSVC\nStep2基线", "LSVC-Cfg9\nStep3最优"]
    values = [0.994667, texcnn_long_acc, 0.997500, 0.998233]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    n = len(values)
    x = np.arange(n)
    colors = ["#fd8d3c", "#d94801", "#3182bd", "#08519c"]
    bars = ax.bar(x, values, width=0.45, color=colors, edgecolor="#555555", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=9)
    ax.set_ylim(min(values) - 0.01, max(values) + 0.012)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    style_ax(ax, "TextCNN 长训练与传统模型准确率对比", "模型", "准确率")
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path}")

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(result, history, val_acc, val_f1, val_prec, val_rec, cm, report_str):
    path = OUTPUT_DIR / "exp8_step36_textcnn_long_report.txt"
    best = result["best_epoch"]
    improved = val_acc > 0.994667
    beat_lsvc = val_acc > 0.997500
    beat_cfg9 = val_acc > 0.998233

    lines = [
        "=" * 70,
        "实验8 第三点六阶段：TextCNN 长训练补充验证 报告",
        "=" * 70,
        "",
        "-" * 50,
        "一、阶段说明",
        "-" * 50,
        "Step 3.5 中 TextCNN-512 仅训练 10 epoch (patience=2)，",
        "本阶段验证是否因训练轮次不足而限制性能。",
        "策略: max_epochs=20, patience=4, ReduceLROnPlateau(lr→0.5×)。",
        "",
        "-" * 50,
        "二、环境",
        "-" * 50,
        f"  Python: {sys.version.split()[0]}",
        f"  PyTorch: {torch.__version__}  CUDA={torch.cuda.is_available()}  Device={DEVICE}",
        f"  Random seed: {RANDOM_STATE}",
        "",
        "-" * 50,
        "三、数据划分",
        "-" * 50,
        "  80%/20% 分层, random_state=42, stratify=y",
        "  训练子集: 24,000  验证子集: 6,000",
        "",
        "-" * 50,
        "四、模型与训练配置",
        "-" * 50,
        "  TextCNN-512-long: max_len=512, emb_dim=128, filters=[3,4,5]",
        "  num_filters=128, dropout=0.5, optimizer=Adam(lr=1e-3)",
        "  max_epochs=20, patience=4, ReduceLROnPlateau(factor=0.5, patience=1, min_lr=1e-5)",
        "",
        "-" * 50,
        "五、训练结果",
        "-" * 50,
        f"  最优 epoch: {best}",
        f"  验证集 accuracy:   {val_acc:.6f}",
        f"  验证集 precision:  {val_prec:.6f}",
        f"  验证集 recall:     {val_rec:.6f}",
        f"  验证集 f1:         {val_f1:.6f}",
        f"  总耗时: {result['total_time']:.1f}s",
        "",
        f"  混淆矩阵: [[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]",
        "",
        "-" * 50,
        "六、对比分析",
        "-" * 50,
        f"  TextCNN-512 (Step 3.5, 10ep):    acc=0.994667",
        f"  TextCNN-512-long (本阶段, 20ep): acc={val_acc:.6f}",
        f"  Step 2 LinearSVC baseline:        acc=0.997500",
        f"  Step 3 LSVC-Cfg9:                mean_acc=0.998233",
    ]
    if improved:
        lines.append(f"  → 长训练提升了 {val_acc - 0.994667:.6f} accuracy")
    else:
        lines.append("  → 长训练未提升，10 epoch 已足够收敛")
    if beat_lsvc:
        lines.append("  → TextCNN 超过 Step 2 LinearSVC baseline")
    else:
        lines.append("  → TextCNN 未超过 Step 2 LinearSVC baseline")
    if beat_cfg9:
        lines.append("  → TextCNN 超过 Step 3 LSVC-Cfg9")
    else:
        lines.append("  → TextCNN 未超过 Step 3 LSVC-Cfg9")

    lines += [
        "",
        "-" * 50,
        "七、结论与建议",
        "-" * 50,
    ]
    if not improved:
        lines.append("  10 epoch 已足够收敛，延长训练无益。")
    if not beat_lsvc:
        lines.append("  不建议继续深度学习尝试。")
        lines.append("  TF-IDF + n-gram 浅层特征在此任务上已足够强。")
        lines.append("  不建议融合实验。")
        lines.append("  最终 pred.txt 建议使用 LSVC-Cfg9。")
    lines.append("")
    lines.append("=" * 70)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✓ 报告: {path}")

# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("实验8 第三点六阶段：TextCNN 长训练补充验证")
    print("=" * 60)

    setup_font()

    # 读数据
    print("\n[1] 读取数据")
    df = pd.read_parquet(TRAIN_PATH)
    texts = df[df.columns[0]].astype(str).fillna("").str.strip().to_numpy(dtype=str, na_value="")
    labels = df[df.columns[1]].astype(float).astype(int).to_numpy(dtype=int)

    # 划分
    print("\n[2] 80/20 划分")
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels)
    print(f"  X_train={X_train.shape}  X_val={X_val.shape}")
    print(f"  y_train: 0={sum(y_train==0)} 1={sum(y_train==1)}")
    print(f"  y_val:   0={sum(y_val==0)} 1={sum(y_val==1)}")

    # 词表
    print("\n[3] 构建词表")
    vocab = build_vocab(X_train)
    with open(OUTPUT_DIR / "vocab_long.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    # DataLoader
    train_ds = EssayDataset(list(X_train), list(y_train), vocab, 512)
    val_ds = EssayDataset(list(X_val), list(y_val), vocab, 512)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    # 模型
    print("\n[4] 训练 TextCNN-512-long (max_epochs=20, patience=4)")
    model = TextCNN(len(vocab), 128, [3,4,5], 128, 0.5).to(DEVICE)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    result = train_model("TextCNN-512-long", model, train_loader, val_loader,
                         max_epochs=20, patience=4)

    # 指标
    preds = result["best_preds"]
    targets = result["best_targets"]
    acc = accuracy_score(targets, preds)
    prec = precision_score(targets, preds, average="binary", pos_label=1, zero_division=0)
    rec = recall_score(targets, preds, average="binary", pos_label=1, zero_division=0)
    f1 = f1_score(targets, preds, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    report_str = classification_report(targets, preds, labels=[0, 1],
                                       target_names=["Human(0)", "AI(1)"], zero_division=0)

    print(f"\n  最优 epoch {result['best_epoch']}:")
    print(f"    accuracy={acc:.6f}  f1={f1:.6f}")
    print(f"    cm={cm.tolist()}")
    print(f"\n{report_str}")

    # 保存
    print("\n[5] 保存结果")
    df_metrics = pd.DataFrame([{
        "config_name": "TextCNN-512-long", "max_len": 512, "vocab_size": len(vocab),
        "embedding_dim": 128, "filter_sizes": "[3,4,5]", "num_filters": 128,
        "dropout": 0.5, "max_epochs": 20, "early_stopping_patience": 4,
        "best_epoch": result["best_epoch"], "val_accuracy": acc,
        "val_precision": prec, "val_recall": rec, "val_f1": f1,
        "best_val_loss": result["best_loss"], "train_time_sec": result["total_time"],
        "device": str(DEVICE),
    }])
    df_metrics.to_csv(OUTPUT_DIR / "textcnn_long_metrics.csv", index=False)

    df_history = pd.DataFrame(result["history"])
    df_history.to_csv(OUTPUT_DIR / "training_history_long.csv", index=False)

    torch.save(result["best_state"], OUTPUT_DIR / "best_textcnn_long_model.pt")

    # 图表
    print("\n[6] 图表")
    plot_loss(result["history"], OUTPUT_DIR / "textcnn_long_training_curve.png")
    plot_accuracy(result["history"], OUTPUT_DIR / "textcnn_long_accuracy_curve.png")
    plot_cm(cm, OUTPUT_DIR / "textcnn_long_confusion_matrix.png")
    plot_vs(acc, OUTPUT_DIR / "textcnn_long_vs_models.png")

    # 报告
    print("\n[7] 报告")
    write_report(result, result["history"], acc, f1, prec, rec, cm, report_str)

    print("\n" + "=" * 60)
    print("完成！")
    print(f"输出: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
