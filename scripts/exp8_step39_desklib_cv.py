#!/usr/bin/env python3
"""
实验8 第三点九阶段：Desklib 最优微调模型 5 折交叉验证
========================================================
支持: --run_all_folds, --fold N, --resume
长训练规范: 日志落盘、checkpoint、断点恢复、OOF 预测
"""

import argparse, copy, json, os, re, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import matplotlib.font_manager as fm; import matplotlib.ticker as mticker
import numpy as np; import pandas as pd
import torch; import torch.nn as nn; import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

for _k in ['https_proxy','http_proxy','all_proxy','ALL_PROXY','HTTPS_PROXY','HTTP_PROXY']:
    os.environ.pop(_k, None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
torch.manual_seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(RANDOM_STATE)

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
                if key in f.name: chosen = f.name; break
            if chosen: break
        except Exception: continue
    if chosen:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    return chosen

def sty(ax, t, xl, yl):
    ax.set_title(t, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xl, fontsize=12, labelpad=8); ax.set_ylabel(yl, fontsize=12, labelpad=8)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8); ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)

# ---------------------------------------------------------------------------
# Model loading (same as Step 3.8)
# ---------------------------------------------------------------------------
def load_desklib_model():
    from transformers import AutoTokenizer, AutoConfig, DebertaV2Model
    from safetensors.torch import load_file
    mid = "desklib/ai-text-detector-v1.01"
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snapshots = list(cache_dir.glob(f"models--{mid.replace('/', '--')}/snapshots/*"))
    if not snapshots: raise RuntimeError("no snapshot")
    ckpt = snapshots[0] / "model.safetensors"
    if not ckpt.exists(): raise RuntimeError("no ckpt")
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(mid, trust_remote_code=True)
    state = load_file(str(ckpt))
    remapped = {}; cls_w = cls_b = None
    for k, v in state.items():
        if k == "classifier.weight": cls_w = v
        elif k == "classifier.bias": cls_b = v
        elif k.startswith("model."): remapped[k[len("model."):]] = v
        else: remapped[k] = v
    base = DebertaV2Model(cfg)
    missing, unexpected = base.load_state_dict(remapped, strict=False)
    print(f"  [load] encoder missing={len(missing)} unexpected={len(unexpected)}")
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.enc = base; self.cls = nn.Linear(1024, 1)
        def forward(self, input_ids, attention_mask, **kw):
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
            m = attention_mask.unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = (out.last_hidden_state * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            return self.cls(pooled)
    m = Model(); m.cls.weight.data = cls_w.clone(); m.cls.bias.data = cls_b.clone()
    return m.to(DEVICE), tok

# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def encode_headtail512(texts, tok):
    ids_list, masks_list = [], []
    for t in texts:
        ids = tok.encode(t, truncation=False, add_special_tokens=True)
        if len(ids) > 2:
            body = ids[1:-1]; half = min(255, len(body) // 2)
            head = body[:half]; tail = body[-half:] if len(body) > half else []
            new_ids = [ids[0]] + list(head) + list(tail)
            if ids[-1] != ids[0]: new_ids.append(ids[-1])
            ids_t = torch.tensor(new_ids[:512], dtype=torch.long)
        else:
            ids_t = torch.tensor(ids[:512], dtype=torch.long)
        if len(ids_t) < 512:
            ids_t = torch.cat([ids_t, torch.zeros(512 - len(ids_t), dtype=torch.long)])
        masks_list.append((ids_t != 0).long()); ids_list.append(ids_t)
    return torch.stack(ids_list), torch.stack(masks_list)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class EssayDataset(Dataset):
    def __init__(self, texts, labels, tok):
        self.texts = list(texts); self.labels = list(labels); self.tok = tok
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        ids, mask = encode_headtail512([self.texts[i]], self.tok)
        return ids[0], mask[0], torch.tensor(self.labels[i], dtype=torch.float)

# ---------------------------------------------------------------------------
# Training utils
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_loader(model, loader):
    model.eval(); probs, labels = [], []
    for ids, mask, lab in loader:
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        p = torch.sigmoid(model(ids, attention_mask=mask)).cpu().numpy().flatten()
        probs.extend(p.tolist()); labels.extend(lab.tolist())
    return np.array(probs), np.array(labels)

def compute_metrics(y_true, y_pred):
    return (accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
            recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
            f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
            confusion_matrix(y_true, y_pred, labels=[0, 1]))

def search_threshold(probs, labels):
    best_th, best_acc, best_f1 = 0.5, 0.0, 0.0
    for th in np.arange(0.50, 1.00, 0.01):
        preds = (probs >= th).astype(int)
        acc = accuracy_score(labels, preds); f1v = f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)
        if acc > best_acc or (acc == best_acc and f1v > best_f1): best_acc, best_f1, best_th = acc, f1v, th
    for th in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.995, 0.999]:
        preds = (probs >= th).astype(int)
        acc = accuracy_score(labels, preds); f1v = f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)
        if acc > best_acc or (acc == best_acc and f1v > best_f1): best_acc, best_f1, best_th = acc, f1v, th
    return best_th, best_acc, best_f1

# ---------------------------------------------------------------------------
# Train one fold
# ---------------------------------------------------------------------------
def train_fold(fold_id, train_indices, val_indices, all_texts, all_labels, args, output_dir):
    fold_dir = output_dir / "runs" / f"fold{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log_path = fold_dir / "train.log"

    def log(msg):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with open(log_path, "a") as f: f.write(line + "\n")

    log(f"Fold {fold_id} 开始")
    log(f"  Train: {len(train_indices)}  Val: {len(val_indices)}")
    log(f"  Device: {DEVICE}  BF16: {USE_BF16}")

    # Load fresh model
    model, tok = load_desklib_model()
    model.train()
    log(f"  模型参数: {sum(p.numel() for p in model.parameters()):,}")

    # Datasets
    X_tr = [all_texts[i] for i in train_indices]; y_tr = [all_labels[i] for i in train_indices]
    X_val = [all_texts[i] for i in val_indices]; y_val = [all_labels[i] for i in val_indices]
    train_ds = EssayDataset(X_tr, y_tr, tok); val_ds = EssayDataset(X_val, y_val, tok)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

    # Optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    num_steps = args.max_epochs * len(train_loader)
    warmup = max(1, int(num_steps * 0.06))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warmup) if s < warmup else max(0.0, 1.0 - (s - warmup) / (num_steps - warmup)))
    criterion = nn.BCEWithLogitsLoss()

    # Resume support
    start_epoch = 0; best_acc = 0.0; best_f1 = 0.0; history = []
    ckpt_path = fold_dir / "latest.pt"
    if ckpt_path.exists() and args.resume:
        log("  Resuming from latest.pt")
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"]); opt.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"]; best_acc = ckpt.get("best_acc", 0.0)
        best_f1 = ckpt.get("best_f1", 0.0)
        if "history" in ckpt: history = ckpt["history"]

    # Training loop
    t0_fold = time.time()
    for ep in range(start_epoch + 1, args.max_epochs + 1):
        t0_ep = time.time()
        model.train(); train_loss = 0.0
        for ids, mask, lab in train_loader:
            ids, mask, lab = ids.to(DEVICE), mask.to(DEVICE), lab.to(DEVICE)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                logits = model(ids, attention_mask=mask).squeeze(-1); loss = criterion(logits, lab)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            train_loss += loss.item() * ids.size(0)

        train_loss /= len(train_ds)
        probs_val, labels_val = evaluate_loader(model, val_loader)
        th, acc, f1v = search_threshold(probs_val, labels_val)
        preds_def = (probs_val >= 0.5).astype(int); acc_def = accuracy_score(labels_val, preds_def)
        preds_best = (probs_val >= th).astype(int)
        prec, rec = (precision_score(labels_val, preds_best, average="binary", pos_label=1, zero_division=0),
                     recall_score(labels_val, preds_best, average="binary", pos_label=1, zero_division=0))
        val_loss = float(F.binary_cross_entropy(
            torch.tensor(probs_val, dtype=torch.float32), torch.tensor(labels_val, dtype=torch.float32)))
        ep_time = time.time() - t0_ep

        log(f"  ep{ep}: loss={train_loss:.4f} val_acc_def={acc_def:.4f} val_acc={acc:.4f}(th={th:.2f}) val_f1={f1v:.4f} val_loss={val_loss:.4f} time={ep_time:.0f}s")

        improved = acc > best_acc or (acc == best_acc and f1v > best_f1)
        if improved:
            best_acc, best_f1, best_th = acc, f1v, th
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state": best_state, "epoch": ep, "best_acc": best_acc,
                        "best_f1": best_f1, "best_th": best_th}, fold_dir / "best.pt")
            # Save val predictions at best
            pd.DataFrame({"sample_index": val_indices, "true_label": labels_val, "ai_probability": probs_val,
                          "pred_threshold_0_5": preds_def, "pred_best_threshold": preds_best,
                          "fold_best_threshold": th}).to_csv(fold_dir / "val_predictions.csv", index=False)
            log(f"    ← best (acc={acc:.4f})")

        hist_row = {"epoch": ep, "train_loss": train_loss, "val_loss": val_loss,
                    "val_accuracy_def": acc_def, "val_accuracy_best": acc, "val_precision": prec,
                    "val_recall": rec, "val_f1": f1v, "best_threshold": th,
                    "learning_rate": opt.param_groups[0]["lr"], "epoch_time_sec": ep_time}
        history.append(hist_row)
        pd.DataFrame(history).to_csv(fold_dir / "training_history.csv", index=False)

        # Save latest
        torch.save({"model_state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                    "optimizer_state": opt.state_dict(), "epoch": ep,
                    "best_acc": best_acc, "best_f1": best_f1, "history": history}, ckpt_path)

    total_time = time.time() - t0_fold
    # Final eval with best model
    best_ckpt = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"]); model.to(DEVICE); model.eval()
    probs_final, labels_final = evaluate_loader(model, val_loader)
    th_final, acc_final, f1_final = search_threshold(probs_final, labels_final)
    preds_final = (probs_final >= th_final).astype(int)
    _, prec_final, rec_final, f1v_final, cm_final = compute_metrics(labels_final, preds_final)

    final_metrics = {"fold_id": fold_id, "best_epoch": best_ckpt["epoch"],
                     "best_threshold": th_final, "val_accuracy": acc_final,
                     "val_precision": prec_final, "val_recall": rec_final,
                     "val_f1": f1_final, "val_loss": float(val_loss),
                     "confusion_matrix": cm_final.tolist(),
                     "train_time_sec": total_time, "checkpoint_path": str(fold_dir / "best.pt"),
                     "log_path": str(log_path)}
    with open(fold_dir / "final_metrics.json", "w") as f: json.dump(final_metrics, f, indent=2)

    # Save per-fold confusion matrix chart
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_final, interpolation="nearest", cmap=plt.cm.Blues, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, labelpad=8)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["人工撰写（0）", "AI生成（1）"],
           yticklabels=["人工撰写（0）", "AI生成（1）"])
    thresh = cm_final.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_final[i, j]), ha="center", va="center",
                    color="white" if cm_final[i, j] > thresh else "#222", fontsize=18, fontweight="bold")
    sty(ax, f"Desklib 第{fold_id+1}折混淆矩阵", "预测标签", "真实标签")
    fig.tight_layout(pad=1.5); fig.savefig(fold_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log(f"Fold {fold_id} 完成: acc={acc_final:.4f} f1={f1_final:.4f} th={th_final:.2f} time={total_time:.0f}s")
    return final_metrics, probs_final, labels_final, val_indices

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_fold_metrics(fold_metrics, output_dir):
    setup_font()
    fig_dir = output_dir / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)

    folds = [m["fold_id"] for m in fold_metrics]
    accs = [m["val_accuracy"] for m in fold_metrics]
    f1s = [m["val_f1"] for m in fold_metrics]

    # Accuracy
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(folds)); mean_acc = np.mean(accs)
    ax.bar(x, accs, width=0.4, color=plt.cm.Blues(np.linspace(0.4, 0.85, len(folds))), edgecolor="#555", linewidth=0.6)
    ax.axhline(y=mean_acc, color="#e6550d", linestyle="--", linewidth=1.5, label=f"均值={mean_acc:.4f}")
    for i, v in enumerate(accs): ax.text(i, v + 0.0005, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"第{i+1}折" for i in folds])
    ax.set_ylim(min(accs) - 0.002, max(accs) + 0.003)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.legend(fontsize=10)
    sty(ax, "Desklib 5折交叉验证准确率", "折数", "准确率")
    fig.tight_layout(pad=1.5); fig.savefig(fig_dir / "cv_fold_accuracy.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # F1
    fig, ax = plt.subplots(figsize=(8, 5))
    mean_f1 = np.mean(f1s)
    ax.bar(x, f1s, width=0.4, color=plt.cm.Greens(np.linspace(0.4, 0.85, len(folds))), edgecolor="#555", linewidth=0.6)
    ax.axhline(y=mean_f1, color="#e6550d", linestyle="--", linewidth=1.5, label=f"均值={mean_f1:.4f}")
    for i, v in enumerate(f1s): ax.text(i, v + 0.0005, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"第{i+1}折" for i in folds])
    ax.set_ylim(min(f1s) - 0.002, max(f1s) + 0.003)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.legend(fontsize=10)
    sty(ax, "Desklib 5折交叉验证F1值", "折数", "F1值")
    fig.tight_layout(pad=1.5); fig.savefig(fig_dir / "cv_fold_f1.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # vs baselines
    vs_labels = ["Desklib CV\n均值", "Desklib OOF\n整体", "LSVC-Cfg9\nStep3最优", "LinearSVC\nStep2基线", "Desklib Direct\nStep3.7"]
    vs_accs = [mean_acc, None, 0.998233, 0.997500, 0.9962]
    # OOF acc to be filled later
    fig2, ax2 = plt.subplots(figsize=(10, 5.5))
    # Will be filled after OOF computation
    plt.close(fig2)
    print("  ✓ fold charts saved")

def plot_oof_charts(oof_df, best_th, output_dir):
    setup_font()
    fig_dir = output_dir / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix
    preds = (oof_df["ai_probability"].values >= best_th).astype(int)
    cm = confusion_matrix(oof_df["true_label"].values, preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数量", fontsize=12, labelpad=8)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["人工撰写（0）", "AI生成（1）"],
           yticklabels=["人工撰写（0）", "AI生成（1）"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#222", fontsize=18, fontweight="bold")
    sty(ax, "Desklib 5折OOF混淆矩阵", "预测标签", "真实标签")
    fig.tight_layout(pad=1.5); fig.savefig(fig_dir / "oof_confusion_matrix.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Threshold search
    ths = np.arange(0.50, 1.00, 0.01)
    accs = [accuracy_score(oof_df["true_label"], (oof_df["ai_probability"] >= t).astype(int)) for t in ths]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ths, accs, "o-", color="#3182bd", lw=1.5, ms=4)
    ax.axvline(x=best_th, color="#e6550d", linestyle="--", lw=1.5, label=f"最优阈值={best_th:.2f}")
    ax.legend(fontsize=10); ax.set_xlim(0.48, 1.0)
    ax.set_ylim(min(accs) - 0.01, max(accs) + 0.01)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    sty(ax, "Desklib 5折OOF阈值搜索结果", "AI概率阈值", "准确率")
    fig.tight_layout(pad=1.5); fig.savefig(fig_dir / "oof_threshold_search.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # vs baselines (full)
    oof_acc = accuracy_score(oof_df["true_label"], preds)
    vs_labels = ["Desklib OOF\n整体", "Desklib CV\n均值", "LSVC-Cfg9\nStep3最优", "LinearSVC\nStep2基线", "Desklib Direct\nStep3.7", "TextCNN-512\nStep3.5"]
    vs_accs = [oof_acc, np.mean([fold["val_accuracy"] for fold in fold_metrics_global]), 0.998233, 0.997500, 0.9962, 0.994667]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    n = len(vs_accs); x = np.arange(n)
    colors = plt.cm.Blues(np.linspace(0.35, 0.90, n + 1))[1:]
    bars = ax.bar(x, vs_accs, width=0.5, color=colors, edgecolor="#555", linewidth=0.6)
    for bar, val in zip(bars, vs_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(vs_labels, rotation=0, ha="center", fontsize=9)
    ax.set_ylim(min(vs_accs) - 0.005, max(vs_accs) + 0.008)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    sty(ax, "Desklib交叉验证与主要模型准确率对比", "模型", "准确率")
    fig.tight_layout(pad=1.5); fig.savefig(fig_dir / "cv_vs_baselines_accuracy.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return oof_acc

fold_metrics_global = []

# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_all_folds", action="store_true")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--start_fold", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--output_dir", type=str, default="outputs/exp8_step39_desklib_cv")
    args = parser.parse_args()

    output_dir = BASE_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_font()

    # Run config
    run_config = {
        "timestamp": datetime.now().isoformat(), "script": __file__,
        "random_state": RANDOM_STATE, "device": str(DEVICE), "bf16": USE_BF16,
        "model": "desklib/ai-text-detector-v1.01", "input_strategy": "head-tail-512",
        "max_epochs": args.max_epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "output_dir": str(output_dir),
    }
    with open(output_dir / "run_config.yaml", "w") as f:
        for k, v in run_config.items(): f.write(f"{k}: {v}\n")

    # Load data
    print("=" * 60)
    print("实验8 第三点九阶段：Desklib 5折交叉验证")
    print("=" * 60)
    df = pd.read_parquet(TRAIN_PATH)
    all_texts = df[df.columns[0]].astype(str).fillna("").str.strip().to_numpy(dtype=str, na_value="")
    all_labels = df[df.columns[1]].astype(float).astype(int).to_numpy(dtype=int)
    print(f"  总样本: {len(all_texts)}  标签: 0={sum(all_labels==0)} 1={sum(all_labels==1)}")

    # CV split
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_splits = list(skf.split(all_texts, all_labels))
    fold_indices = {}
    for fold_id, (train_idx, val_idx) in enumerate(fold_splits):
        fold_indices[f"fold{fold_id}"] = {"train": train_idx.tolist(), "val": val_idx.tolist()}
        print(f"  Fold {fold_id}: train={len(train_idx)} val={len(val_idx)}  "
              f"val_0={sum(all_labels[val_idx]==0)} val_1={sum(all_labels[val_idx]==1)}")
    with open(output_dir / "fold_split_indices.json", "w") as f: json.dump(fold_indices, f)

    if args.fold is not None:
        # Single fold
        train_idx = fold_indices[f"fold{args.fold}"]["train"]
        val_idx = fold_indices[f"fold{args.fold}"]["val"]
        metrics, probs, labels, v_indices = train_fold(args.fold, train_idx, val_idx, all_texts, all_labels, args, output_dir)
        print(f"\nFold {args.fold}: acc={metrics['val_accuracy']:.4f} f1={metrics['val_f1']:.4f}")
        return

    if args.run_all_folds:
        # Run all folds
        all_fold_metrics = []; all_probs = np.zeros(len(all_texts)); all_fold_ids = np.full(len(all_texts), -1)
        for fold_id in range(args.start_fold, 5):
            train_idx = fold_indices[f"fold{fold_id}"]["train"]
            val_idx = fold_indices[f"fold{fold_id}"]["val"]
            metrics, probs, labels, v_indices = train_fold(fold_id, train_idx, val_idx, all_texts, all_labels, args, output_dir)
            all_fold_metrics.append(metrics)
            all_probs[v_indices] = probs
            all_fold_ids[v_indices] = fold_id
            torch.cuda.empty_cache()
            print(f"\n  Fold {fold_id} 完成: acc={metrics['val_accuracy']:.4f}")

        global fold_metrics_global; fold_metrics_global = all_fold_metrics

        # CV summary
        cv_df = pd.DataFrame(all_fold_metrics)
        cv_df.to_csv(output_dir / "cv_summary.csv", index=False)
        mean_acc = cv_df["val_accuracy"].mean(); std_acc = cv_df["val_accuracy"].std()
        mean_f1 = cv_df["val_f1"].mean(); std_f1 = cv_df["val_f1"].std()
        print(f"\n  均值: acc={mean_acc:.4f}±{std_acc:.6f}  f1={mean_f1:.4f}±{std_f1:.6f}")

        # OOF predictions
        oof_df = pd.DataFrame({"sample_index": range(len(all_texts)), "fold_id": all_fold_ids,
                               "true_label": all_labels, "ai_probability": all_probs,
                               "config_name": "Desklib-head-tail-512-lr1e-5"})
        oof_df.to_csv(output_dir / "oof_predictions.csv", index=False)

        # Overall OOF threshold search
        ths = np.arange(0.50, 1.00, 0.01)
        ts_rows = []
        best_th, best_acc, best_f1 = 0.5, 0.0, 0.0
        for th in ths:
            preds = (all_probs >= th).astype(int)
            acc = accuracy_score(all_labels, preds); f1v = f1_score(all_labels, preds, average="binary", pos_label=1, zero_division=0)
            prec = precision_score(all_labels, preds, average="binary", pos_label=1, zero_division=0)
            rec = recall_score(all_labels, preds, average="binary", pos_label=1, zero_division=0)
            if acc > best_acc or (acc == best_acc and f1v > best_f1): best_acc, best_f1, best_th = acc, f1v, th
            ts_rows.append({"threshold": th, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v})
        # extra thresholds
        for th in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.995, 0.999]:
            preds = (all_probs >= th).astype(int)
            acc = accuracy_score(all_labels, preds); f1v = f1_score(all_labels, preds, average="binary", pos_label=1, zero_division=0)
            prec = precision_score(all_labels, preds, average="binary", pos_label=1, zero_division=0)
            rec = recall_score(all_labels, preds, average="binary", pos_label=1, zero_division=0)
            if acc > best_acc or (acc == best_acc and f1v > best_f1): best_acc, best_f1, best_th = acc, f1v, th
            ts_rows.append({"threshold": th, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v})
        pd.DataFrame(ts_rows).to_csv(output_dir / "threshold_search_oof.csv", index=False)
        print(f"  OOF 最优: th={best_th:.2f} acc={best_acc:.4f} f1={best_f1:.4f}")

        # OOF confusion matrix
        preds_final = (all_probs >= best_th).astype(int)
        cm_oof = confusion_matrix(all_labels, preds_final, labels=[0, 1])
        oof_acc2, oof_prec, oof_rec, oof_f1, _ = compute_metrics(all_labels, preds_final)

        # best config
        beat_lsvc = mean_acc > 0.998233 and oof_acc2 > 0.998233
        with open(output_dir / "best_cv_config.txt", "w") as f:
            f.write(f"""Desklib 5折CV 最优配置
=======================
mean_accuracy: {mean_acc:.4f} ± {std_acc:.6f}
mean_f1: {mean_f1:.4f} ± {std_f1:.6f}
OOF accuracy: {oof_acc2:.4f}
OOF precision: {oof_prec:.4f}
OOF recall: {oof_rec:.4f}
OOF f1: {oof_f1:.4f}
OOF threshold: {best_th:.2f}
OOF confusion_matrix: {cm_oof.tolist()}
超过 LSVC-Cfg9 (0.998233): {'✓ 是' if beat_lsvc else '✗ 否'}
推荐最终提交使用: {'Desklib微调' if beat_lsvc else 'LSVC-Cfg9 或保留二者'}
""")

        # Charts
        print("\n生成图表...")
        plot_fold_metrics(all_fold_metrics, output_dir)
        plot_oof_charts(oof_df, best_th, output_dir)

        # Report
        with open(output_dir / "step39_desklib_cv_report.txt", "w", encoding="utf-8") as f:
            f.write(f"""实验8 第三点九阶段：Desklib 5折交叉验证 报告
{'='*70}
一、目的
  对 Step 3.8 最优 Desklib 微调配置进行 5 折 CV, 验证稳定性。

二、配置
  模型: desklib/ai-text-detector-v1.01
  输入: head-tail-512
  LR: {args.learning_rate}  Epochs: {args.max_epochs}  Batch: {args.batch_size}

三、每折结果
""")
            for m in all_fold_metrics:
                f.write(f"  Fold {m['fold_id']}: acc={m['val_accuracy']:.4f} f1={m['val_f1']:.4f} th={m['best_threshold']:.2f}\n")
            f.write(f"""
四、汇总
  mean_accuracy: {mean_acc:.4f} ± {std_acc:.6f}
  mean_f1: {mean_f1:.4f} ± {std_f1:.6f}
  OOF accuracy: {oof_acc2:.4f}
  OOF f1: {oof_f1:.4f}
  OOF threshold: {best_th:.2f}
  OOF cm: {cm_oof.tolist()}

五、对比
  Desklib CV mean:   {mean_acc:.4f}
  Desklib OOF:       {oof_acc2:.4f}
  LSVC-Cfg9 Step3:   0.998233
  LinearSVC Step2:   0.997500
  Desklib Direct:    0.9962

六、结论
  超过 LSVC-Cfg9: {'✓ 是' if beat_lsvc else '✗ 否'}
  推荐最终提交: {'Desklib 微调模型' if beat_lsvc else 'LSVC-Cfg9 (或保留二者)'}
""")

        print(f"\n{'='*60}")
        print(f"完成！")
        print(f"  mean_accuracy: {mean_acc:.4f} ± {std_acc:.6f}")
        print(f"  OOF accuracy:  {oof_acc2:.4f}")
        print(f"  超过 LSVC-Cfg9: {'✓ 是' if beat_lsvc else '✗ 否'}")
        print(f"  输出: {output_dir}")
        print("=" * 60)

if __name__ == "__main__":
    main()
