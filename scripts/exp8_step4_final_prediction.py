#!/usr/bin/env python3
"""
实验8 Step 4: Final test set prediction & pred.txt generation.
Desklib 5-fold ensemble + LSVC-Cfg9 backup.
"""

import json, os, sys, time, argparse
from datetime import datetime
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import matplotlib.font_manager as fm
import numpy as np; import pandas as pd
import torch; import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ── Config ──
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
TEST_PATH = BASE_DIR / "ai_generated_test.parquet"
CV_DIR = BASE_DIR / "outputs" / "exp8_step39_desklib_cv"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step4_final_prediction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
torch.manual_seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)

# Clean proxy
for _k in ['https_proxy','http_proxy','all_proxy','ALL_PROXY','HTTPS_PROXY','HTTP_PROXY']:
    os.environ.pop(_k, None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ── Font ──
fp = Path.home() / ".fonts" / "msyh.ttc"
if fp.exists():
    fm.fontManager.addfont(str(fp))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
else:
    for n in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]:
        if n in {f.name for f in fm.fontManager.ttflist}:
            plt.rcParams["font.family"] = n; break
plt.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════════════════════════════════════════
# Desklib model loading (same as Step 3.8/3.9)
# ═══════════════════════════════════════════════════════════════
def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("desklib/ai-text-detector-v1.01", trust_remote_code=True)


def encode_headtail512(texts, tok, max_length=512):
    """head-tail encoding: first half + last half, total <= 512 tokens."""
    enc = tok(texts, padding=False, truncation=False, return_attention_mask=False)
    results_ids, results_mask = [], []
    for ids in enc["input_ids"]:
        core = ids[1:-1]  # remove CLS, SEP
        half = (max_length - 2) // 2
        if len(core) <= max_length - 2:
            selected = core
        else:
            selected = core[:half] + core[-half:]
        new_ids = [ids[0]] + selected + [ids[-1]]
        new_ids = new_ids[:max_length]
        pad_len = max_length - len(new_ids)
        results_ids.append(torch.tensor(new_ids + [0] * pad_len, dtype=torch.long))
        results_mask.append(torch.tensor([1] * len(new_ids) + [0] * pad_len, dtype=torch.long))
    return torch.stack(results_ids), torch.stack(results_mask)


class DesklibModel(nn.Module):
    """DeBERTa-v3-large encoder + mean pooling + Linear(1024,1)."""
    def __init__(self):
        super().__init__()
        from transformers import AutoConfig, DebertaV2Model
        mid = "desklib/ai-text-detector-v1.01"
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        snaps = list(cache_dir.glob(f"models--{mid.replace('/', '--')}/snapshots/*"))
        if not snaps: raise RuntimeError("No Desklib snapshot found")
        cfg = AutoConfig.from_pretrained(mid, trust_remote_code=True)
        self.encoder = DebertaV2Model(cfg)
        self.classifier = nn.Linear(cfg.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = out.mean(dim=1)  # mean pooling
        return self.classifier(pooled).squeeze(-1)


def load_fold_model(fold_id):
    """Load a Desklib fold checkpoint with weight remapping."""
    from safetensors.torch import load_file
    mid = "desklib/ai-text-detector-v1.01"
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snaps = list(cache_dir.glob(f"models--{mid.replace('/', '--')}/snapshots/*"))
    if not snaps: raise RuntimeError("No snapshot")
    ckpt_path = CV_DIR / "runs" / f"fold{fold_id}" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = DesklibModel()
    # Load best.pt (PyTorch checkpoint from Step 3.9)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"]
    # Remap keys if needed (model.encoder.* → encoder.*)
    new_state = {}
    missing, unexpected = [], []
    model_keys = set(model.state_dict().keys())
    for k, v in state.items():
        new_k = k
        if k.startswith("model."):
            new_k = k[6:]  # strip "model." prefix
        if new_k in model_keys:
            new_state[new_k] = v
        else:
            unexpected.append(k)
    for k in model_keys:
        if k not in new_state:
            missing.append(k)

    model.load_state_dict(new_state, strict=False)
    model.to(DEVICE)
    model.eval()
    return model, missing, unexpected


class TestDataset(Dataset):
    def __init__(self, texts, tok):
        self.texts = list(texts); self.tok = tok
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        ids, mask = encode_headtail512([self.texts[i]], self.tok)
        return ids[0], mask[0]


@torch.no_grad()
def predict_fold(model, loader, desc=""):
    """Return AI probabilities for a single fold."""
    model.eval()
    probs = []
    for ids, mask in tqdm(loader, desc=desc, unit="batch"):
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            logits = model(ids, attention_mask=mask)
        prob = torch.sigmoid(logits).float().cpu().numpy()
        if prob.ndim > 0:
            probs.extend(prob.tolist())
        else:
            probs.append(float(prob))
    return np.array(probs)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    print("=" * 60)
    print("实验8 Step 4: 最终测试集预测与 pred.txt 生成")
    print("=" * 60)
    print(f"Device: {DEVICE}  BF16: {USE_BF16}")

    # ── 1. Load data ──
    print("\n[1/8] 加载数据...")
    df_train = pd.read_parquet(TRAIN_PATH)
    df_test = pd.read_parquet(TEST_PATH)
    texts_test = df_test["text"].to_numpy(dtype=str, na_value="")
    texts_train = df_train["text"].to_numpy(dtype=str, na_value="")
    labels_train = df_train["generated"].to_numpy(dtype=int, na_value=0)
    n_test = len(texts_test)
    print(f"  训练集: {len(texts_train):,}  测试集: {n_test:,}")

    # ── 2. Desklib 5-fold ensemble inference ──
    print("\n[2/8] Desklib 5折 ensemble 推理...")
    tok = load_tokenizer()
    print(f"  Tokenizer loaded, vocab_size={tok.vocab_size}")
    test_ds = TestDataset(texts_test, tok)
    batch_size = 64
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    fold_probs = {}
    all_probs = np.zeros((5, n_test), dtype=np.float32)
    for fold_id in range(5):
        ckpt_path = CV_DIR / "runs" / f"fold{fold_id}" / "best.pt"
        print(f"\n  Fold {fold_id}: {ckpt_path}")
        model, missing, unexpected = load_fold_model(fold_id)
        print(f"    Missing keys: {len(missing)}  Unexpected: {len(unexpected)}")
        if missing:
            print(f"    WARNING: {missing[:5]}...")
        probs = predict_fold(model, test_loader, desc=f"  Fold {fold_id}")
        all_probs[fold_id] = probs
        fold_probs[fold_id] = probs.copy()
        del model; torch.cuda.empty_cache()
        print(f"    Prob range: [{probs.min():.6f}, {probs.max():.6f}]  mean={probs.mean():.4f}")

    # Ensemble
    mean_prob = all_probs.mean(axis=0)
    std_prob = all_probs.std(axis=0, ddof=1)

    # ── 3. Determine threshold ──
    print("\n[3/8] 确定阈值...")
    threshold_primary = 0.50
    threshold_source = "default_0.50"

    oof_th_path = CV_DIR / "threshold_search_oof.csv"
    oof_pred_path = CV_DIR / "oof_predictions.csv"
    if oof_th_path.exists():
        df_th = pd.read_csv(oof_th_path)
        best_row = df_th.loc[df_th["accuracy"].idxmax()]
        # Only use OOF threshold if it's based on complete data
        oof_df = pd.read_csv(oof_pred_path)
        valid_oof = oof_df[oof_df["fold_id"] >= 0]
        if len(valid_oof) >= 24000:  # at least 4 folds
            threshold_primary = float(best_row["threshold"])
            threshold_source = f"OOF_best_acc={best_row['accuracy']:.6f}"
        else:
            print(f"  OOF predictions incomplete ({len(valid_oof)}/30000 valid), using 0.50")
    else:
        print(f"  No OOF threshold file, using 0.50")

    print(f"  Primary threshold: {threshold_primary:.4f}  (source: {threshold_source})")

    # Predictions
    pred_primary = (mean_prob >= threshold_primary).astype(int)
    pred_050 = (mean_prob >= 0.5).astype(int)
    pred_vote = ((all_probs >= 0.5).sum(axis=0) >= 3).astype(int)

    # ── 4. Save Desklib predictions ──
    print("\n[4/8] 保存 Desklib 预测...")
    # pred.txt
    pred_path = OUTPUT_DIR / "pred.txt"
    with open(pred_path, "w") as f:
        for p in pred_primary:
            f.write(f"{p}\n")
    print(f"  pred.txt: {pred_path}  ({len(pred_primary)} lines)")

    # Backup copies
    for name, preds in [("pred_desklib_5fold_ensemble.txt", pred_primary),
                         ("pred_desklib_5fold_ensemble_th050.txt", pred_050)]:
        p = OUTPUT_DIR / name
        with open(p, "w") as f:
            for v in preds: f.write(f"{v}\n")
        print(f"  {name}: {p}")

    # Probability CSV
    df_prob = pd.DataFrame({
        "sample_index": range(n_test),
        "text_length": [len(t) for t in texts_test],
        "fold0_ai_probability": all_probs[0],
        "fold1_ai_probability": all_probs[1],
        "fold2_ai_probability": all_probs[2],
        "fold3_ai_probability": all_probs[3],
        "fold4_ai_probability": all_probs[4],
        "mean_ai_probability": mean_prob,
        "std_ai_probability": std_prob,
        "pred_primary_threshold": pred_primary,
        "pred_threshold_0_5": pred_050,
        "primary_threshold": threshold_primary,
    })
    df_prob.to_csv(OUTPUT_DIR / "test_probabilities_desklib_5fold.csv", index=False)
    print(f"  test_probabilities_desklib_5fold.csv saved")

    # ── 5. Sanity checks ──
    print("\n[5/7] Sanity checks...")
    errors = []
    def check(cond, msg):
        if not cond: errors.append(msg); print(f"  ✗ {msg}")
        else: print(f"  ✓ {msg}")

    check(len(texts_test) == 20000, "测试集样本数=20000")
    lines = open(pred_path).read().strip().split("\n")
    check(len(lines) == 20000, f"pred.txt 行数=20000 (实际{len(lines)})")
    unique_vals = set(lines)
    check(unique_vals.issubset({"0", "1"}), f"pred.txt 只含0/1 (实际{unique_vals})")
    check("" not in lines, "pred.txt 无空行")
    for fi in range(5):
        check(np.all((all_probs[fi] >= 0) & (all_probs[fi] <= 1)),
              f"Fold {fi} 概率范围[0,1]")
    check(not np.any(np.isnan(mean_prob)), "mean_prob 无 NaN")
    check(np.all((mean_prob >= 0) & (mean_prob <= 1)), "mean_prob 范围[0,1]")

    # Label distributions
    n1_desk = int(pred_primary.sum()); n0_desk = n_test - n1_desk
    print(f"  Desklib (th={threshold_primary:.4f}): 0={n0_desk}, 1={n1_desk} ({n1_desk/n_test*100:.1f}%)")
    print(f"  Desklib (th=0.50):   0={n_test-pred_050.sum()}, 1={pred_050.sum()}")

    check(0.3 < n1_desk/n_test < 0.7, "Desklib 预测分布合理")

    if errors:
        print(f"\n  {len(errors)} 项检查失败!")
        with open(OUTPUT_DIR / "error_report.txt", "w") as f:
            for e in errors: f.write(f"{e}\n")

    # ── 6. Charts ──
    print("\n[6/7] 生成图表...")
    fig_dir = OUTPUT_DIR / "figures"
    DPI = 300

    # Chart 1: Desklib prediction distribution
    fig, ax = plt.subplots(figsize=(5.5, 4))
    cats = ["人工撰写（0）", "AI生成（1）"]
    counts = [n0_desk, n1_desk]
    colors = ["#4472C4", "#C0504D"]
    bars = ax.bar(cats, counts, color=colors, width=0.4, edgecolor="white")
    for b, v in zip(bars, counts):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+n_test*0.005,
                f"{v:,}\n({v/n_test*100:.1f}%)", ha="center", fontsize=11, fontweight="bold")
    ax.set_title("测试集预测标签分布（Desklib 5折Ensemble）", fontsize=13, fontweight="bold")
    ax.set_ylabel("样本数", fontsize=11)
    ax.set_ylim(0, max(counts)*1.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.savefig(fig_dir/"test_prediction_distribution.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 2: AI probability histogram
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(mean_prob, bins=60, color="#5B9BD5", alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(threshold_primary, color="#C0504D", linestyle="--", linewidth=1.5,
               label=f"阈值={threshold_primary:.2f}")
    ax.set_title("测试集AI概率分布（Desklib 5折Ensemble）", fontsize=13, fontweight="bold")
    ax.set_xlabel("AI概率", fontsize=11)
    ax.set_ylabel("样本数", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.savefig(fig_dir/"test_probability_histogram.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  图表已保存到 figures/")

    # ── 7. Report ──
    print("\n" + "=" * 60)
    elapsed = time.time() - t0
    report_path = OUTPUT_DIR / "step4_final_prediction_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("Step 4: 最终测试集预测与 pred.txt 生成 — 报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"完成时间: {datetime.now()}\n")
        f.write(f"总耗时: {elapsed/60:.1f} 分钟\n\n")

        f.write("【主模型】Desklib 5折 Ensemble (head-tail-512, lr=1e-5)\n\n")

        f.write("【Checkpoint 路径】\n")
        for fi in range(5):
            f.write(f"  Fold {fi}: {CV_DIR}/runs/fold{fi}/best.pt\n")
        f.write("\n")

        f.write(f"【测试集样本数】{n_test:,}\n\n")
        f.write(f"【阈值来源】{threshold_source}\n")
        f.write(f"【Primary threshold】{threshold_primary:.6f}\n\n")

        f.write("【预测分布】\n")
        f.write(f"  Desklib 主提交 (th={threshold_primary:.4f}): 0={n0_desk}, 1={n1_desk} ({n1_desk/n_test*100:.2f}%)\n")
        f.write(f"  Desklib th=0.50 对照:            0={n_test-pred_050.sum()}, 1={pred_050.sum()}\n\n")
        f.write(f"  Vote (3/5):                       0={n_test-pred_vote.sum()}, 1={pred_vote.sum()}\n\n")

        f.write("【Sanity Check】\n")
        checks_passed = len(errors) == 0
        f.write(f"  {'✓ 全部通过' if checks_passed else f'✗ {len(errors)} 项失败'}\n")
        for e in errors: f.write(f"    - {e}\n")

        f.write(f"\n【输出文件】\n")
        for name in ["pred.txt", "pred_desklib_5fold_ensemble.txt",
                      "pred_desklib_5fold_ensemble_th050.txt",
                      "test_probabilities_desklib_5fold.csv"]:
            f.write(f"  {OUTPUT_DIR}/{name}\n")

        f.write(f"\n【最终推荐】主提交: pred.txt (Desklib 5折 Ensemble, th={threshold_primary:.4f})\n")

    print(f"Report: {report_path}")
    print(f"\nDone in {elapsed/60:.1f} min. pred.txt: {OUTPUT_DIR}/pred.txt")


if __name__ == "__main__":
    main()
