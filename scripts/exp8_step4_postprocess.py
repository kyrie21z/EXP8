"""
Step 4 post-processing: calibrated vote pred.txt + LSVC-Cfg9 backup.
"""
import numpy as np; import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import matplotlib.font_manager as fm
from datetime import datetime

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
TEST_PATH = BASE_DIR / "ai_generated_test.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step4_final_prediction"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
DPI = 300

# Font
fp = Path.home() / ".fonts" / "msyh.ttc"
if fp.exists():
    fm.fontManager.addfont(str(fp))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
plt.rcParams["axes.unicode_minus"] = False

# Load data
print("Loading data...")
df_train = pd.read_parquet(TRAIN_PATH)
df_test = pd.read_parquet(TEST_PATH)
texts_train = df_train["text"].to_numpy(dtype=str, na_value="")
labels_train = df_train["generated"].to_numpy(dtype=int, na_value=0)
texts_test = df_test["text"].to_numpy(dtype=str, na_value="")
n_test = len(texts_test)

# Load Desklib probabilities
df_prob = pd.read_csv(OUTPUT_DIR / "test_probabilities_desklib_5fold.csv")

# Per-fold calibrated thresholds from CV
fold_ths = {0: 0.50, 1: 0.71, 2: 0.78, 3: 0.87, 4: 0.35}

# Per-fold predictions with calibrated thresholds
per_fold_preds = {}
for fi, th in fold_ths.items():
    col = f'fold{fi}_ai_probability'
    per_fold_preds[fi] = (df_prob[col] >= th).astype(int)

# Majority vote
preds_matrix = np.column_stack([per_fold_preds[i] for i in range(5)])
desklib_preds = (preds_matrix.sum(axis=1) >= 3).astype(int)
n1 = desklib_preds.sum(); n0 = n_test - n1
print(f"Desklib calibrated vote: 0={n0} ({n0/n_test*100:.1f}%), 1={n1} ({n1/n_test*100:.1f}%)")

# Write pred.txt
with open(OUTPUT_DIR / "pred.txt", "w") as f:
    for p in desklib_preds: f.write(f"{p}\n")
with open(OUTPUT_DIR / "pred_desklib_5fold_ensemble.txt", "w") as f:
    for p in desklib_preds: f.write(f"{p}\n")
print("pred.txt updated with calibrated majority vote")

# ================================================================
# LSVC-Cfg9 on full training data
# ================================================================
print("\nTraining LSVC-Cfg9 on full 30,000 samples...")
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3), max_features=200000,
        min_df=2, max_df=0.95, sublinear_tf=True)),
    ("clf", LinearSVC(C=2.0, random_state=RANDOM_STATE, max_iter=5000)),
])
pipe.fit(texts_train, labels_train)
lsvc_preds = pipe.predict(texts_test).astype(int)
lsvc_decision = pipe.decision_function(texts_test)
n1_lsvc = lsvc_preds.sum(); n0_lsvc = n_test - n1_lsvc
print(f"LSVC-Cfg9: 0={n0_lsvc} ({n0_lsvc/n_test*100:.1f}%), 1={n1_lsvc} ({n1_lsvc/n_test*100:.1f}%)")

# Save LSVC backup
with open(OUTPUT_DIR / "pred_lsvc_cfg9_backup.txt", "w") as f:
    for p in lsvc_preds: f.write(f"{p}\n")
pd.DataFrame({
    "sample_index": range(n_test),
    "lsvc_pred": lsvc_preds, "lsvc_decision_score": lsvc_decision,
}).to_csv(OUTPUT_DIR / "lsvc_test_predictions.csv", index=False)

# ================================================================
# Comparison
# ================================================================
agree = (desklib_preds == lsvc_preds).astype(int)
agree_rate = agree.mean()
n_disagree = int((~agree.astype(bool)).sum())
print(f"Agreement: {agree_rate*100:.2f}%  Disagree: {n_disagree}")

df_comp = pd.DataFrame({
    "sample_index": range(n_test),
    "desklib_pred": desklib_preds,
    "lsvc_pred": lsvc_preds,
    "agree": agree,
    "mean_ai_probability": df_prob["mean_ai_probability"],
    "lsvc_decision_score": lsvc_decision,
    "text_length": [len(t) for t in texts_test],
})
df_comp.to_csv(OUTPUT_DIR / "test_prediction_comparison.csv", index=False)

# ================================================================
# Charts
# ================================================================
# Chart 1: prediction distribution
fig, ax = plt.subplots(figsize=(6, 4.5))
cats = ["人工撰写（0）", "AI生成（1）"]
counts = [n0, n1]; colors = ["#4472C4", "#C0504D"]
bars = ax.bar(cats, counts, color=colors, width=0.4, edgecolor="white")
for b, v in zip(bars, counts):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+n_test*0.005,
            f"{v:,}\n({v/n_test*100:.1f}%)", ha="center", fontsize=12, fontweight="bold")
ax.set_title("测试集预测标签分布（Desklib 5折校准投票）", fontsize=14, fontweight="bold")
ax.set_ylabel("样本数", fontsize=12)
ax.set_ylim(0, max(counts)*1.2)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(FIG_DIR/"test_prediction_distribution.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 2: probability histogram
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df_prob["mean_ai_probability"], bins=60, color="#5B9BD5", alpha=0.75, edgecolor="white", linewidth=0.3)
ax.axvline(0.5, color="#C0504D", linestyle="--", linewidth=1.5, label="阈值=0.50")
ax.set_title("测试集AI概率分布（Desklib 5折均值）", fontsize=14, fontweight="bold")
ax.set_xlabel("AI概率", fontsize=12); ax.set_ylabel("样本数", fontsize=12)
ax.legend(fontsize=10)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.savefig(FIG_DIR/"test_probability_histogram.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 3: agreement
fig, ax = plt.subplots(figsize=(5.5, 4))
al = ["一致", "分歧"]
ac = [int(agree.sum()), n_disagree]
ax.bar(al, ac, color=["#5B9BD5", "#ED7D31"], width=0.4, edgecolor="white")
for b, v in zip(ax.patches, ac):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+n_test*0.005,
            f"{v:,}\n({v/n_test*100:.1f}%)", ha="center", fontsize=12, fontweight="bold")
ax.set_title("Desklib 与 LSVC-Cfg9 预测一致性", fontsize=14, fontweight="bold")
ax.set_ylabel("样本数", fontsize=12); ax.set_ylim(0, max(ac)*1.2)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(FIG_DIR/"desklib_lsvc_agreement.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ================================================================
# Report
# ================================================================
with open(OUTPUT_DIR / "step4_final_prediction_report.txt", "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("Step 4: 最终测试集预测 — 完整报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"时间: {datetime.now()}\n\n")

    f.write("【主模型】Desklib 5折校准投票\n")
    f.write("  - 编码: head-tail-512, lr=1e-5, BF16\n")
    f.write("  - 集成方式: 各折使用CV最优阈值 → 5折多数投票 (≥3/5)\n\n")

    f.write("【备用模型】LSVC-Cfg9 (全量30K训练)\n")
    f.write("  - TF-IDF word ngram(1,3) max_features=200K + LinearSVC C=2.0\n\n")

    f.write("【各折 CV 最优阈值】\n")
    for fi, th in fold_ths.items():
        f.write(f"  Fold {fi}: th={th:.2f}\n")
    f.write("\n")

    f.write(f"【预测分布】\n")
    f.write(f"  Desklib 校准投票:  0={n0:,} ({n0/n_test*100:.2f}%)  1={n1:,} ({n1/n_test*100:.2f}%)\n")
    f.write(f"  LSVC-Cfg9:         0={n0_lsvc:,} ({n0_lsvc/n_test*100:.2f}%)  1={n1_lsvc:,} ({n1_lsvc/n_test*100:.2f}%)\n\n")
    f.write(f"  一致率: {agree_rate*100:.2f}%  分歧样本: {n_disagree}\n\n")

    f.write("【文件】\n")
    for name in ["pred.txt", "pred_desklib_5fold_ensemble.txt",
                  "pred_lsvc_cfg9_backup.txt",
                  "test_probabilities_desklib_5fold.csv",
                  "test_prediction_comparison.csv"]:
        f.write(f"  {OUTPUT_DIR}/{name}\n")

    f.write(f"\n【推荐】pred.txt (Desklib 5折校准投票)\n")

print(f"\nReport updated: {OUTPUT_DIR}/step4_final_prediction_report.txt")
print("Done.")
