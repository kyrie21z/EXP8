"""
Step 4.4: LSVC-Cfg9 5-fold internal consistency analysis.
StratifiedKFold training → per-fold test predictions → ensemble & comparison.
"""
import numpy as np; import pandas as pd
from pathlib import Path; from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import matplotlib.font_manager as fm

np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step44_lsvc_internal_consistency"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(exist_ok=True)
STEP4_DIR = BASE_DIR / "outputs" / "exp8_step4_final_prediction"
DPI = 300
N_FOLDS = 5

# Font
fp = Path.home() / ".fonts" / "msyh.ttc"
if fp.exists():
    fm.fontManager.addfont(str(fp))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
plt.rcParams["axes.unicode_minus"] = False

# ── Load data ──
print("Loading data...")
df_train = pd.read_parquet(BASE_DIR / "ai_generated_train.parquet")
df_test = pd.read_parquet(BASE_DIR / "ai_generated_test.parquet")
texts_train = df_train["text"].to_numpy(dtype=str, na_value="")
labels_train = df_train["generated"].to_numpy(dtype=int, na_value=0)
texts_test = df_test["text"].to_numpy(dtype=str, na_value="")
n_test = len(texts_test); n_train = len(texts_train)

# Load existing predictions
desklib_preds = np.array([int(l.strip()) for l in
    open(STEP4_DIR / "pred_desklib_5fold_ensemble.txt").readlines() if l.strip()])
lsvc_full_preds = np.array([int(l.strip()) for l in
    open(STEP4_DIR / "pred_lsvc_cfg9_backup.txt").readlines() if l.strip()])

print(f"  Train: {n_train:,}  Test: {n_test:,}")

# ── LSVC-Cfg9 5-fold CV ──
print("\nTraining LSVC-Cfg9 5-fold...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_preds = np.zeros((N_FOLDS, n_test), dtype=int)
fold_scores = np.zeros((N_FOLDS, n_test), dtype=np.float64)

for fi, (tr_idx, val_idx) in enumerate(skf.split(texts_train, labels_train)):
    X_tr, y_tr = texts_train[tr_idx], labels_train[tr_idx]
    print(f"  Fold {fi}: train={len(X_tr):,} val={len(val_idx):,}")

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 3), max_features=200000,
            min_df=2, max_df=0.95, sublinear_tf=True)),
        ("clf", LinearSVC(C=2.0, random_state=42, max_iter=5000)),
    ])
    pipe.fit(X_tr, y_tr)

    # Validate on held-out fold
    val_preds = pipe.predict(texts_train[val_idx])
    val_acc = (val_preds == labels_train[val_idx]).mean()
    print(f"    Val acc: {val_acc:.6f}")

    # Predict on full test set
    fold_preds[fi] = pipe.predict(texts_test).astype(int)
    fold_scores[fi] = pipe.decision_function(texts_test)

# Full-data LSVC
print("\nTraining full-data LSVC-Cfg9...")
pipe_full = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3), max_features=200000,
        min_df=2, max_df=0.95, sublinear_tf=True)),
    ("clf", LinearSVC(C=2.0, random_state=42, max_iter=5000)),
])
pipe_full.fit(texts_train, labels_train)
lsvc_full_new = pipe_full.predict(texts_test).astype(int)

# Verify against existing backup
match_full = (lsvc_full_new == lsvc_full_preds).sum()
print(f"  Full-data LSVC matches pred_lsvc_cfg9_backup.txt: {match_full}/{n_test} ({match_full/n_test*100:.2f}%)")

# ── Vote count ──
vote_count = fold_preds.sum(axis=0)
lsvc_vote_pred = (vote_count >= 3).astype(int)

# ── Pairwise agreement ──
print("\nComputing pairwise agreement...")
pairwise = np.zeros((5, 5))
for i in range(5):
    for j in range(5):
        pairwise[i, j] = (fold_preds[i] == fold_preds[j]).mean()

off_diag = pairwise[np.triu_indices(5, k=1)]
print(f"  Mean pairwise: {off_diag.mean()*100:.2f}%")
print(f"  Min: {off_diag.min()*100:.2f}%  Max: {off_diag.max()*100:.2f}%")
for i in range(5):
    for j in range(i+1, 5):
        print(f"    Fold {i} vs Fold {j}: {pairwise[i,j]*100:.2f}%")

# ── Consistency groups ──
strong = (vote_count == 0) | (vote_count == 5)
moderate = (vote_count == 1) | (vote_count == 4)
boundary = (vote_count == 2) | (vote_count == 3)

print(f"\n  Vote distribution:")
for vc in range(6):
    n = (vote_count == vc).sum()
    print(f"    vc={vc}: {n:>6} ({n/n_test*100:5.1f}%)")
print(f"  强一致: {strong.sum()} ({strong.sum()/n_test*100:.1f}%)")
print(f"  较强一致: {moderate.sum()} ({moderate.sum()/n_test*100:.1f}%)")
print(f"  边界: {boundary.sum()} ({boundary.sum()/n_test*100:.1f}%)")

# ── Decision score analysis ──
mean_score = fold_scores.mean(axis=0)
std_score = fold_scores.std(axis=0, ddof=1)
abs_mean_score = np.abs(mean_score)

text_lens = np.array([len(t) for t in texts_test])

# ── Save CSVs ──
print("\nSaving CSVs...")
df_folds = pd.DataFrame({
    "sample_index": range(n_test), "text_length": text_lens,
    "fold0_pred": fold_preds[0], "fold1_pred": fold_preds[1],
    "fold2_pred": fold_preds[2], "fold3_pred": fold_preds[3],
    "fold4_pred": fold_preds[4],
    "vote_count": vote_count, "lsvc_5fold_vote_pred": lsvc_vote_pred,
    "lsvc_full_pred": lsvc_full_new,
})
df_folds.to_csv(OUTPUT_DIR / "lsvc_fold_predictions.csv", index=False)

df_scores = pd.DataFrame({
    "sample_index": range(n_test),
    "fold0_score": fold_scores[0], "fold1_score": fold_scores[1],
    "fold2_score": fold_scores[2], "fold3_score": fold_scores[3],
    "fold4_score": fold_scores[4],
    "mean_decision_score": mean_score, "std_decision_score": std_score,
    "abs_mean_decision_score": abs_mean_score,
})
df_scores.to_csv(OUTPUT_DIR / "lsvc_fold_decision_scores.csv", index=False)

pd.DataFrame(pairwise,
    index=[f"Fold {i}" for i in range(5)],
    columns=[f"Fold {i}" for i in range(5)]
).to_csv(OUTPUT_DIR / "lsvc_pairwise_agreement.csv")

pd.DataFrame([
    {"vote_count": vc, "count": (vote_count == vc).sum(),
     "ratio": (vote_count == vc).sum()/n_test}
    for vc in range(6)
]).to_csv(OUTPUT_DIR / "lsvc_vote_count_distribution.csv", index=False)

# Consistency group stats
groups = [("强一致 (0/5)", strong), ("较强一致 (1/4)", moderate), ("边界样本 (2/3)", boundary)]
gs_rows = []
for gname, mask in groups:
    gs_rows.append({
        "group_name": gname, "count": mask.sum(), "ratio": mask.sum()/n_test,
        "mean_text_length": text_lens[mask].mean() if mask.sum() else np.nan,
        "median_text_length": np.median(text_lens[mask]) if mask.sum() else np.nan,
        "q1_text_length": np.percentile(text_lens[mask], 25) if mask.sum() else np.nan,
        "q3_text_length": np.percentile(text_lens[mask], 75) if mask.sum() else np.nan,
        "max_text_length": text_lens[mask].max() if mask.sum() else np.nan,
        "mean_std_decision_score": std_score[mask].mean(),
        "median_std_decision_score": np.median(std_score[mask]),
        "mean_abs_mean_decision_score": abs_mean_score[mask].mean(),
        "median_abs_mean_decision_score": np.median(abs_mean_score[mask]),
    })
pd.DataFrame(gs_rows).to_csv(OUTPUT_DIR / "lsvc_consistency_group_statistics.csv", index=False)

# LSVC vs Desklib comparison
df_vs = pd.DataFrame({
    "sample_index": range(n_test),
    "lsvc_5fold_vote_pred": lsvc_vote_pred,
    "lsvc_full_pred": lsvc_full_new,
    "desklib_vote_pred": desklib_preds,
    "lsvc_vote_vs_full_agree": (lsvc_vote_pred == lsvc_full_new).astype(int),
    "lsvc_vote_vs_desklib_agree": (lsvc_vote_pred == desklib_preds).astype(int),
    "lsvc_full_vs_desklib_agree": (lsvc_full_new == desklib_preds).astype(int),
    "text_length": text_lens,
})
df_vs.to_csv(OUTPUT_DIR / "lsvc_vs_desklib_comparison.csv", index=False)

# ═══════════════════════════════════════════════════════════
# CHARTS
# ═══════════════════════════════════════════════════════════
fig_dir = OUTPUT_DIR / "figures"
print("\nGenerating charts...")

# 1. Pairwise heatmap
fig, ax = plt.subplots(figsize=(6, 5.5))
im = ax.imshow(pairwise, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{pairwise[i,j]:.3f}", ha="center", va="center",
                fontsize=12, fontweight="bold",
                color="white" if pairwise[i,j] < 0.6 else "#1a1a1a")
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels([f"Fold {i}" for i in range(5)])
ax.set_yticklabels([f"Fold {i}" for i in range(5)])
ax.set_title("LSVC各折模型预测一致率", fontsize=14, fontweight="bold", pad=10)
cbar = fig.colorbar(im, ax=ax, shrink=0.85); cbar.set_label("一致率", fontsize=11)
fig.savefig(fig_dir/"lsvc_pairwise_agreement_heatmap.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 2. Vote count distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
vc_counts = [(vote_count == i).sum() for i in range(6)]
colors = ["#27AE60", "#5B9BD5", "#E67E22", "#E67E22", "#5B9BD5", "#27AE60"]
bars = ax.bar([str(i) for i in range(6)], vc_counts, color=colors, width=0.6, edgecolor="white")
for b, v in zip(bars, vc_counts):
    if v > 0:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+n_test*0.005,
                f"{v:,}\n({v/n_test*100:.1f}%)", ha="center", fontsize=10, fontweight="bold")
ax.set_title("LSVC 5折投票数量分布", fontsize=14, fontweight="bold")
ax.set_xlabel("AI投票数（5折中判定为AI生成的数量）", fontsize=11)
ax.set_ylabel("样本数", fontsize=11)
ax.set_ylim(0, max(vc_counts)*1.2)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(fig_dir/"lsvc_vote_count_distribution.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 3. Consistency group ratio
fig, ax = plt.subplots(figsize=(5.5, 4))
g_names = ["强一致\n(0或5票)", "较强一致\n(1或4票)", "边界样本\n(2或3票)"]
g_counts = [strong.sum(), moderate.sum(), boundary.sum()]
g_colors = ["#27AE60", "#5B9BD5", "#E74C3C"]
wedges, texts, autotexts = ax.pie(g_counts, labels=g_names, colors=g_colors,
    autopct="%1.1f%%", startangle=90, explode=(0.02, 0.02, 0.05),
    textprops={"fontsize": 11})
for at in autotexts: at.set_fontweight("bold"); at.set_fontsize(12)
ax.set_title("LSVC投票一致性分组比例", fontsize=14, fontweight="bold")
fig.savefig(fig_dir/"lsvc_consistency_group_ratio.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 4. Decision score std by vote count
fig, ax = plt.subplots(figsize=(7, 4.5))
vc_data = [std_score[vote_count == i] for i in range(6)]
bp = ax.boxplot(vc_data, tick_labels=[str(i) for i in range(6)], patch_artist=True,
                widths=0.5, showfliers=False, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a1a1a", markersize=6))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color); patch.set_alpha(0.4)
ax.set_title("不同投票数下的LSVC决策分数波动", fontsize=14, fontweight="bold")
ax.set_xlabel("AI投票数", fontsize=11)
ax.set_ylabel("5折decision score标准差", fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(fig_dir/"lsvc_score_std_by_vote_count.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 5. Text length by consistency group
fig, ax = plt.subplots(figsize=(6.5, 4.5))
gl = [text_lens[strong], text_lens[moderate], text_lens[boundary]]
bp = ax.boxplot(gl, tick_labels=["强一致", "较强一致", "边界样本"], patch_artist=True,
                widths=0.5, showfliers=False, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a1a1a", markersize=6))
for patch, color in zip(bp["boxes"], g_colors):
    patch.set_facecolor(color); patch.set_alpha(0.4)
ax.set_title("不同一致性样本的文本长度分布", fontsize=14, fontweight="bold")
ax.set_xlabel("一致性分组", fontsize=11)
ax.set_ylabel("文本长度（字符数）", fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(fig_dir/"lsvc_text_length_by_consistency_group.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 6. LSVC vs Desklib agreement bar
fig, ax = plt.subplots(figsize=(7, 4.5))
agree_labels = [
    "LSVC 5折投票\nvs LSVC全量",
    "LSVC全量\nvs Desklib",
    "LSVC 5折投票\nvs Desklib",
]
agree_rates = [
    (lsvc_vote_pred == lsvc_full_new).mean() * 100,
    (lsvc_full_new == desklib_preds).mean() * 100,
    (lsvc_vote_pred == desklib_preds).mean() * 100,
]
bars = ax.barh(agree_labels, agree_rates, color=["#5B9BD5", "#E67E22", "#27AE60"], height=0.5)
for b, v in zip(bars, agree_rates):
    ax.text(b.get_width() + 1, b.get_y() + b.get_height()/2, f"{v:.2f}%",
            va="center", fontsize=12, fontweight="bold")
ax.set_title("LSVC与Desklib预测一致性对比", fontsize=14, fontweight="bold")
ax.set_xlabel("一致率 (%)", fontsize=11)
ax.set_xlim(0, 110)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.3, linestyle="--")
fig.savefig(fig_dir/"lsvc_vs_desklib_agreement_bar.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("  Charts saved.")

# ═══════════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════════
report = OUTPUT_DIR / "step44_lsvc_internal_consistency_report.txt"
with open(report, "w", encoding="utf-8") as f:
    def w(s): f.write(s + "\n"); print(s)
    w("=" * 60)
    w("Step 4.4: LSVC-Cfg9 5折模型内部一致性分析报告")
    w("=" * 60)
    w(f"\n时间: {datetime.now()}")
    w("\n【配置】TF-IDF word ngram(1,3) max_features=200K + LinearSVC C=2.0")
    w(f"【CV】StratifiedKFold n_splits=5 shuffle=True random_state=42")

    w(f"\n【复现全量LSVC】{match_full}/{n_test} 匹配 pred_lsvc_cfg9_backup.txt")

    w("\n【Pairwise 一致率矩阵】")
    w(f"{'':>10}  Fold0  Fold1  Fold2  Fold3  Fold4")
    for i in range(5):
        row = " ".join(f"{pairwise[i,j]:.4f}" for j in range(5))
        w(f"  Fold{i}   {row}")
    w(f"  平均: {off_diag.mean()*100:.2f}%  最低: {off_diag.min()*100:.2f}%  最高: {off_diag.max()*100:.2f}%")

    w("\n【投票数量分布】")
    for vc in range(6):
        n = (vote_count == vc).sum()
        w(f"  vote={vc}: {n:>6,} ({n/n_test*100:5.1f}%)")
    w(f"  强一致: {strong.sum():>6,} ({strong.sum()/n_test*100:5.1f}%)")
    w(f"  较强一致: {moderate.sum():>6,} ({moderate.sum()/n_test*100:5.1f}%)")
    w(f"  边界样本: {boundary.sum():>6,} ({boundary.sum()/n_test*100:5.1f}%)")

    w("\n【Decision Score 稳定性】")
    w(f"  {'vote':<6}{'mean_std':>12}{'med_std':>10}{'mean_abs':>10}{'med_abs':>10}{'n':>7}")
    for vc in range(6):
        mask = vote_count == vc
        if mask.sum() == 0: continue
        w(f"  {vc:<6}{std_score[mask].mean():>12.4f}{np.median(std_score[mask]):>10.4f}"
          f"{abs_mean_score[mask].mean():>10.4f}{np.median(abs_mean_score[mask]):>10.4f}"
          f"{mask.sum():>7}")

    w("\n【文本长度分析】")
    for _, r in pd.DataFrame(gs_rows).iterrows():
        w(f"  {r['group_name']:<16} n={int(r['count']):>5} "
          f"len_mean={r['mean_text_length']:.0f} len_med={r['median_text_length']:.0f} "
          f"Q1={r['q1_text_length']:.0f} Q3={r['q3_text_length']:.0f}")

    w("\n【LSVC vs Desklib 一致性】")
    w(f"  LSVC 5折投票 vs LSVC 全量: {(lsvc_vote_pred==lsvc_full_new).mean()*100:.2f}%")
    w(f"  LSVC 全量 vs Desklib 校准投票: {(lsvc_full_new==desklib_preds).mean()*100:.2f}%")
    w(f"  LSVC 5折投票 vs Desklib 校准投票: {(lsvc_vote_pred==desklib_preds).mean()*100:.2f}%")

    w("\n【结论】")
    if off_diag.mean() > 0.85:
        w(f"  LSVC-Cfg9 5折模型高度一致（平均pairwise {off_diag.mean()*100:.1f}%）")
    else:
        w(f"  LSVC-Cfg9 5折模型较一致（平均pairwise {off_diag.mean()*100:.1f}%）")
    w(f"  强一致+较强一致: {(strong.sum()+moderate.sum())/n_test*100:.1f}%")
    w(f"  边界样本: {boundary.sum()/n_test*100:.1f}%")

    if off_diag.mean() > 0.80:
        w("  ✓ 建议 LSVC-Cfg9 全量模型作为主提交")
    else:
        w("  LSVC 一致性优于 Desklib (43.3%)，但仍有改进空间")

print(f"\nDone. Report: {report}")
