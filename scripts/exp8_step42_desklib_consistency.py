"""
Step 4.2: Desklib 5-fold internal consistency analysis.
No retraining. Diagnostic charts + report.
"""
import numpy as np; import pandas as pd
from pathlib import Path
from datetime import datetime
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import matplotlib.font_manager as fm
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step4_final_prediction"
ANALYSIS_DIR = OUTPUT_DIR / "desklib_internal_consistency"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DPI = 300

# Font
fp = Path.home() / ".fonts" / "msyh.ttc"
if fp.exists():
    fm.fontManager.addfont(str(fp))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
plt.rcParams["axes.unicode_minus"] = False

# ── Load data ──
print("Loading data...")
df = pd.read_csv(OUTPUT_DIR / "test_probabilities_desklib_5fold.csv")
desk_preds = np.array([int(l.strip()) for l in open(OUTPUT_DIR / "pred_desklib_5fold_ensemble.txt").readlines() if l.strip()])

FOLD_THS = {0: 0.50, 1: 0.71, 2: 0.78, 3: 0.87, 4: 0.35}
FOLD_NAMES = [f"Fold {i}" for i in range(5)]

# ── 1. Generate fold-level predictions ──
print("Generating fold-level predictions...")
fold_preds = {}
for fi, th in FOLD_THS.items():
    fold_preds[fi] = (df[f'fold{fi}_ai_probability'].values >= th).astype(int)

vote_count = sum(fold_preds[i] for i in range(5))
calibrated_vote = (vote_count >= 3).astype(int)

# Verify
matches = (calibrated_vote == desk_preds).sum()
if matches == 20000:
    print("  ✓ Calibrated vote matches pred_desklib_5fold_ensemble.txt (20000/20000)")
else:
    print(f"  ⚠ MISMATCH: {matches}/20000 match ({(20000-matches)} differ)")

# Save fold-level predictions
df_folds = pd.DataFrame({
    "sample_index": range(20000),
    "text_length": df["text_length"],
    "fold0_pred": fold_preds[0], "fold1_pred": fold_preds[1],
    "fold2_pred": fold_preds[2], "fold3_pred": fold_preds[3],
    "fold4_pred": fold_preds[4],
    "vote_count": vote_count,
    "calibrated_vote_pred": calibrated_vote,
    "mean_ai_probability": df["mean_ai_probability"],
    "std_ai_probability": df["std_ai_probability"],
})
df_folds.to_csv(ANALYSIS_DIR / "fold_level_predictions.csv", index=False)
print("  fold_level_predictions.csv saved")

# ── 2. Pairwise agreement matrix ──
print("\nComputing pairwise agreement...")
pairwise = np.zeros((5, 5))
for i in range(5):
    for j in range(5):
        pairwise[i, j] = (fold_preds[i] == fold_preds[j]).mean()

# Save matrix
df_pair = pd.DataFrame(pairwise, index=FOLD_NAMES, columns=FOLD_NAMES)
df_pair.to_csv(ANALYSIS_DIR / "fold_pairwise_agreement.csv")
print("  fold_pairwise_agreement.csv saved")

# Off-diagonal stats
off_diag = pairwise[np.triu_indices(5, k=1)]
print(f"  Mean pairwise agreement: {off_diag.mean()*100:.2f}%")
print(f"  Min: {off_diag.min()*100:.2f}%  Max: {off_diag.max()*100:.2f}%")
for i in range(5):
    for j in range(i+1, 5):
        print(f"    Fold {i} vs Fold {j}: {pairwise[i,j]*100:.2f}%")

# ── 3. Vote count distribution ──
print("\nComputing vote count distribution...")
vc_dist = pd.Series(vote_count).value_counts().sort_index()
df_vc = pd.DataFrame({
    "vote_count": vc_dist.index,
    "count": vc_dist.values,
    "ratio": vc_dist.values / 20000,
})
df_vc.to_csv(ANALYSIS_DIR / "vote_count_distribution.csv", index=False)

strong = (vote_count == 0) | (vote_count == 5)
moderate = (vote_count == 1) | (vote_count == 4)
boundary = (vote_count == 2) | (vote_count == 3)

print(f"  Vote distribution:")
for vc in range(6):
    n = (vote_count == vc).sum()
    print(f"    vote_count={vc}: {n:>6} ({n/20000*100:5.1f}%)")
print(f"  强一致 (0/5): {strong.sum()} ({strong.sum()/20000*100:.1f}%)")
print(f"  较强一致 (1/4): {moderate.sum()} ({moderate.sum()/20000*100:.1f}%)")
print(f"  边界样本 (2/3): {boundary.sum()} ({boundary.sum()/20000*100:.1f}%)")

# ── 4. Uncertainty analysis ──
print("\nComputing uncertainty by vote count...")
unc_stats = []
for vc in range(6):
    mask = vote_count == vc
    s = df["std_ai_probability"][mask]
    unc_stats.append({
        "vote_count": vc, "count": mask.sum(),
        "mean_std_prob": s.mean(), "median_std_prob": s.median(),
    })
df_unc = pd.DataFrame(unc_stats)
print("\n  Vote count → mean std prob:")
for _, r in df_unc.iterrows():
    print(f"    vc={int(r['vote_count'])}: mean_std={r['mean_std_prob']:.6f}  median_std={r['median_std_prob']:.6f}  n={int(r['count'])}")

# ── 5. Text length analysis ──
print("\nComputing text length by consistency group...")
groups = [
    ("强一致 (0/5)", strong),
    ("较强一致 (1/4)", moderate),
    ("边界样本 (2/3)", boundary),
]
group_stats = []
for gname, mask in groups:
    lens = df_folds["text_length"][mask]
    s = df_folds["std_ai_probability"][mask]
    group_stats.append({
        "group_name": gname, "count": mask.sum(),
        "ratio": mask.sum() / 20000,
        "mean_text_length": lens.mean(),
        "median_text_length": lens.median(),
        "q1_text_length": lens.quantile(0.25),
        "q3_text_length": lens.quantile(0.75),
        "max_text_length": lens.max(),
        "mean_std_ai_probability": s.mean(),
        "median_std_ai_probability": s.median(),
    })
df_groups = pd.DataFrame(group_stats)
df_groups.to_csv(ANALYSIS_DIR / "consistency_group_statistics.csv", index=False)
print("  consistency_group_statistics.csv saved")
for _, r in df_groups.iterrows():
    print(f"    {r['group_name']}: n={int(r['count'])} ({r['ratio']*100:.1f}%) "
          f"len_mean={r['mean_text_length']:.0f} len_median={r['median_text_length']:.0f} "
          f"std_mean={r['mean_std_ai_probability']:.6f}")

# ═══════════════════════════════════════════════════════════
# CHARTS
# ═══════════════════════════════════════════════════════════
print("\nGenerating charts...")

# 1. Pairwise agreement heatmap
fig, ax = plt.subplots(figsize=(6, 5.5))
im = ax.imshow(pairwise, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{pairwise[i,j]:.3f}", ha="center", va="center",
                fontsize=12, fontweight="bold",
                color="white" if pairwise[i,j] < 0.6 else "#1a1a1a")
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels(FOLD_NAMES); ax.set_yticklabels(FOLD_NAMES)
ax.set_title("Desklib各折模型预测一致率", fontsize=14, fontweight="bold", pad=10)
cbar = fig.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label("一致率", fontsize=11)
fig.savefig(ANALYSIS_DIR/"fold_pairwise_agreement_heatmap.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 2. Vote count distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
vc_labels = [str(i) for i in range(6)]
vc_counts = [(vote_count == i).sum() for i in range(6)]
colors = ["#2E86C1"] * 3 + ["#E67E22"] * 2 + ["#2E86C1"]
bars = ax.bar(vc_labels, vc_counts, color=colors, width=0.6, edgecolor="white")
for b, v in zip(bars, vc_counts):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+200, f"{v:,}\n({v/20000*100:.1f}%)",
            ha="center", fontsize=10, fontweight="bold")
ax.set_title("Desklib 5折投票数量分布", fontsize=14, fontweight="bold")
ax.set_xlabel("AI投票数（5折中判定为AI生成的数量）", fontsize=11)
ax.set_ylabel("样本数", fontsize=11)
ax.set_ylim(0, max(vc_counts)*1.2)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(ANALYSIS_DIR/"vote_count_distribution.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 3. Consistency group ratio (donut or bar)
fig, ax = plt.subplots(figsize=(5.5, 4))
g_names = ["强一致\n(0或5票)", "较强一致\n(1或4票)", "边界样本\n(2或3票)"]
g_counts = [strong.sum(), moderate.sum(), boundary.sum()]
g_colors = ["#27AE60", "#5B9BD5", "#E74C3C"]
wedges, texts, autotexts = ax.pie(g_counts, labels=g_names, colors=g_colors,
    autopct="%1.1f%%", startangle=90, explode=(0.02, 0.02, 0.05),
    textprops={"fontsize": 11})
for at in autotexts: at.set_fontweight("bold"); at.set_fontsize(12)
ax.set_title("Desklib投票一致性分组比例", fontsize=14, fontweight="bold")
fig.savefig(ANALYSIS_DIR/"consistency_group_ratio.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 4. Std probability by vote count (boxplot)
fig, ax = plt.subplots(figsize=(7, 4.5))
vc_data = [df["std_ai_probability"][vote_count == i].values for i in range(6)]
bp = ax.boxplot(vc_data, tick_labels=vc_labels, patch_artist=True, widths=0.5,
                showfliers=False, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a1a1a", markersize=6))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color); patch.set_alpha(0.5)
ax.set_title("不同投票数下的概率波动", fontsize=14, fontweight="bold")
ax.set_xlabel("AI投票数", fontsize=11)
ax.set_ylabel("5折AI概率标准差", fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(ANALYSIS_DIR/"std_probability_by_vote_count.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# 5. Text length by consistency group (boxplot)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
gl = [df_folds["text_length"][strong].values,
      df_folds["text_length"][moderate].values,
      df_folds["text_length"][boundary].values]
bp = ax.boxplot(gl, tick_labels=["强一致", "较强一致", "边界样本"], patch_artist=True, widths=0.5,
                showfliers=False, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a1a1a", markersize=6))
for patch, color in zip(bp["boxes"], g_colors):
    patch.set_facecolor(color); patch.set_alpha(0.4)
ax.set_title("不同一致性样本的文本长度分布", fontsize=14, fontweight="bold")
ax.set_xlabel("一致性分组", fontsize=11)
ax.set_ylabel("文本长度（字符数）", fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")
fig.savefig(ANALYSIS_DIR/"text_length_by_consistency_group.png", dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("  Charts saved.")

# ═══════════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════════
print("\nWriting report...")
report = ANALYSIS_DIR / "step42_desklib_internal_consistency_report.txt"
with open(report, "w", encoding="utf-8") as f:
    def w(s): f.write(s + "\n"); print(s)

    w("=" * 60)
    w("Step 4.2: Desklib 5折模型内部一致性分析报告")
    w("=" * 60)
    w(f"\n时间: {datetime.now()}\n")

    w("【目的】分析5个Desklib fold模型在测试集上预测的一致性与稳定性\n")

    w("【各折CV最优阈值】")
    for fi, th in FOLD_THS.items():
        w(f"  Fold {fi}: th={th:.2f}")

    w(f"\n【复现校准投票】{matches}/20000 匹配 pred_desklib_5fold_ensemble.txt")

    w("\n【Pairwise 一致率矩阵】")
    w(f"{'':>10}  Fold0  Fold1  Fold2  Fold3  Fold4")
    for i in range(5):
        row = " ".join(f"{pairwise[i,j]:.4f}" for j in range(5))
        w(f"  Fold{i}   {row}")
    w(f"\n  平均 pairwise: {off_diag.mean()*100:.2f}%")
    w(f"  最低: {off_diag.min()*100:.2f}%  (Fold {off_diag.argmin()//4} vs Fold {off_diag.argmin()%4+1})")
    w(f"  最高: {off_diag.max()*100:.2f}%")

    w("\n【投票数量分布】")
    for vc in range(6):
        n = (vote_count == vc).sum()
        w(f"  vote={vc}: {n:>6,} ({n/20000*100:5.1f}%)")
    w(f"  强一致 (0/5):    {strong.sum():>6,} ({strong.sum()/20000*100:5.1f}%)")
    w(f"  较强一致 (1/4):  {moderate.sum():>6,} ({moderate.sum()/20000*100:5.1f}%)")
    w(f"  边界样本 (2/3):  {boundary.sum():>6,} ({boundary.sum()/20000*100:5.1f}%)")

    w("\n【概率不确定性分析】")
    w(f"  {'vote_count':<12}{'mean_std':>12}{'median_std':>12}{'count':>8}")
    for _, r in df_unc.iterrows():
        w(f"  {int(r['vote_count']):<12}{r['mean_std_prob']:>12.6f}{r['median_std_prob']:>12.6f}{int(r['count']):>8}")

    w("\n【文本长度分析】")
    w(f"  {'group':<16}{'n':>7}{'mean_len':>10}{'median_len':>10}{'Q1':>8}{'Q3':>8}{'max':>8}")
    for _, r in df_groups.iterrows():
        w(f"  {r['group_name']:<16}{int(r['count']):>7}{r['mean_text_length']:>10.0f}"
          f"{r['median_text_length']:>10.0f}{r['q1_text_length']:>8.0f}"
          f"{r['q3_text_length']:>8.0f}{r['max_text_length']:>8.0f}")

    w("\n【结论】")
    if off_diag.mean() > 0.80:
        w(f"  Desklib 5折模型预测高度一致（平均pairwise {off_diag.mean()*100:.1f}%），ensemble可靠。")
    elif off_diag.mean() > 0.60:
        w(f"  Desklib 5折模型预测中等一致（平均pairwise {off_diag.mean()*100:.1f}%），存在一定折间差异。")
    else:
        w(f"  ⚠ Desklib 5折模型预测一致性较低（平均pairwise {off_diag.mean()*100:.1f}%），各折行为差异显著。")

    w(f"  强一致/较强一致比例: {(strong.sum()+moderate.sum())/20000*100:.1f}%")
    w(f"  边界样本比例: {boundary.sum()/20000*100:.1f}%")

    boundary_len_diff = (df_groups.loc[2,'mean_text_length'] - df_groups.loc[0,'mean_text_length'])
    w(f"  边界样本 vs 强一致样本文本长度差异: {boundary_len_diff:+.0f} 字符")

    if abs(boundary_len_diff) < 200:
        w("  文本长度与预测一致性无显著关联")
    else:
        w(f"  边界样本文本{'更长' if boundary_len_diff > 0 else '更短'}，可能存在截断效应")

    w(f"\n【建议】")
    if off_diag.mean() < 0.70:
        w("  Desklib 5折间一致性偏低，校准投票结果可能对单一fold敏感。")
        w("  建议优先使用 LSVC-Cfg9 作为主提交。")
    else:
        w("  可继续使用当前校准投票 pred.txt 作为主提交。")

print(f"\nReport: {report}")
print("Done.")
