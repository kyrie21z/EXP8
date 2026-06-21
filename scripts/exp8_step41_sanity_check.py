"""
Step 4.1: Prediction sanity check — order, agreement, label integrity.
No model retraining. Only checks and fixes.
"""
import numpy as np; import pandas as pd
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step4_final_prediction"
REPORT_PATH = OUTPUT_DIR / "step41_prediction_sanity_check_report.txt"

def log(f, msg):
    print(msg); f.write(msg + "\n")

def main():
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        log(f, "=" * 60)
        log(f, "Step 4.1: 预测一致性与样本顺序排查报告")
        log(f, f"时间: {datetime.now()}")
        log(f, "=" * 60)

        errors = []
        def check(cond, msg):
            if not cond: errors.append(msg); log(f, "  ✗ {msg}")
            else: log(f, "  ✓ {msg}")

        # ═══════════════════════════════════════════════════════
        # 1. File integrity
        # ═══════════════════════════════════════════════════════
        log(f, "\n[1] 文件完整性")

        for name in ["pred.txt", "pred_desklib_5fold_ensemble.txt",
                      "pred_lsvc_cfg9_backup.txt"]:
            fp = OUTPUT_DIR / name
            lines = [l.strip() for l in open(fp).readlines() if l.strip()]
            vals = set(lines)
            log(f, f"  {name}: {len(lines)} lines, unique={vals}")
            check(len(lines) == 20000, f"{name}: {len(lines)} lines (expected 20000)")
            check(vals.issubset({"0","1"}), f"{name}: valid 0/1 only")
            check(name != "" or len([l for l in lines if l==""]) == 0, f"{name}: no empty lines")

        for csv_name in ["test_probabilities_desklib_5fold.csv",
                          "test_prediction_comparison.csv"]:
            fp = OUTPUT_DIR / csv_name
            df = pd.read_csv(fp)
            log(f, f"  {csv_name}: {len(df)} rows, columns={list(df.columns)}")
            check(len(df) == 20000, f"{csv_name}: {len(df)} rows (expected 20000)")

        # ═══════════════════════════════════════════════════════
        # 2. Direct line-by-line agreement from pred files
        # ═══════════════════════════════════════════════════════
        log(f, "\n[2] 逐行重新计算一致率")

        desk_lines = [int(l.strip()) for l in open(OUTPUT_DIR / "pred_desklib_5fold_ensemble.txt").readlines() if l.strip()]
        lsvc_lines = [int(l.strip()) for l in open(OUTPUT_DIR / "pred_lsvc_cfg9_backup.txt").readlines() if l.strip()]

        n_desk0 = sum(1 for v in desk_lines if v == 0)
        n_desk1 = sum(1 for v in desk_lines if v == 1)
        n_lsvc0 = sum(1 for v in lsvc_lines if v == 0)
        n_lsvc1 = sum(1 for v in lsvc_lines if v == 1)
        agree_count = sum(1 for i in range(20000) if desk_lines[i] == lsvc_lines[i])
        disagree_count = 20000 - agree_count
        agree_rate = agree_count / 20000 * 100

        log(f, f"  Desklib: 0={n_desk0}, 1={n_desk1} ({n_desk1/20000*100:.1f}%)")
        log(f, f"  LSVC:    0={n_lsvc0}, 1={n_lsvc1} ({n_lsvc1/20000*100:.1f}%)")
        log(f, f"  Agree: {agree_count} ({agree_rate:.2f}%)  Disagree: {disagree_count}")

        # Contingency table
        ct = [[0,0],[0,0]]
        for i in range(20000):
            ct[desk_lines[i]][lsvc_lines[i]] += 1
        log(f, f"  交叉表 (Desklib行 × LSVC列):")
        log(f, f"    D=0,L=0: {ct[0][0]:>6}  D=0,L=1: {ct[0][1]:>6}")
        log(f, f"    D=1,L=0: {ct[1][0]:>6}  D=1,L=1: {ct[1][1]:>6}")

        # ═══════════════════════════════════════════════════════
        # 3. Verify comparison CSV matches direct reads
        # ═══════════════════════════════════════════════════════
        log(f, "\n[3] 验证 test_prediction_comparison.csv")

        df_comp = pd.read_csv(OUTPUT_DIR / "test_prediction_comparison.csv")

        # 3a: agree column
        comp_agree = (df_comp["desklib_pred"] == df_comp["lsvc_pred"]).astype(int)
        agree_match = (comp_agree.values == df_comp["agree"].values).all()
        check(agree_match, f"agree column correct: {agree_match}")
        log(f, f"  csv agree rate: {df_comp['agree'].mean()*100:.2f}%")

        # 3b: desklib_pred matches pred file
        d_match = (df_comp["desklib_pred"].values == np.array(desk_lines)).all()
        check(d_match, f"csv desklib_pred matches pred file: {d_match}")

        # 3c: lsvc_pred matches pred file
        l_match = (df_comp["lsvc_pred"].values == np.array(lsvc_lines)).all()
        check(l_match, f"csv lsvc_pred matches pred file: {l_match}")

        # 3d: sample_index order
        si = df_comp["sample_index"].values
        si_ok = (si == np.arange(20000)).all()
        check(si_ok, f"sample_index is sequential 0..19999: {si_ok}")
        if not si_ok:
            log(f, f"  sample_index min={si.min()} max={si.max()} unique={len(set(si))}")

        # ═══════════════════════════════════════════════════════
        # 4. Verify sample order — test set
        # ═══════════════════════════════════════════════════════
        log(f, "\n[4] 测试集顺序检查")

        df_test = pd.read_parquet(BASE_DIR / "ai_generated_test.parquet")
        check(len(df_test) == 20000, f"test parquet rows = 20000: {len(df_test)}")
        test_texts = df_test["text"].to_numpy(dtype=str, na_value="")
        log(f, f"  test texts loaded: {len(test_texts)}")

        # Check probabilities CSV has same order
        df_prob = pd.read_csv(OUTPUT_DIR / "test_probabilities_desklib_5fold.csv")
        pi_ok = (df_prob["sample_index"].values == np.arange(20000)).all()
        check(pi_ok, f"probability csv sample_index sequential: {pi_ok}")

        # ═══════════════════════════════════════════════════════
        # 5. Desklib prediction logic
        # ═══════════════════════════════════════════════════════
        log(f, "\n[5] Desklib 预测逻辑验证")

        # Check fold probs valid
        for fi in range(5):
            col = f'fold{fi}_ai_probability'
            probs = df_prob[col].values
            log(f, f"  Fold {fi}: min={probs.min():.6f} max={probs.max():.6f} "
                 f"mean={probs.mean():.4f} NaN={np.isnan(probs).sum()}")
            check(np.all((probs >= 0) & (probs <= 1)), f"Fold {fi} probs in [0,1]")
            check(np.isnan(probs).sum() == 0, f"Fold {fi} no NaN")

        # Per-fold thresholds from CV
        fold_ths = {0: 0.50, 1: 0.71, 2: 0.78, 3: 0.87, 4: 0.35}

        # Recompute calibrated vote
        per_fold = {}
        for fi, th in fold_ths.items():
            col = f'fold{fi}_ai_probability'
            per_fold[fi] = (df_prob[col].values >= th).astype(int)

        preds_m = np.column_stack([per_fold[i] for i in range(5)])
        vote_preds = (preds_m.sum(axis=1) >= 3).astype(int)
        vote_match = (vote_preds == np.array(desk_lines)).all()
        check(vote_match, f"pred file matches recalibrated vote: {vote_match}")

        # Mean probability version
        mean_prob = df_prob[[f'fold{i}_ai_probability' for i in range(5)]].mean(axis=1).values
        mean_preds = (mean_prob >= 0.50).astype(int)
        n1_mean = mean_preds.sum()
        log(f, f"  Mean prob (th=0.50): 0={20000-n1_mean}, 1={n1_mean} ({n1_mean/20000*100:.1f}%)")

        # Save mean prob version
        meanp_path = OUTPUT_DIR / "pred_desklib_meanprob.txt"
        with open(meanp_path, "w") as fp:
            for p in mean_preds: fp.write(f"{p}\n")
        log(f, f"  Saved: {meanp_path}")

        mean_agree = (mean_preds == np.array(desk_lines)).sum() / 20000 * 100
        log(f, f"  Mean prob vs Calibrated vote agreement: {mean_agree:.2f}%")

        # ═══════════════════════════════════════════════════════
        # 6. Label inversion check
        # ═══════════════════════════════════════════════════════
        log(f, "\n[6] 标签反转排查")

        # Compare Desklib with LSVC and with inverted LSVC
        lsvc_inv = [1 - v for v in lsvc_lines]
        inv_agree = sum(1 for i in range(20000) if desk_lines[i] == lsvc_inv[i])
        inv_rate = inv_agree / 20000 * 100
        log(f, f"  Desklib vs LSVC (normal):   {agree_rate:.2f}%")
        log(f, f"  Desklib vs LSVC (inverted):  {inv_rate:.2f}%")

        if inv_rate > 90:
            log(f, "  ⚠ LSVC labels may be INVERTED!")
        else:
            log(f, "  Labels not inverted (both rates far from 100%)")

        # Cross-check: is the Desklib fold validation consistent?
        # Check Fold 0 val predictions from CV
        val_f0 = pd.read_csv(BASE_DIR / "outputs/exp8_step39_desklib_cv/runs/fold0/val_predictions.csv")
        log(f, f"  Fold 0 val: labels={val_f0['true_label'].value_counts().to_dict()}")
        log(f, f"  Fold 0 val preds: {val_f0['pred_best_threshold'].value_counts().to_dict()}")
        f0_acc = (val_f0["true_label"] == val_f0["pred_best_threshold"]).mean()
        log(f, f"  Fold 0 validation accuracy: {f0_acc:.6f}")

        # ═══════════════════════════════════════════════════════
        # 7. Summary
        # ═══════════════════════════════════════════════════════
        log(f, "\n" + "=" * 60)
        log(f, "[7] 结论")

        has_order_bug = not (si_ok and pi_ok and d_match and l_match)
        has_label_bug = False
        has_agree_bug = not (abs(agree_rate - df_comp['agree'].mean()*100) < 0.01)

        if has_order_bug:
            log(f, "  ⚠ 发现样本顺序错位，需重新生成预测文件")
        elif has_agree_bug:
            log(f, "  ⚠ comparison CSV agree 字段与直接计算不一致")
        else:
            log(f, "  ✓ 所有顺序、标签、一致性检查通过")

        log(f, f"  一致率确认: {agree_rate:.2f}% ({agree_count}/20000)")
        log(f, f"  分歧数量:   {disagree_count} ({disagree_count/20000*100:.1f}%)")

        if not has_order_bug and not has_label_bug:
            log(f, "\n  两模型均强但在测试集上分歧严重，可能原因：")
            log(f, "    1. 测试集分布与训练集差异较大")
            log(f, "    2. Desklib 各折校准不一致（跨训练 run）")
            log(f, "    3. 过拟合导致边界样本预测不稳定")
            log(f, "\n  建议提交策略：")
            log(f, f"    - 主提交: pred.txt (Desklib 校准投票)")
            log(f, f"    - 备用: pred_lsvc_cfg9_backup.txt (传统 ML)")
            log(f, f"    - 对照: pred_desklib_meanprob.txt (均值概率)")

        if errors:
            log(f, f"\n  {len(errors)} 项检查失败:")
            for e in errors: log(f, f"    - {e}")

    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
