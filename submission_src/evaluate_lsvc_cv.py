#!/usr/bin/env python3
"""
LSVC-Cfg9 5-fold cross-validation evaluation.
Reproduces experiment report CV results.
"""
import argparse, numpy as np, pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def main():
    parser = argparse.ArgumentParser(description="LSVC-Cfg9 5-fold CV evaluation")
    parser.add_argument("--train_path", required=True, help="Path to ai_generated_train.parquet")
    parser.add_argument("--output_csv", default="cv_results.csv", help="Output CSV for CV results")
    args = parser.parse_args()

    df = pd.read_parquet(args.train_path)
    texts = df["text"].to_numpy(dtype=str, na_value="")
    labels = df["generated"].to_numpy(dtype=int, na_value=0)

    print(f"Train samples: {len(texts):,}")
    print(f"Label distribution: 0={(labels==0).sum()}, 1={(labels==1).sum()}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for fi, (tr_idx, val_idx) in enumerate(skf.split(texts, labels)):
        X_tr, y_tr = texts[tr_idx], labels[tr_idx]
        X_val, y_val = texts[val_idx], labels[val_idx]

        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 3), max_features=200000,
                min_df=2, max_df=0.95, sublinear_tf=True)),
            ("clf", LinearSVC(C=2.0, random_state=RANDOM_STATE, max_iter=5000)),
        ])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_val)

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="binary", pos_label=1)
        prec = precision_score(y_val, preds, average="binary", pos_label=1, zero_division=0)
        rec = recall_score(y_val, preds, average="binary", pos_label=1, zero_division=0)

        results.append({"fold": fi, "accuracy": acc, "f1": f1, "precision": prec, "recall": rec})
        print(f"  Fold {fi}: acc={acc:.6f}  f1={f1:.6f}  prec={prec:.6f}  rec={rec:.6f}")

    df_res = pd.DataFrame(results)
    means = df_res[["accuracy", "f1", "precision", "recall"]].mean()
    stds = df_res[["accuracy", "f1", "precision", "recall"]].std(ddof=1)
    print(f"\nMean: acc={means['accuracy']:.6f}  f1={means['f1']:.6f}")
    print(f"Std:  acc={stds['accuracy']:.6f}  f1={stds['f1']:.6f}")

    if args.output_csv:
        df_res.to_csv(args.output_csv, index=False)
        print(f"\nResults saved: {args.output_csv}")


if __name__ == "__main__":
    main()
