#!/usr/bin/env python3
"""
Train LSVC-Cfg9: TF-IDF word ngram(1,3) + LinearSVC C=2.0.
Reads ai_generated_train.parquet, fits pipeline, saves to joblib.
"""
import argparse, joblib, pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def main():
    parser = argparse.ArgumentParser(description="Train LSVC-Cfg9 model")
    parser.add_argument("--train_path", required=True, help="Path to ai_generated_train.parquet")
    parser.add_argument("--model_path", default="models/lsvc_cfg9_pipeline.joblib",
                        help="Output path for trained model")
    args = parser.parse_args()

    # Load data
    df = pd.read_parquet(args.train_path)
    texts = df["text"].to_numpy(dtype=str, na_value="")
    labels = df["generated"].to_numpy(dtype=int, na_value=0)

    print(f"Train samples: {len(texts):,}")
    n_human = (labels == 0).sum()
    n_ai = (labels == 1).sum()
    print(f"Label distribution: 0 (human)={n_human}, 1 (AI)={n_ai} "
          f"({n_ai / len(labels) * 100:.1f}%)")

    # Build pipeline
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 3), max_features=200000,
            min_df=2, max_df=0.95, sublinear_tf=True)),
        ("clf", LinearSVC(C=2.0, random_state=RANDOM_STATE, max_iter=5000)),
    ])

    print("Training LSVC-Cfg9...")
    pipe.fit(texts, labels)

    # Save
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model_path)
    print(f"Model saved: {args.model_path}")

    # Quick check
    train_acc = (pipe.predict(texts) == labels).mean()
    print(f"Training accuracy: {train_acc:.4f}")


if __name__ == "__main__":
    main()
