#!/usr/bin/env python3
"""
Predict with LSVC-Cfg9 on test set, output pred.txt.
Usage:
    python predict_lsvc_cfg9.py \\
        --test_path ai_generated_test.parquet \\
        --model_path models/lsvc_cfg9_pipeline.joblib \\
        --output_path pred.txt
"""
import argparse, joblib, pandas as pd
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="LSVC-Cfg9 inference")
    parser.add_argument("--test_path", required=True, help="Path to ai_generated_test.parquet")
    parser.add_argument("--model_path", default="models/lsvc_cfg9_pipeline.joblib",
                        help="Path to trained model joblib")
    parser.add_argument("--output_path", default="pred.txt", help="Output prediction file")
    args = parser.parse_args()

    # Load model
    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    pipe = joblib.load(args.model_path)
    print(f"Model loaded: {args.model_path}")

    # Load test data
    df = pd.read_parquet(args.test_path)
    texts = df["text"].to_numpy(dtype=str, na_value="")
    n_test = len(texts)
    print(f"Test samples: {n_test:,}")

    # Predict
    preds = pipe.predict(texts).astype(int)

    # Save
    with open(args.output_path, "w") as f:
        for p in preds:
            f.write(f"{p}\n")

    n1 = preds.sum()
    n0 = n_test - n1
    print(f"Predictions saved: {args.output_path} ({n_test} lines)")
    print(f"Label distribution: 0={n0:,} ({n0/n_test*100:.1f}%), "
          f"1={n1:,} ({n1/n_test*100:.1f}%)")

    # Sanity
    assert len(preds) == n_test
    assert set(preds).issubset({0, 1})
    print("Sanity check passed.")


if __name__ == "__main__":
    main()
