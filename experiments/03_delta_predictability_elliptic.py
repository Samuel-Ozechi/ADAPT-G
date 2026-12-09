"""
Delta Predictability Test on Elliptic++
Tests: Can (W0, W1) illicit feature deltas predict W2 illicit features
better than W0 alone?

Elliptic++ has 49 time steps. We split into 3 consecutive windows:
W0: steps 1-16, W1: 17-32, W2: 33-49

Place files in experiments/data/elliptic/:
  txs_features.csv, txs_classes.csv, txs_edgelist.csv

Usage: python 03_delta_predictability_elliptic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

DATA_DIR = Path(__file__).parent / "data" / "elliptic"

def ensure_elliptic():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    required = ["txs_features.csv", "txs_classes.csv", "txs_edgelist.csv"]
    missing = [f for f in required if not (DATA_DIR / f).exists()]
    if missing:
        print("=" * 70)
        print("Elliptic++ files missing:")
        for f in missing:
            print(f"  - {DATA_DIR / f}")
        print("\nDownload from: https://github.com/git-disl/EllipticPlusPlus")
        print("Or HuggingFace: https://huggingface.co/datasets/AI4FinTech/ellipticpp")
        print("=" * 70)
        sys.exit(1)
    print(f"✓ Found Elliptic++ files in {DATA_DIR}")

def load_elliptic():
    ensure_elliptic()
    feats = pd.read_csv(DATA_DIR / "txs_features.csv")
    classes = pd.read_csv(DATA_DIR / "txs_classes.csv")

    # Column names: first column is txId, second is Time Step, rest are features
    # Normalize column names (strip whitespace)
    feats.columns = [c.strip() for c in feats.columns]
    classes.columns = [c.strip() for c in classes.columns]

    # Merge on txId
    df = feats.merge(classes, on="txId", how="inner")

    # Drop unknown class (3)
    df = df[df["class"] != 3].copy()
    # Recode: 2 (licit) -> 0, 1 (illicit) -> 1
    df["label"] = df["class"].map({1: 1, 2: 0}).astype(int)

    # Rename time step column (it's 'Time Step' with a space)
    time_col = [c for c in df.columns if "Time" in c or "time" in c][0]
    df = df.rename(columns={time_col: "step"})
    df["step"] = df["step"].astype(int)

    # Feature columns: numeric, exclude identifiers and labels
    exclude = {"txId", "step", "class", "label"}
    feature_cols = [c for c in df.columns if c not in exclude
                    and pd.api.types.is_numeric_dtype(df[c])]

    return df, feature_cols

def main():
    df, feature_cols = load_elliptic()
    print(f"Loaded {len(df)} labeled transactions, {len(feature_cols)} features")
    print(f"Time steps: {df['step'].min()} to {df['step'].max()}")

    # 3-window split on time steps
    w0 = df[df["step"] <= 16]
    w1 = df[(df["step"] >= 17) & (df["step"] <= 32)]
    w2 = df[df["step"] >= 33]

    f0 = w0[w0["label"] == 1][feature_cols].dropna().values
    f1 = w1[w1["label"] == 1][feature_cols].dropna().values
    f2 = w2[w2["label"] == 1][feature_cols].dropna().values

    print(f"Illicit counts: W0={len(f0)}, W1={len(f1)}, W2={len(f2)}")

    if min(len(f0), len(f1), len(f2)) < 20:
        print("INSUFFICIENT ILLICIT SAMPLES — cannot run test.")
        return

    # Baseline: predict W2 mean from W0 mean
    baseline_pred = np.tile(f0.mean(axis=0), (len(f2), 1))
    baseline_mse = mean_squared_error(f2, baseline_pred)

    # Delta-aware: predict W2 mean from W0 mean + (W1 mean - W0 mean)
    delta = f1.mean(axis=0) - f0.mean(axis=0)
    delta_pred = np.tile(f0.mean(axis=0) + delta, (len(f2), 1))
    delta_mse = mean_squared_error(f2, delta_pred)

    improvement = (baseline_mse - delta_mse) / baseline_mse * 100

    print(f"\nMSE (predict W2 illicit features):")
    print(f"  From W0 mean:        {baseline_mse:.4f}")
    print(f"  From W0 + delta:     {delta_mse:.4f}")
    print(f"\nDelta improvement over W0: {improvement:.1f}%")

    if improvement > 5:
        print("\n✓ PASS: Evolution direction is learnable on Elliptic++. Proceed to replay test.")
    else:
        print("\n✗ FAIL: Delta does not predict W2 better than W0 on Elliptic++.")

if __name__ == "__main__":
    main()