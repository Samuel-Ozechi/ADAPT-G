"""
Delta Predictability Test on BAF (Bank Account Fraud)
Tests: Can (W0, W1) fraud feature deltas predict W2 fraud features
better than W0 alone?

BAF has 8 months (month 0-7). We split into 3 windows:
W0: months 0-2, W1: months 3-4, W2: months 5-7

Place Base.csv or Variant IV.csv in experiments/data/baf/

Usage: python 05_delta_predictability_baf.py --data experiments/data/baf/Base.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

DATA_DIR = Path(__file__).parent / "data" / "baf"

def ensure_baf(path):
    if Path(path).exists():
        print(f"✓ Found BAF at {path}")
        return Path(path)
    print("=" * 70)
    print("BAF dataset not found.")
    print("Download from: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022")
    print("Place Base.csv (or Variant IV.csv) in: experiments/data/baf/")
    print("=" * 70)
    sys.exit(1)

def load_baf(path):
    # Base.csv's first column is the fraud target, not a saved row index.
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"Months: {df['month'].min()} to {df['month'].max()}")
    print(f"Fraud rate: {df['fraud_bool'].mean()*100:.2f}%")

    # 3-window split
    w0 = df[df["month"] <= 2]
    w1 = df[(df["month"] >= 3) & (df["month"] <= 4)]
    w2 = df[df["month"] >= 5]
    return w0, w1, w2, df

def get_fraud_features(df):
    """Extract numeric features from fraud rows only."""
    fraud = df[df["fraud_bool"] == 1].copy()
    # Exclude non-numeric and identifier columns
    exclude = {"fraud_bool", "month", "device_fraud_count"}
    cols = [c for c in fraud.columns if c not in exclude
            and pd.api.types.is_numeric_dtype(fraud[c])]
    # Clip extreme values
    for c in cols:
        fraud[c] = fraud[c].clip(fraud[c].quantile(0.01), fraud[c].quantile(0.99))
    return fraud[cols].dropna().values, cols

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR / "Base.csv"))
    args = ap.parse_args()

    path = ensure_baf(args.data)
    w0, w1, w2, df = load_baf(path)

    f0, feature_cols = get_fraud_features(w0)
    f1, _ = get_fraud_features(w1)
    f2, _ = get_fraud_features(w2)

    print(f"\nFraud counts: W0={len(f0)}, W1={len(f1)}, W2={len(f2)}")
    print(f"Feature count: {len(feature_cols)}")

    if min(len(f0), len(f1), len(f2)) < 30:
        print("INSUFFICIENT FRAUD SAMPLES — cannot run test.")
        return

    # Baseline: predict W2 mean from W0 mean
    baseline_pred = np.tile(f0.mean(axis=0), (len(f2), 1))
    baseline_mse = mean_squared_error(f2, baseline_pred)

    # Delta-aware: predict W2 mean from W0 mean + (W1 mean - W0 mean)
    delta = f1.mean(axis=0) - f0.mean(axis=0)
    delta_pred = np.tile(f0.mean(axis=0) + delta, (len(f2), 1))
    delta_mse = mean_squared_error(f2, delta_pred)

    improvement = (baseline_mse - delta_mse) / baseline_mse * 100

    print(f"\nMSE (predict W2 fraud features):")
    print(f"  From W0 mean:        {baseline_mse:.4f}")
    print(f"  From W0 + delta:     {delta_mse:.4f}")
    print(f"\nDelta improvement over W0: {improvement:.1f}%")

    if improvement > 5:
        print("\n✓ PASS: Evolution direction is learnable on BAF. Proceed to replay test.")
    else:
        print("\n✗ FAIL: Delta does not predict W2 better than W0 on BAF.")

if __name__ == "__main__":
    main()