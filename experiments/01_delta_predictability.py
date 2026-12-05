"""
Delta Predictability Test
Tests: Can (W0, W1) fraud feature deltas predict W2 fraud features
better than W0 alone?

Dataset: PaySim (requires manual download from Kaggle)
Place CSV at experiments/data/paysim.csv

Usage: python 01_delta_predictability.py [--data PATH]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

# --- Dataset existence check ---
DEFAULT_PAYSIM_PATH = Path(__file__).parent / "data" / "paysim.csv"

def ensure_paysim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"✓ Found PaySim at {path}")
        return path
    print("=" * 70)
    print("PaySim dataset not found.")
    print("Manual step required (Kaggle login):")
    print("  1. Go to: https://www.kaggle.com/datasets/ealaxi/paysim1")
    print("  2. Download PS_20174392719_1491204439457_log.csv")
    print(f"  3. Rename it to: {path.name}")
    print(f"  4. Place it at: {path.resolve()}")
    print("=" * 70)
    sys.exit(1)

def load_paysim(path):
    df = pd.read_csv(path)
    # PaySim: step=hour. Split 744 hours into 3 windows.
    w0 = df[df['step'] < 248]
    w1 = df[(df['step'] >= 248) & (df['step'] < 496)]
    w2 = df[df['step'] >= 496]
    return w0, w1, w2

def get_fraud_features(df):
    fraud = df[df['isFraud'] == 1].copy()
    cols = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
    for c in cols:
        fraud[c] = fraud[c].clip(fraud[c].quantile(0.01), fraud[c].quantile(0.99))
    return fraud[cols].dropna().values

def main():
    parser = argparse.ArgumentParser(description="Test temporal predictability on PaySim.")
    parser.add_argument("--data", type=Path, default=DEFAULT_PAYSIM_PATH,
                        help=f"PaySim CSV path (default: {DEFAULT_PAYSIM_PATH})")
    args = parser.parse_args()
    path = ensure_paysim(args.data)
    w0, w1, w2 = load_paysim(path)
    f0, f1, f2 = get_fraud_features(w0), get_fraud_features(w1), get_fraud_features(w2)
    print(f"Fraud counts: W0={len(f0)}, W1={len(f1)}, W2={len(f2)}")

    if min(len(f0), len(f1), len(f2)) < 30:
        print("INSUFFICIENT FRAUD SAMPLES — cannot run test.")
        return

    baseline_pred = np.tile(f0.mean(axis=0), (len(f2), 1))
    baseline_mse = mean_squared_error(f2, baseline_pred)

    delta = f1.mean(axis=0) - f0.mean(axis=0)
    delta_pred = np.tile(f0.mean(axis=0) + delta, (len(f2), 1))
    delta_mse = mean_squared_error(f2, delta_pred)

    print(f"\nMSE (predict W2 fraud features):")
    print(f"  From W0 mean:        {baseline_mse:.2f}")
    print(f"  From W0 + delta:     {delta_mse:.2f}")
    improvement = (baseline_mse - delta_mse) / baseline_mse * 100
    print(f"\nDelta improvement over W0: {improvement:.1f}%")

    if improvement > 5:
        print("\n✓ PASS: Evolution direction is learnable. Proceed to Script 2.")
    else:
        print("\n✗ FAIL: Delta does not predict W2 better than W0. Try a different dataset/split.")

if __name__ == '__main__':
    main()