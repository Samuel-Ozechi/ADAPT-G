"""
Evolution-Aware Replay Smoke Test on BAF
Tests: Does replaying W0-generated fraud when learning W1 improve W2 detection
vs. learning W1 alone?

Uses a tiny MLP autoencoder as generator placeholder.

Place Base.csv in experiments/data/baf/

Usage: python 06_evolution_replay_baf.py --data experiments/data/baf/Base.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent / "data" / "baf"

def ensure_baf(path):
    if Path(path).exists():
        print(f"✓ Found BAF at {path}")
        return Path(path)
    print("=" * 70)
    print("BAF dataset not found.")
    print("Download from: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022")
    print("Place Base.csv in: experiments/data/baf/")
    print("=" * 70)
    sys.exit(1)

def load_baf(path):
    # Base.csv's first column is the fraud target, not a saved row index.
    df = pd.read_csv(path)
    w0 = df[df["month"] <= 2]
    w1 = df[(df["month"] >= 3) & (df["month"] <= 4)]
    w2 = df[df["month"] >= 5]
    return w0, w1, w2

def prep(df):
    """Prepare features for RF. Exclude identifier columns."""
    df = df.copy()
    exclude = {"fraud_bool", "month"}
    feature_cols = [c for c in df.columns if c not in exclude
                    and pd.api.types.is_numeric_dtype(df[c])]
    for c in feature_cols:
        df[c] = df[c].clip(df[c].quantile(0.01), df[c].quantile(0.99))
    return df[feature_cols + ["fraud_bool"]].dropna(), feature_cols

class Autoencoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 16))
        self.dec = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, dim))
    def forward(self, x):
        return self.dec(self.enc(x))

def train_ae(X, epochs=100):
    model = Autoencoder(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.MSELoss()(model(Xt), Xt)
        loss.backward()
        opt.step()
    return model

def generate(model, n, noise=0.1):
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, 16) * noise
        return model.dec(z).numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR / "Base.csv"))
    args = ap.parse_args()

    path = ensure_baf(args.data)
    w0, w1, w2 = load_baf(path)
    d0, feature_cols = prep(w0)
    d1, _ = prep(w1)
    d2, _ = prep(w2)

    w0_fraud = d0[d0["fraud_bool"] == 1][feature_cols].values
    if len(w0_fraud) < 50:
        print(f"INSUFFICIENT W0 FRAUD: {len(w0_fraud)}")
        return

    print(f"W0 fraud: {len(w0_fraud)}, W1 fraud: {d1['fraud_bool'].sum()}, W2 fraud: {d2['fraud_bool'].sum()}")

    scaler = StandardScaler().fit(pd.concat([d0[feature_cols], d1[feature_cols]])[feature_cols].values)
    ae = train_ae(scaler.transform(w0_fraud))
    replay = scaler.inverse_transform(generate(ae, len(w0_fraud)))
    replay_df = pd.DataFrame(replay, columns=feature_cols)
    replay_df["fraud_bool"] = 1

    # Strategy A: Train on W1 only
    rf_a = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_a.fit(d1[feature_cols], d1["fraud_bool"])
    pr_a = average_precision_score(
        d2["fraud_bool"], rf_a.predict_proba(d2[feature_cols])[:, 1]
    )

    # Strategy B: Train on W1 + W0 replay
    combined = pd.concat([d1, replay_df], ignore_index=True)
    rf_b = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_b.fit(combined[feature_cols], combined["fraud_bool"])
    pr_b = average_precision_score(
        d2["fraud_bool"], rf_b.predict_proba(d2[feature_cols])[:, 1]
    )

    print(f"\nW2 PR-AUC:")
    print(f"  W1-only:        {pr_a:.4f}")
    print(f"  W1 + W0 replay: {pr_b:.4f}")
    print(f"  Improvement:    {(pr_b - pr_a):+.4f}")

    if pr_b > pr_a + 0.01:
        print("\n✓ PASS: Evolution-aware replay improves W2 detection on BAF.")
    else:
        print("\n✗ FAIL: Replay does not help on BAF.")

if __name__ == "__main__":
    main()