"""
Evolution-Aware Replay Smoke Test on Elliptic++
Tests: Does replaying W0-generated illicit transactions when learning W1
improve W2 detection vs. learning W1 alone?

Uses a tiny MLP autoencoder as generator placeholder.

Usage: python 04_evolution_replay_elliptic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent / "data" / "elliptic"

def ensure_elliptic():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    required = ["txs_features.csv", "txs_classes.csv", "txs_edgelist.csv"]
    missing = [f for f in required if not (DATA_DIR / f).exists()]
    if missing:
        print("=" * 70)
        print("Elliptic++ files missing. Download from:")
        print("  https://github.com/git-disl/EllipticPlusPlus")
        print(f"Place in: {DATA_DIR}")
        print("=" * 70)
        sys.exit(1)

def load_elliptic():
    ensure_elliptic()
    feats = pd.read_csv(DATA_DIR / "txs_features.csv")
    classes = pd.read_csv(DATA_DIR / "txs_classes.csv")
    feats.columns = [c.strip() for c in feats.columns]
    classes.columns = [c.strip() for c in classes.columns]
    df = feats.merge(classes, on="txId", how="inner")
    df = df[df["class"] != 3].copy()
    df["label"] = df["class"].map({1: 1, 2: 0}).astype(int)
    time_col = [c for c in df.columns if "Time" in c or "time" in c][0]
    df = df.rename(columns={time_col: "step"})
    df["step"] = df["step"].astype(int)
    exclude = {"txId", "step", "class", "label"}
    feature_cols = [c for c in df.columns if c not in exclude
                    and pd.api.types.is_numeric_dtype(df[c])]
    return df, feature_cols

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
    df, feature_cols = load_elliptic()

    w0 = df[df["step"] <= 16]
    w1 = df[(df["step"] >= 17) & (df["step"] <= 32)]
    w2 = df[df["step"] >= 33]

    w0_illicit = w0[w0["label"] == 1][feature_cols].dropna()
    w1_all = w1.dropna(subset=feature_cols)
    w2_all = w2.dropna(subset=feature_cols)

    if len(w0_illicit) < 20:
        print(f"INSUFFICIENT W0 ILLICIT: {len(w0_illicit)}")
        return

    print(f"W0 illicit: {len(w0_illicit)}, W1 total: {len(w1_all)}, W2 total: {len(w2_all)}")
    print(f"W1 illicit: {w1_all['label'].sum()}, W2 illicit: {w2_all['label'].sum()}")

    scaler = StandardScaler().fit(pd.concat([w0_illicit, w1_all[feature_cols]])[feature_cols].values)
    ae = train_ae(scaler.transform(w0_illicit[feature_cols].values))
    replay = scaler.inverse_transform(generate(ae, len(w0_illicit)))
    replay_df = pd.DataFrame(replay, columns=feature_cols)
    replay_df["label"] = 1

    # Strategy A: Train on W1 only
    rf_a = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_a.fit(w1_all[feature_cols], w1_all["label"])
    pr_a = average_precision_score(
        w2_all["label"], rf_a.predict_proba(w2_all[feature_cols])[:, 1]
    )

    # Strategy B: Train on W1 + W0 replay
    combined = pd.concat([w1_all[feature_cols + ["label"]], replay_df], ignore_index=True)
    rf_b = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_b.fit(combined[feature_cols], combined["label"])
    pr_b = average_precision_score(
        w2_all["label"], rf_b.predict_proba(w2_all[feature_cols])[:, 1]
    )

    print(f"\nW2 PR-AUC:")
    print(f"  W1-only:        {pr_a:.4f}")
    print(f"  W1 + W0 replay: {pr_b:.4f}")
    print(f"  Improvement:    {(pr_b - pr_a):+.4f}")

    if pr_b > pr_a + 0.01:
        print("\n✓ PASS: Evolution-aware replay improves W2 detection on Elliptic++.")
    else:
        print("\n✗ FAIL: Replay does not help on Elliptic++.")

if __name__ == "__main__":
    main()