"""
Evolution-Aware Replay Smoke Test
Tests: Does replaying W0-generated fraud when learning W1 improve W2 detection
vs. learning W1 alone?

Uses a tiny MLP autoencoder as generator placeholder.
Place PaySim CSV at experiments/data/paysim.csv, or pass --data PATH

Usage: python 02_evolution_replay_smoke.py [--data PATH]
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

DEFAULT_PAYSIM_PATH = Path(__file__).parent / "data" / "paysim.csv"

KAGGLE_DATASET = "ealaxi/paysim1"
KAGGLE_CSV_NAME = "PS_20174392719_1491204439457_log.csv"

def ensure_paysim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"✓ Found PaySim at {path}")
        return path

    # Try automatic download via kagglehub (works anonymously for this dataset).
    print(f"PaySim not found at {path}. Attempting automatic download...")
    try:
        import shutil
        import kagglehub
        src_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        src_csv = src_dir / KAGGLE_CSV_NAME
        if not src_csv.exists():
            # Fall back to the first CSV in the downloaded directory.
            candidates = sorted(src_dir.glob("*.csv"))
            if not candidates:
                raise FileNotFoundError(f"no CSV in downloaded dataset: {src_dir}")
            src_csv = candidates[0]
        shutil.copyfile(src_csv, path)
        print(f"✓ Downloaded PaySim to {path}")
        return path
    except Exception as exc:
        print(f"Automatic download failed: {exc}")
        print("=" * 70)
        print("PaySim dataset not found.")
        print("Manual step required (Kaggle login):")
        print("  1. Go to: https://www.kaggle.com/datasets/ealaxi/paysim1")
        print(f"  2. Download {KAGGLE_CSV_NAME}")
        print(f"  3. Rename it to: {path.name}")
        print(f"  4. Place it at: {path.resolve()}")
        print("  5. Or install kagglehub: pip install kagglehub")
        print("=" * 70)
        sys.exit(1)

def load_windows(path):
    df = pd.read_csv(path)
    w0 = df[df['step'] < 248]
    w1 = df[(df['step'] >= 248) & (df['step'] < 496)]
    w2 = df[df['step'] >= 496]
    return w0, w1, w2

def prep(df):
    df = df.copy()
    for c in ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']:
        df[c] = df[c].clip(df[c].quantile(0.01), df[c].quantile(0.99))
    df['type_enc'] = df['type'].astype('category').cat.codes
    feats = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest',
             'newbalanceDest', 'type_enc']
    return df[feats + ['isFraud']].dropna()

class Autoencoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, 16), nn.ReLU(), nn.Linear(16, 8))
        self.dec = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, dim))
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
        z = torch.randn(n, 8) * noise
        return model.dec(z).numpy()

def main():
    parser = argparse.ArgumentParser(description="Run the PaySim evolution replay smoke test.")
    parser.add_argument("--data", type=Path, default=DEFAULT_PAYSIM_PATH,
                        help=f"PaySim CSV path (default: {DEFAULT_PAYSIM_PATH})")
    args = parser.parse_args()
    path = ensure_paysim(args.data)
    w0, w1, w2 = load_windows(path)
    d0, d1, d2 = prep(w0), prep(w1), prep(w2)
    feature_cols = [c for c in d0.columns if c != 'isFraud']

    w0_fraud = d0[d0['isFraud'] == 1][feature_cols].values
    if len(w0_fraud) < 50:
        print(f"INSUFFICIENT W0 FRAUD: {len(w0_fraud)}")
        return

    print(f"W0 fraud: {len(w0_fraud)}, W1 fraud: {d1['isFraud'].sum()}, W2 fraud: {d2['isFraud'].sum()}")

    scaler = StandardScaler().fit(d0[feature_cols].values)
    ae = train_ae(scaler.transform(w0_fraud))
    replay = scaler.inverse_transform(generate(ae, len(w0_fraud)))
    replay_df = pd.DataFrame(replay, columns=feature_cols)
    replay_df['isFraud'] = 1

    # Strategy A: Train on W1 only
    rf_a = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_a.fit(d1[feature_cols], d1['isFraud'])
    pr_a = average_precision_score(d2['isFraud'], rf_a.predict_proba(d2[feature_cols])[:, 1])

    # Strategy B: Train on W1 + W0 replay
    combined = pd.concat([d1, replay_df], ignore_index=True)
    rf_b = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_b.fit(combined[feature_cols], combined['isFraud'])
    pr_b = average_precision_score(d2['isFraud'], rf_b.predict_proba(d2[feature_cols])[:, 1])

    print(f"\nW2 PR-AUC:")
    print(f"  W1-only:        {pr_a:.4f}")
    print(f"  W1 + W0 replay: {pr_b:.4f}")
    print(f"  Improvement:    {(pr_b - pr_a):+.4f}")

    if pr_b > pr_a + 0.01:
        print("\n✓ PASS: Evolution-aware replay improves W2 detection. Scale to diffusion.")
    else:
        print("\n✗ FAIL: Replay does not help. Try Elliptic++ or adjust replay ratio.")

if __name__ == '__main__':
    main()