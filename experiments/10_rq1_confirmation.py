"""
RQ1 Confirmation Experiment: Reliability-Weighted Deep SVDD for Unseen Fraud Detection

Tests whether cross-entity consistency weighting improves detection of a held-out
fraud typology compared to standard Deep SVDD and loss-only weighting (RCA-style).

Design:
- Hold out one fraud typology (default: fan_in) from all training.
- Train on legitimate + other fraud typologies.
- Inject controlled contamination (unlabeled fraud from non-held-out typologies).
- Compare: Deep SVDD (no contamination handling), Loss-only weighting, Proposed (loss + consistency).

Usage:
    python experiments/10_rq1_confirmation.py --data experiments/data/aml/HI-Small_Trans.csv \
            --patterns experiments/data/aml/HI-Small_Patterns.txt --holdout-typology fan-in --inspect
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

# ----------------------------------------------------------------------
# Synthetic fallback (if AML data unavailable)
# ----------------------------------------------------------------------
def generate_synthetic_aml(n_legit=10000, n_fraud_per_type=200, n_types=4, seed=0):
    """Generate synthetic AML-like data with typology structure."""
    rng = np.random.default_rng(seed)
    data = []
    
    # Legitimate: two modes (normal, drifted)
    n_normal = n_legit // 2
    n_drifted = n_legit - n_normal
    normal = rng.normal(0, 1, (n_normal, 8))
    drifted = rng.normal(0.5, 1.2, (n_drifted, 8))  # population-level drift
    for x in np.vstack([normal, drifted]):
        data.append({"features": x, "label": 0, "typology": "legit"})
    
    # Fraud typologies: each with distinct pattern
    for t in range(n_types):
        center = rng.normal(2 + t * 2, 0.5, 8)
        fraud = rng.normal(center, 0.8, (n_fraud_per_type, 8))
        for x in fraud:
            data.append({"features": x, "label": 1, "typology": f"fraud_{t}"})
    
    df = pd.DataFrame(data)
    X = np.stack(df["features"].values)
    return X, df["label"].values, df["typology"].values


def normalize_typology(raw):
    value = re.sub(r"[^A-Z0-9\- ]", "", raw.upper()).strip(" -")
    return re.sub(r"\s+", "-", value).lower()


def transaction_key(timestamp, from_bank, from_account, to_bank, to_account, amount):
    return (str(timestamp).strip(), int(from_bank), str(from_account).strip(),
            int(to_bank), str(to_account).strip(), round(float(amount), 2))


def load_pattern_typologies(df, patterns_path):
    """Map the AMLworld pattern file's typologies onto transaction rows."""
    required = {"Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Is Laundering"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"AML transaction CSV is missing columns required for pattern matching: {sorted(missing)}")
    if not patterns_path.is_file():
        raise FileNotFoundError(f"Missing AML typology pattern file: {patterns_path}")

    typology = np.where(df["Is Laundering"].to_numpy(dtype=int) == 1, "unclassified", "legit").astype(object)
    fraud_rows = np.flatnonzero(df["Is Laundering"].to_numpy(dtype=int) == 1)
    index = {}
    for row in fraud_rows:
        key = transaction_key(df.at[row, "Timestamp"], df.at[row, "From Bank"], df.at[row, "Account"],
                              df.at[row, "To Bank"], df.at[row, "Account.1"], df.at[row, "Amount Received"])
        index.setdefault(key, []).append(row)

    current_type = None
    matched = 0
    with patterns_path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            upper = text.upper()
            if upper.startswith("BEGIN LAUNDERING ATTEMPT"):
                match = re.search(r"ATTEMPT\s*-\s*([A-Z][A-Z \-]*)", upper)
                current_type = normalize_typology(match.group(1)) if match else "unknown"
            elif upper.startswith("END LAUNDERING ATTEMPT"):
                current_type = None
            elif current_type:
                parts = text.split(",")
                if len(parts) < 6:
                    continue
                try:
                    key = transaction_key(*parts[:6])
                except (TypeError, ValueError):
                    continue
                rows = index.get(key)
                if rows:
                    typology[rows.pop()] = current_type
                    matched += 1

    if matched == 0:
        raise ValueError(f"No laundering transactions in {patterns_path} matched {len(df)} CSV rows")
    print(f"Matched {matched} laundering transactions to typologies; "
          f"{int(np.sum(typology == 'unclassified'))} remain unclassified")
    return typology


def load_aml(path, patterns_path):
    """Load HI-Small transactions and typologies from its companion Patterns file."""
    df = pd.read_csv(path)
    # HI-Small columns: Timestamp, From Bank, Account, To Bank, Account.1,
    # Amount Received, Receiving Currency, Amount Paid, Payment Currency,
    # Payment Format, Is Laundering
    # Features: amount, bank ids (encoded), currency (encoded), format (encoded)
    feat_cols = []
    for c in ["Amount Received", "Amount Paid"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
            feat_cols.append(c)
    for c in ["From Bank", "To Bank"]:
        if c in df.columns:
            df[c + "_enc"] = df[c].astype("category").cat.codes
            feat_cols.append(c + "_enc")
    for c in ["Receiving Currency", "Payment Currency", "Payment Format"]:
        if c in df.columns:
            df[c + "_enc"] = df[c].astype("category").cat.codes
            feat_cols.append(c + "_enc")
    
    X = df[feat_cols].values.astype(np.float32)
    y = df["Is Laundering"].values.astype(int) if "Is Laundering" in df.columns else np.zeros(len(df))
    typology = load_pattern_typologies(df, patterns_path)
    return X, y, typology


def resolve_aml_file(value):
    """Resolve an input path, including bare filenames in the standard AML data folder."""
    path = Path(value).expanduser()
    if path.is_file():
        return path
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[1]
        for folder in (repo_root / "experiments" / "data" / "aml", repo_root / "data" / "aml"):
            candidate = folder / path.name
            if candidate.is_file():
                print(f"Resolved {value} to {candidate}")
                return candidate
    raise FileNotFoundError(f"File not found: {value}")


# ----------------------------------------------------------------------
# Deep SVDD with reliability weighting
# ----------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, x):
        return self.net(x)


class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=8):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def pretrain_encoder(model, X, epochs, lr):
    """Initialize an encoder by minimizing reconstruction loss on training rows."""
    if epochs <= 0:
        return
    autoencoder = Autoencoder(X.shape[1], model.net[0].out_features, model.net[-1].out_features)
    tensor = torch.as_tensor(X, dtype=torch.float32)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        reconstruction = autoencoder(tensor)
        loss = torch.mean((reconstruction - tensor) ** 2)
        loss.backward()
        optimizer.step()
    model.load_state_dict(autoencoder.encoder.state_dict())


def train_deep_svdd(X_train, c_init=None, weights=None, epochs=100, lr=1e-3, pretrain_epochs=0):
    """Train Deep SVDD with optional per-sample reliability weights."""
    X = torch.tensor(X_train, dtype=torch.float32)
    model = Encoder(X.shape[1])
    pretrain_encoder(model, X_train, pretrain_epochs, lr)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Initialize centre as mean of first batch
    if c_init is None:
        with torch.no_grad():
            c = model(X[:min(256, len(X))]).mean(0).detach()
    else:
        c = torch.tensor(c_init, dtype=torch.float32)
    
    w = torch.ones(len(X)) if weights is None else torch.tensor(weights, dtype=torch.float32)
    
    for ep in range(epochs):
        opt.zero_grad()
        z = model(X)
        dist = ((z - c) ** 2).sum(1)
        loss = (w * dist).mean()
        loss.backward()
        opt.step()
    
    return model, c.detach()


def compute_consistency_weights(X, n_neighbours=10):
    """Compute cross-entity consistency: how similar each point is to its neighbours."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=n_neighbours).fit(X)
    dists, _ = nn.kneighbors(X)
    # Consistency = inverse of mean distance to neighbours
    mean_dist = dists[:, 1:].mean(1)  # exclude self
    consistency = 1.0 / (mean_dist + 1e-6)
    # Normalize to [0, 1]
    consistency = (consistency - consistency.min()) / (consistency.max() - consistency.min() + 1e-6)
    return consistency


def evaluate(model, c, X, y):
    with torch.no_grad():
        z = model(torch.tensor(X, dtype=torch.float32))
        scores = ((z - c) ** 2).sum(1).numpy()
    # Higher score = more anomalous. For fraud detection, fraud should have higher scores.
    ap = average_precision_score(y, scores)
    roc = roc_auc_score(y, scores)
    return {"pr_auc": float(ap), "roc_auc": float(roc)}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", "--trans", dest="data", default="experiments/data/aml/HI-Small_Trans.csv",
                    help="Path to HI-Small_Trans.csv (--trans is an alias)")
    ap.add_argument("--patterns", default="experiments/data/aml/HI-Small_Patterns.txt", help="Path to HI-Small_Patterns.txt")
    ap.add_argument("--synthetic", action="store_true", help="Explicitly use synthetic data for a plumbing smoke test")
    ap.add_argument("--inspect", action="store_true", help="Load inputs and report typology counts without training")
    ap.add_argument("--holdout-typology", default="fan-in")
    ap.add_argument("--contamination-rate", type=float, default=0.05)
    ap.add_argument("--max-train", type=int, default=100000, help="Maximum training rows; 0 uses all available eligible rows")
    ap.add_argument("--max-test", type=int, default=100000, help="Maximum legitimate test rows; held-out fraud rows are all retained")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--pretrain-epochs", type=int, default=0,
                    help="Autoencoder reconstruction-pretraining epochs for each Deep SVDD encoder; 0 disables pretraining")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not 0 <= args.contamination_rate < 1:
        ap.error("--contamination-rate must be in [0, 1)")
    if args.max_train < 0 or args.max_test < 0:
        ap.error("--max-train and --max-test must be non-negative")
    if args.epochs < 1 or args.pretrain_epochs < 0:
        ap.error("--epochs must be positive and --pretrain-epochs must be non-negative")
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Never silently substitute synthetic data for a requested real-data run.
    if args.synthetic:
        print("Using synthetic AML-like data")
        X, y, typology = generate_synthetic_aml(seed=args.seed)
    else:
        try:
            data_path = resolve_aml_file(args.data)
            patterns_path = resolve_aml_file(args.patterns)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{exc}. Expected HI-Small files under experiments/data/aml/. "
                                    "Use --synthetic only for a smoke test.") from exc
        print(f"Loading AML data from {data_path}")
        X, y, typology = load_aml(data_path, patterns_path)

    # Accept either common spelling while matching normalized AML pattern labels.
    holdout_name = normalize_typology(args.holdout_typology.replace("_", "-"))
    typology_norm = np.array([normalize_typology(str(name).replace("_", "-")) for name in typology])
    
    print(f"Total: {len(y)} rows, {y.sum()} fraud, typologies: {set(typology)}")

    if args.inspect:
        for name in sorted(set(typology_norm) - {"legit"}):
            count = int(np.sum((typology_norm == name) & (y == 1)))
            print(f"  {name}: {count} fraud transactions")
        print(f"Requested holdout '{holdout_name}': {int(np.sum(typology_norm == holdout_name))} rows")
        return
    
    # Split: hold out target typology
    holdout_mask = (typology_norm == holdout_name) & (y == 1)
    heldout_idx = np.flatnonzero(holdout_mask)
    if len(heldout_idx) < 10:
        available = sorted(set(typology_norm[y == 1]))
        raise ValueError(f"Holdout typology '{holdout_name}' has fewer than 10 labeled transactions. Available: {available}")

    # Split legitimate transactions into train and test. Test negatives are
    # necessary for meaningful PR-AUC and ROC-AUC; held-out fraud never trains.
    legit_idx = np.flatnonzero(y == 0)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(legit_idx)
    max_train = args.max_train or (len(legit_idx) + int(np.sum((y == 1) & ~holdout_mask)))
    desired_contam = int(round(max_train * args.contamination_rate))
    other_fraud_idx = np.flatnonzero((y == 1) & ~holdout_mask)
    n_contam = min(desired_contam, len(other_fraud_idx))
    n_legit_train = min(max_train - n_contam, len(legit_idx))
    if n_legit_train + n_contam < max_train:
        n_extra = min(max_train - n_legit_train - n_contam, len(other_fraud_idx) - n_contam)
        n_contam += n_extra
    legit_train_idx = legit_idx[:n_legit_train]
    fraud_train_idx = rng.choice(other_fraud_idx, n_contam, replace=False) if n_contam else np.array([], dtype=int)
    train_idx = np.concatenate([legit_train_idx, fraud_train_idx])
    rng.shuffle(train_idx)
    legit_test_idx = legit_idx[n_legit_train:]
    if args.max_test and len(legit_test_idx) > args.max_test:
        legit_test_idx = rng.choice(legit_test_idx, args.max_test, replace=False)
    test_idx = np.concatenate([heldout_idx, legit_test_idx])

    X_train = X[train_idx]
    y_train_all = y[train_idx]
    
    # Standardize
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test = scaler.transform(X[test_idx])
    y_test = y[test_idx]
    
    print(f"Train: {len(X_train_scaled)} rows ({int(y_train_all.sum())} unlabeled non-held-out fraud, "
          f"{n_contam} sampled contamination)")
    print(f"Test: {len(X_test)} rows ({int(y_test.sum())} held-out fraud, "
          f"{int((y_test == 0).sum())} legitimate negatives)")
    
    results = {}
    
    # 1. Standard Deep SVDD (no contamination handling)
    print("\n[1/3] Training standard Deep SVDD...")
    model_a, c_a = train_deep_svdd(X_train_scaled, epochs=args.epochs, pretrain_epochs=args.pretrain_epochs)
    results["Deep SVDD (no handling)"] = evaluate(model_a, c_a, X_test, y_test)
    
    # 2. Loss-only weighting (RCA/LOE-style)
    print("[2/3] Training loss-only weighted Deep SVDD...")
    model_tmp, c_tmp = train_deep_svdd(X_train_scaled, epochs=args.epochs, pretrain_epochs=args.pretrain_epochs)
    with torch.no_grad():
        z_tmp = model_tmp(torch.tensor(X_train_scaled, dtype=torch.float32))
        losses = ((z_tmp - c_tmp) ** 2).sum(1).numpy()
    # Higher loss = more likely contamination = lower weight
    loss_logits = 5 * (losses - np.median(losses)) / (np.std(losses) + 1e-6)
    loss_weights = expit(-loss_logits)
    model_b, c_b = train_deep_svdd(X_train_scaled, weights=loss_weights, epochs=args.epochs,
                                   pretrain_epochs=args.pretrain_epochs)
    results["Loss-only weighting"] = evaluate(model_b, c_b, X_test, y_test)
    
    # 3. Proposed: loss + consistency
    print("[3/3] Training proposed (loss + consistency) Deep SVDD...")
    consistency = compute_consistency_weights(X_train_scaled)
    combined_weights = 0.5 * loss_weights + 0.5 * consistency
    model_c, c_c = train_deep_svdd(X_train_scaled, weights=combined_weights, epochs=args.epochs,
                                   pretrain_epochs=args.pretrain_epochs)
    results["Proposed (loss + consistency)"] = evaluate(model_c, c_c, X_test, y_test)
    
    # 4. Oracle: train only on legitimate (upper bound)
    legit_mask = y_train_all == 0
    if legit_mask.sum() > 100:
        model_d, c_d = train_deep_svdd(X_train_scaled[legit_mask], epochs=args.epochs,
                           pretrain_epochs=args.pretrain_epochs)
        results["Oracle (legit only)"] = evaluate(model_d, c_d, X_test, y_test)
    
    # Print results
    print("\n" + "=" * 60)
    print(f"RESULTS: Held-out typology = {args.holdout_typology}")
    print("=" * 60)
    print(f"{'Method':<35} {'PR-AUC':>10} {'ROC-AUC':>10}")
    print("-" * 60)
    for name, r in results.items():
        print(f"{name:<35} {r['pr_auc']:>10.4f} {r['roc_auc']:>10.4f}")
    
    # Verdict
    baseline = results["Deep SVDD (no handling)"]["pr_auc"]
    proposed = results["Proposed (loss + consistency)"]["pr_auc"]
    loss_only = results["Loss-only weighting"]["pr_auc"]
    
    print("\n" + "=" * 60)
    if proposed > baseline + 0.02:
        print("✓ CONFIRMED: Proposed method improves over baseline (+{:.4f})".format(proposed - baseline))
        if proposed > loss_only:
            print("  Consistency weighting adds value over loss-only (+{:.4f})".format(proposed - loss_only))
    elif proposed > baseline:
        print("~ MARGINAL: Small improvement (+{:.4f}), below 0.02 threshold".format(proposed - baseline))
    else:
        print("✗ NOT CONFIRMED: No improvement over baseline")
    print("=" * 60)


if __name__ == "__main__":
    main()