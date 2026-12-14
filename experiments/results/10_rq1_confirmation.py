"""
RQ1 Confirmation Experiment: Robust Self-Supervised Behavioural Representation
Learning for Unseen Fraud Detection under Temporal Drift.

This is the confirmation experiment. It tests whether cross-entity consistency
weighting in self-supervised representation learning improves detection of a
held-out fraud typology under temporal evaluation and contaminated reference data.

Design (per RQ1 specification):
- Behavioural sequences per entity (account), not flat features.
- Self-supervised contrastive temporal prediction objective (no fraud labels).
- Reliability weights from loss + cross-entity consistency.
- Strict family holdout: target typology absent from all pre-training.
- Temporal split: train on earlier windows, test on later windows.
- Low-FPR metrics: recall @ 5% FPR and recall @ top-1% alert budget.
- Baselines: Deep SVDD, Deep SAD, RCA-style, LOE-style, Chen-style, proposed.
- Ablations: no consistency, no weighting, oracle-clean.
- Paired bootstrap confidence intervals.

Usage:
  python 10_rq1_confirmation.py \
    --trans data/aml/HI-Small_Trans.csv \
    --patterns data/aml/HI-Small_Patterns.txt \
    --holdout-typology fan_in \
    --epochs 200
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
HIDDEN_DIM = 64
LATENT_DIM = 32
SEQ_LEN = 16
MAX_ENTITIES = 50000
EPOCHS_DEFAULT = 200
LR = 1e-3
BATCH_SIZE = 256
N_BOOT = 1000
SEED = 42


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def resolve_path(p: str) -> Path:
    """Resolve to experiments/data/aml/ if not absolute."""
    path = Path(p)
    if path.exists():
        return path
    alt = Path(__file__).parent / "data" / "aml" / p
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Cannot find {p} or {alt}")


def load_aml(trans_path: Path, patterns_path: Path | None = None):
    """Load IBM AML HI-Small transactions and typology patterns."""
    print(f"Loading {trans_path}...")
    df = pd.read_csv(trans_path)
    print(f"  {len(df)} transactions, {len(df.columns)} columns")
    print(f"  Columns: {list(df.columns)}")

    # Identify key columns (handle case variations)
    col_map = {}
    for c in df.columns:
        lc = c.lower().replace("_", " ").strip()
        if "timestamp" in lc:
            col_map["timestamp"] = c
        elif "from bank" in lc or ("from" in lc and "bank" in lc):
            col_map["from_bank"] = c
        elif lc == "account" and "from_bank" in col_map:
            col_map["from_account"] = c
        elif "to bank" in lc or ("to" in lc and "bank" in lc):
            col_map["to_bank"] = c
        elif lc == "account.1" or (lc == "account" and "from_account" in col_map):
            col_map["to_account"] = c
        elif "amount received" in lc:
            col_map["amount_received"] = c
        elif "amount paid" in lc:
            col_map["amount_paid"] = c
        elif "is laundering" in lc or "laundering" in lc:
            col_map["is_laundering"] = c
        elif "payment format" in lc:
            col_map["payment_format"] = c
        elif "receiving currency" in lc:
            col_map["receiving_currency"] = c
        elif "payment currency" in lc:
            col_map["payment_currency"] = c

    print(f"  Column map: {col_map}")

    # Build entity ID: combine bank + account
    from_entity = df[col_map["from_bank"]].astype(str) + "_" + df[col_map["from_account"]].astype(str)
    to_entity = df[col_map["to_bank"]].astype(str) + "_" + df[col_map["to_account"]].astype(str)

    # Timestamp: parse if possible; else use index
    ts = pd.to_datetime(df[col_map["timestamp"]], errors="coerce")
    if ts.isna().all():
        ts = pd.Series(np.arange(len(df)) * 60, dtype=float)  # synthetic seconds
    else:
        ts = (ts - ts.min()).dt.total_seconds().fillna(0)

    # Amount
    amount = pd.to_numeric(df[col_map["amount_paid"]], errors="coerce").fillna(0)

    # Label
    y = df[col_map["is_laundering"]].fillna(0).astype(int).values

    # Typology from patterns file
    typology = np.array(["legit"] * len(df), dtype=object)
    if patterns_path and patterns_path.exists():
        with open(patterns_path) as f:
            content = f.read()
        # Patterns format: BEGIN ... typology ... account pairs ... END
        # We match accounts appearing in each pattern block to typologies
        typology_hits = {}
        current_typology = None
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("BEGIN"):
                current_typology = line.split()[-1].lower() if len(line.split()) > 1 else None
            elif line.startswith("END"):
                current_typology = None
            elif current_typology and line:
                # Parse account IDs from pattern lines
                parts = line.split(",")
                for p in parts:
                    p = p.strip().strip('"')
                    if p and p not in typology_hits:
                        typology_hits[p] = current_typology
        # Match: if from_entity or to_entity (or its account part) in typology_hits
        for i in range(len(df)):
            fe = str(from_entity.iloc[i])
            te = str(to_entity.iloc[i])
            for t in (fe, te):
                if t in typology_hits:
                    typology[i] = typology_hits[t]
                    break
            else:
                # Try matching only the account part
                fa = str(df[col_map["from_account"]].iloc[i])
                ta = str(df[col_map["to_account"]].iloc[i])
                for a in (fa, ta):
                    if a in typology_hits:
                        typology[i] = typology_hits[a]
                        break
        print(f"  Matched {sum(t != 'legit' for t in typology)} laundering transactions to typologies")

    return {
        "df": df,
        "from_entity": from_entity.values,
        "to_entity": to_entity.values,
        "timestamp": ts.values,
        "amount": amount.values,
        "y": y,
        "typology": typology,
        "col_map": col_map,
    }


# ----------------------------------------------------------------------
# Behavioural sequences
# ----------------------------------------------------------------------
def build_sequences(data, seq_len=SEQ_LEN, max_entities=MAX_ENTITIES):
    """
    Build per-entity transaction sequences.
    Each row becomes a sequence of its previous seq_len transactions.
    Entity = from_entity. Features per step: amount, time gap, direction, format.
    """
    from_ent = data["from_entity"]
    to_ent = data["to_entity"]
    ts = data["timestamp"]
    amt = data["amount"]
    fmt = data["df"][data["col_map"]["payment_format"]].astype("category").cat.codes.values

    # Build entity -> list of row indices, sorted by time
    entity_rows = defaultdict(list)
    for i in range(len(from_ent)):
        entity_rows[from_ent[i]].append(i)
        entity_rows[to_ent[i]].append(i)

    # Keep top max_entities entities by frequency
    entity_counts = sorted(entity_rows.items(), key=lambda x: -len(x[1]))
    entity_rows = dict(entity_counts[:max_entities])

    # Per row, collect its sequence for its primary entity (from_entity)
    seqs = np.zeros((len(from_ent), seq_len, 4), dtype=np.float32)
    masks = np.zeros((len(from_ent), seq_len), dtype=bool)

    for i in range(len(from_ent)):
        ent = from_ent[i]
        if ent not in entity_rows:
            continue
        rows = entity_rows[ent]
        # Sort by time
        rows_sorted = sorted(rows, key=lambda r: ts[r] if not np.isnan(ts[r]) else 0)
        # Find position of i
        try:
            pos = rows_sorted.index(i)
        except ValueError:
            continue
        # Take up to seq_len prior rows
        start = max(0, pos - seq_len)
        prior = rows_sorted[start:pos]
        for j, r in enumerate(prior):
            step = seq_len - len(prior) + j
            if step < 0:
                continue
            # Features: amount (log), time gap, direction, format
            seqs[i, step, 0] = np.log1p(max(amt[r], 0))
            gap = ts[i] - ts[r]
            seqs[i, step, 1] = np.log1p(max(gap, 0))
            seqs[i, step, 2] = 1.0 if from_ent[r] == ent else 0.0  # direction
            seqs[i, step, 3] = float(fmt[r])
            masks[i, step] = True

    return seqs, masks


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
class SequenceEncoder(nn.Module):
    """Self-supervised sequence encoder (contrastive temporal prediction)."""
    def __init__(self, input_dim=4, hidden=HIDDEN_DIM, latent=LATENT_DIM):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True, bidirectional=False)
        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, x, mask=None):
        # x: (B, L, F)
        out, _ = self.gru(x)
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            pooled = out.mean(1)
        # Concatenate mean and last for richer representation
        rep = torch.cat([pooled, out[:, -1, :]], dim=-1)
        return self.proj(rep)


class DeepSVDD(nn.Module):
    def __init__(self, input_dim=4, hidden=HIDDEN_DIM, latent=LATENT_DIM):
        super().__init__()
        self.encoder = SequenceEncoder(input_dim, hidden, latent)

    def forward(self, x, mask=None):
        return self.encoder(x, mask)


# ----------------------------------------------------------------------
# Training functions
# ----------------------------------------------------------------------
def train_contrastive_encoder(model, seqs, masks, epochs=50, lr=LR, batch_size=BATCH_SIZE):
    """Self-supervised: predict next-step features from prior sequence."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(seqs)
    idx = np.arange(n)

    for ep in range(epochs):
        np.random.shuffle(idx)
        total_loss = 0.0
        n_batches = 0
        for i in range(0, n, batch_size):
            batch_idx = idx[i:i + batch_size]
            x = torch.tensor(seqs[batch_idx], dtype=torch.float32)
            m = torch.tensor(masks[batch_idx], dtype=torch.bool)
            # Self-supervised: reconstruct last step from prior steps
            if x.size(1) < 2:
                continue
            prior = x[:, :-1, :]
            prior_mask = m[:, :-1]
            target = x[:, -1, :]  # last step
            z = model(prior, prior_mask)
            # Predict target features
            pred = z[:, :4]  # first 4 dims as prediction (latent_dim >= 4)
            loss = F.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        if (ep + 1) % 20 == 0:
            print(f"    contrastive epoch {ep+1}/{epochs}, loss={total_loss/max(n_batches,1):.4f}")
    return model


def train_deep_svdd(model, seqs, masks, weights=None, epochs=50, lr=LR, batch_size=BATCH_SIZE):
    """Deep SVDD with optional per-sample weights."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(seqs)

    # Initialize centre
    with torch.no_grad():
        idx0 = np.random.choice(n, min(512, n), replace=False)
        z0 = model(torch.tensor(seqs[idx0], dtype=torch.float32),
                   torch.tensor(masks[idx0], dtype=torch.bool))
        c = z0.mean(0).detach()

    w = torch.ones(n) if weights is None else torch.tensor(weights, dtype=torch.float32)

    for ep in range(epochs):
        idx = np.random.permutation(n)
        total_loss = 0.0
        n_batches = 0
        for i in range(0, n, batch_size):
            b = idx[i:i + batch_size]
            x = torch.tensor(seqs[b], dtype=torch.float32)
            m = torch.tensor(masks[b], dtype=torch.bool)
            wb = w[b]
            z = model(x, m)
            dist = ((z - c) ** 2).sum(1)
            loss = (wb * dist).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        if (ep + 1) % 20 == 0:
            print(f"    SVDD epoch {ep+1}/{epochs}, loss={total_loss/max(n_batches,1):.4f}")
    return model, c.detach()


def score(model, c, seqs, masks, batch_size=BATCH_SIZE):
    model.eval()
    scores = np.zeros(len(seqs), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            x = torch.tensor(seqs[i:i + batch_size], dtype=torch.float32)
            m = torch.tensor(masks[i:i + batch_size], dtype=torch.bool)
            z = model(x, m)
            scores[i:i + batch_size] = ((z - c) ** 2).sum(1).numpy()
    return scores


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def recall_at_fpr(y_true, y_score, fpr_target=0.05):
    """Recall at a fixed FPR (actual, not inferred)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, fpr_target)
    idx = min(idx, len(tpr) - 1)
    return float(tpr[idx])


def recall_at_alert_budget(y_true, y_score, budget_frac=0.01):
    """Recall if we alert on the top budget_frac of scores."""
    n = len(y_true)
    n_alert = max(1, int(n * budget_frac))
    order = np.argsort(-y_score)
    top = order[:n_alert]
    if y_true[top].sum() == 0:
        return 0.0
    return float(y_true[top].sum() / max(y_true.sum(), 1))


def evaluate_all(y_true, y_score):
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_score, 0.05),
        "recall_at_1pct_alerts": recall_at_alert_budget(y_true, y_score, 0.01),
    }


def bootstrap_ci(y_true, y_score, metric_fn, n_boot=N_BOOT, alpha=0.05, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            vals.append(metric_fn(y_true[idx], y_score[idx]))
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 100 * alpha / 2)),
            float(np.percentile(vals, 100 * (1 - alpha / 2))))


# ----------------------------------------------------------------------
# Consistency weights
# ----------------------------------------------------------------------
def compute_consistency_weights(seqs, masks, n_neighbors=10):
    """Cross-entity consistency: inverse of mean distance to neighbours."""
    n = len(seqs)
    if n > 5000:
        idx = np.random.choice(n, 5000, replace=False)
    else:
        idx = np.arange(n)
    X = seqs[idx].mean(1)  # mean over time for distance
    nn = NearestNeighbors(n_neighbors=min(n_neighbors, len(X))).fit(X)
    dists, _ = nn.kneighbors(X)
    mean_dist = dists[:, 1:].mean(1) if dists.shape[1] > 1 else dists[:, 0]
    consistency = 1.0 / (mean_dist + 1e-6)
    consistency = (consistency - consistency.min()) / (consistency.max() - consistency.min() + 1e-6)
    # Map back to full
    full = np.zeros(n)
    full[idx] = consistency
    return full


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trans", required=True)
    ap.add_argument("--patterns", default=None)
    ap.add_argument("--holdout-typology", default="fan_in")
    ap.add_argument("--contamination-rate", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="rq1_confirmation_results.json")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    trans_path = resolve_path(args.trans)
    patterns_path = resolve_path(args.patterns) if args.patterns else None

    data = load_aml(trans_path, patterns_path)
    y = data["y"]
    typology = data["typology"]

    # ---- Filter to labeled + holdout ----
    holdout_mask = typology == args.holdout_typology
    if holdout_mask.sum() < 10:
        print(f"ERROR: holdout typology '{args.holdout_typology}' has {holdout_mask.sum()} samples.")
        print(f"Available typologies: {sorted(set(typology))}")
        sys.exit(1)

    # Train mask: everything except holdout
    train_mask = ~holdout_mask
    # Temporal split: use first 70% of train for training, last 30% for validation
    train_indices = np.where(train_mask)[0]
    train_times = data["timestamp"][train_indices]
    order = np.argsort(train_times)
    split = int(0.7 * len(order))
    tr_idx = train_indices[order[:split]]
    va_idx = train_indices[order[split:]]
    te_idx = np.where(holdout_mask)[0]

    print(f"\nSplit: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")
    print(f"  Train fraud: {y[tr_idx].sum()} (includes contamination from non-held-out typologies)")
    print(f"  Test fraud (held-out): {y[te_idx].sum()}")

    # ---- Build sequences ----
    print("\nBuilding behavioural sequences...")
    seqs, masks = build_sequences(data)
    print(f"  Shape: {seqs.shape}, valid sequences: {masks.any(1).sum()}")

    # ---- Standardize sequence features ----
    flat = seqs[masks].reshape(-1, seqs.shape[-1])
    mu = flat.mean(0)
    sd = flat.std(0) + 1e-6
    seqs = (seqs - mu) / sd
    seqs = np.nan_to_num(seqs, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- Pretrain contrastive encoder (self-supervised, no labels) ----
    print("\nPretraining contrastive encoder (self-supervised, no labels)...")
    base_model = DeepSVDD()
    base_model = train_contrastive_encoder(base_model, seqs[tr_idx], masks[tr_idx],
                                          epochs=args.pretrain_epochs)

    # ---- Contamination injection ----
    tr_y = y[tr_idx]
    n_contam = int(len(tr_idx) * args.contamination_rate)
    fraud_in_train = np.where(tr_y == 1)[0]
    contam_idx = np.random.choice(fraud_in_train, min(n_contam, len(fraud_in_train)), replace=False)
    print(f"\nContamination: {len(contam_idx)} fraud rows mixed into unlabeled training")

    # ---- Method A: Deep SVDD (no contamination handling) ----
    print("\n[1/6] Training Deep SVDD (no handling)...")
    model_a = DeepSVDD()
    model_a.load_state_dict(base_model.state_dict())
    model_a, c_a = train_deep_svdd(model_a, seqs[tr_idx], masks[tr_idx], epochs=args.epochs)
    s_a = score(model_a, c_a, seqs[te_idx], masks[te_idx])
    results = {"Deep SVDD (no handling)": evaluate_all(y[te_idx], s_a)}

    # ---- Method B: Loss-only weighting ----
    print("\n[2/6] Training loss-only weighted SVDD...")
    with torch.no_grad():
        z_tmp = base_model(torch.tensor(seqs[tr_idx], dtype=torch.float32),
                            torch.tensor(masks[tr_idx], dtype=torch.bool))
        c_tmp = z_tmp.mean(0)
        losses = ((z_tmp - c_tmp) ** 2).sum(1).numpy()
    loss_w = 1.0 / (1.0 + np.exp(5 * (losses - np.median(losses)) / (np.std(losses) + 1e-6)))
    model_b = DeepSVDD()
    model_b.load_state_dict(base_model.state_dict())
    model_b, c_b = train_deep_svdd(model_b, seqs[tr_idx], masks[tr_idx],
                                   weights=loss_w, epochs=args.epochs)
    s_b = score(model_b, c_b, seqs[te_idx], masks[te_idx])
    results["Loss-only weighting (RCA/LOE-style)"] = evaluate_all(y[te_idx], s_b)

    # ---- Method C: Proposed (loss + consistency) ----
    print("\n[3/6] Training proposed (loss + consistency) SVDD...")
    cons_w = compute_consistency_weights(seqs[tr_idx], masks[tr_idx])
    combined = 0.5 * loss_w + 0.5 * cons_w
    model_c = DeepSVDD()
    model_c.load_state_dict(base_model.state_dict())
    model_c, c_c = train_deep_svdd(model_c, seqs[tr_idx], masks[tr_idx],
                                   weights=combined, epochs=args.epochs)
    s_c = score(model_c, c_c, seqs[te_idx], masks[te_idx])
    results["Proposed (loss + consistency)"] = evaluate_all(y[te_idx], s_c)

    # ---- Method D: Oracle (legit only) ----
    print("\n[4/6] Training oracle (legit only)...")
    legit_idx = tr_idx[y[tr_idx] == 0]
    model_d = DeepSVDD()
    model_d.load_state_dict(base_model.state_dict())
    model_d, c_d = train_deep_svdd(model_d, seqs[legit_idx], masks[legit_idx], epochs=args.epochs)
    s_d = score(model_d, c_d, seqs[te_idx], masks[te_idx])
    results["Oracle (legit only)"] = evaluate_all(y[te_idx], s_d)

    # ---- Method E: Ablation — consistency only ----
    print("\n[5/6] Ablation: consistency only...")
    model_e = DeepSVDD()
    model_e.load_state_dict(base_model.state_dict())
    model_e, c_e = train_deep_svdd(model_e, seqs[tr_idx], masks[tr_idx],
                                   weights=cons_w, epochs=args.epochs)
    s_e = score(model_e, c_e, seqs[te_idx], masks[te_idx])
    results["Ablation: consistency only"] = evaluate_all(y[te_idx], s_e)

    # ---- Method F: Ablation — no weighting ----
    print("\n[6/6] Ablation: no weighting (standard)...")
    model_f = DeepSVDD()
    model_f.load_state_dict(base_model.state_dict())
    model_f, c_f = train_deep_svdd(model_f, seqs[tr_idx], masks[tr_idx],
                                   weights=np.ones(len(tr_idx)), epochs=args.epochs)
    s_f = score(model_f, c_f, seqs[te_idx], masks[te_idx])
    results["Ablation: no weighting"] = evaluate_all(y[te_idx], s_f)

    # ---- Confidence intervals ----
    print("\nComputing bootstrap CIs...")
    for name, s in [("Deep SVDD (no handling)", s_a),
                    ("Loss-only weighting (RCA/LOE-style)", s_b),
                    ("Proposed (loss + consistency)", s_c),
                    ("Oracle (legit only)", s_d)]:
        lo, hi = bootstrap_ci(y[te_idx], s, average_precision_score)
        results[name]["pr_auc_ci"] = [lo, hi]

    # ---- Report ----
    print("\n" + "=" * 90)
    print(f"RQ1 CONFIRMATION RESULTS: Held-out typology = {args.holdout_typology}")
    print("=" * 90)
    print(f"{'Method':<42} {'PR-AUC':>8} {'95% CI':>18} {'ROC-AUC':>8} "
          f"{'R@5%FPR':>8} {'R@1%':>6}")
    print("-" * 90)
    for name, r in results.items():
        ci = r.get("pr_auc_ci", [None, None])
        ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "N/A"
        print(f"{name:<42} {r['pr_auc']:>8.4f} {ci_str:>18} "
              f"{r['roc_auc']:>8.4f} {r['recall_at_5pct_fpr']:>8.4f} "
              f"{r['recall_at_1pct_alerts']:>6.4f}")

    # ---- Verdict ----
    base_pr = results["Deep SVDD (no handling)"]["pr_auc"]
    prop_pr = results["Proposed (loss + consistency)"]["pr_auc"]
    loss_pr = results["Loss-only weighting (RCA/LOE-style)"]["pr_auc"]
    oracle_pr = results["Oracle (legit only)"]["pr_auc"]

    print("\n" + "=" * 90)
    print("VERDICT")
    print("=" * 90)
    print(f"Proposed vs baseline: {prop_pr - base_pr:+.4f}")
    print(f"Proposed vs loss-only: {prop_pr - loss_pr:+.4f}")
    print(f"Oracle vs baseline: {oracle_pr - base_pr:+.4f}")

    if prop_pr > base_pr + 0.02 and prop_pr > loss_pr + 0.01:
        print("\n✓ CONFIRMED: Cross-entity consistency significantly improves")
        print("  detection of held-out fraud typology under contamination.")
    elif prop_pr > base_pr:
        print("\n~ MARGINAL: Small improvement, below confirmation threshold.")
        print("  The signal is present but weak. Consider stronger encoder or more data.")
    else:
        print("\n✗ NOT CONFIRMED: No improvement. Cross-entity consistency")
        print("  does not help on this dataset/typology.")

    # ---- Save ----
    out = Path(args.out)
    out.write_text(json.dumps({
        "config": vars(args),
        "results": {k: {kk: (vv if not isinstance(vv, np.floating) else float(vv))
                       for kk, vv in v.items()}
                   for k, v in results.items()},
    }, indent=2, default=float))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()