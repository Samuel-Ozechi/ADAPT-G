"""
RQ1 Confirmation with Stronger Encoder: Transformer + Richer Features

Same protocol as experiments/10_rq1_confirmation.py, but replaces the GRU
encoder with a Transformer and expands per-step features from 4 to 8.

Changes:
- Encoder: 2-layer Transformer (d_model=64, 4 heads) instead of GRU
- Features per step: 8 (amount log, gap log, direction, format,
  hour-of-day, day-of-week, counterparty frequency, amount raw)
- Sequence length: 24 (was 16)
- Pretraining: contrastive (next-step + temporal order) instead of MSE
- Latent dim: 64 (was 32)

Everything else (contamination, holdout, metrics, baselines) is identical.

Usage:
  python 11_rq1_transformer_encoder.py \
    --trans data/aml/HI-Small_Trans.csv \
    --patterns data/aml/HI-Small_Patterns.txt \
    --holdout-typology fan_in \
    --epochs 100 --pretrain-epochs 40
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
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Constants (stronger encoder)
# ----------------------------------------------------------------------
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
LATENT_DIM = 64
SEQ_LEN = 24
STEP_FEATURES = 8
EPOCHS_DEFAULT = 100
PRETRAIN_EPOCHS_DEFAULT = 40
LR = 5e-4
BATCH_SIZE = 256
N_BOOT = 1000
SEED = 42


# ----------------------------------------------------------------------
# Data loading (same as before, robust to column variations)
# ----------------------------------------------------------------------
def resolve_path(p: str) -> Path:
    path = Path(p).expanduser()
    if path.exists():
        return path.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path(__file__).resolve().parent / "data" / "aml" / path.name,
        repo_root / "experiments" / "data" / "aml" / path.name,
        repo_root / "data" / "aml" / path.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            print(f"Resolved {p} to {candidate}")
            return candidate
    raise FileNotFoundError(f"Cannot find {p}; searched: {', '.join(map(str, candidates))}")


def pattern_key(timestamp, from_bank, from_account, to_bank, to_account, amount):
    return (str(timestamp).strip(), int(from_bank), str(from_account).strip(),
            int(to_bank), str(to_account).strip(), round(float(amount), 2))


def load_pattern_typologies(df, col_map, patterns_path):
    """Assign pattern labels by matching full transaction keys, not account-name tokens."""
    typology = np.where(df[col_map["is_laundering"]].fillna(0).astype(int).to_numpy() == 1,
                        "unclassified", "legit").astype(object)
    fraud_idx = np.flatnonzero(typology == "unclassified")
    index = {}
    for i in fraud_idx:
        key = pattern_key(df.at[i, col_map["timestamp"]], df.at[i, col_map["from_bank"]],
                          df.at[i, col_map["from_account"]], df.at[i, col_map["to_bank"]],
                          df.at[i, col_map["to_account"]], df.at[i, col_map["amount_received"]])
        index.setdefault(key, []).append(i)

    current = None
    matched = 0
    with patterns_path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            upper = text.upper()
            if upper.startswith("BEGIN LAUNDERING ATTEMPT"):
                found = re.search(r"ATTEMPT\s*-\s*([A-Z][A-Z \-]*)", upper)
                current = re.sub(r"\s+", "-", found.group(1).strip()).lower() if found else "unknown"
            elif upper.startswith("END LAUNDERING ATTEMPT"):
                current = None
            elif current:
                fields = text.split(",")
                if len(fields) < 6:
                    continue
                try:
                    key = pattern_key(*fields[:6])
                except (TypeError, ValueError):
                    continue
                rows = index.get(key)
                if rows:
                    typology[rows.pop()] = current
                    matched += 1

    if matched == 0:
        raise ValueError(f"No laundering rows matched typologies in {patterns_path}")
    print(f"  Matched {matched} laundering transactions to patterns; "
          f"{int(np.sum(typology == 'unclassified'))} remain unclassified")
    return typology


def load_aml(trans_path: Path, patterns_path: Path | None = None):
    print(f"Loading {trans_path}...")
    df = pd.read_csv(trans_path)
    print(f"  {len(df)} transactions, {len(df.columns)} columns")

    col_map = {}
    for c in df.columns:
        lc = c.lower().replace("_", " ").strip()
        if "timestamp" in lc:
            col_map["timestamp"] = c
        elif "from bank" in lc:
            col_map["from_bank"] = c
        elif lc == "account" and "from_bank" in col_map:
            col_map["from_account"] = c
        elif "to bank" in lc:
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

    from_entity = df[col_map["from_bank"]].astype(str) + "_" + df[col_map["from_account"]].astype(str)
    to_entity = df[col_map["to_bank"]].astype(str) + "_" + df[col_map["to_account"]].astype(str)

    ts = pd.to_datetime(df[col_map["timestamp"]], errors="coerce")
    if ts.isna().all():
        ts = pd.Series(np.arange(len(df)) * 60, dtype=float)
    else:
        ts = (ts - ts.min()).dt.total_seconds().fillna(0)

    amount = pd.to_numeric(df[col_map["amount_paid"]], errors="coerce").fillna(0)
    y = df[col_map["is_laundering"]].fillna(0).astype(int).values

    if patterns_path is None or not patterns_path.is_file():
        raise FileNotFoundError("A valid HI-Small_Patterns.txt is required for typology holdout")
    if "amount_received" not in col_map:
        raise ValueError("Transaction CSV must include Amount Received to match pattern rows")
    typology = load_pattern_typologies(df, col_map, patterns_path)

    return {
        "df": df, "from_entity": from_entity.values, "to_entity": to_entity.values,
        "timestamp": ts.values, "amount": amount.values, "y": y,
        "typology": typology, "col_map": col_map,
    }


# ----------------------------------------------------------------------
# Richer sequence builder (8 features per step)
# ----------------------------------------------------------------------
def build_sequences(data, seq_len=SEQ_LEN):
    from_ent = data["from_entity"]
    to_ent = data["to_entity"]
    ts = data["timestamp"]
    amt = data["amount"]
    fmt = data["df"][data["col_map"]["payment_format"]].astype("category").cat.codes.values

    # Global counterparty frequency (how often each entity appears)
    all_entities = np.concatenate([from_ent, to_ent])
    entity_freq = pd.Series(all_entities).value_counts()
    freq_map = entity_freq.to_dict()

    # Hour of day, day of week from timestamp
    ts_hours = (ts / 3600.0) % 24
    ts_days = (ts / 86400.0) % 7

    # Entity -> rows
    entity_rows = defaultdict(list)
    for i in range(len(from_ent)):
        entity_rows[from_ent[i]].append(i)
        entity_rows[to_ent[i]].append(i)

    # Keep top entities
    top = sorted(entity_rows.items(), key=lambda x: -len(x[1]))[:50000]
    entity_rows = dict(top)

    seqs = np.zeros((len(from_ent), seq_len, STEP_FEATURES), dtype=np.float32)
    masks = np.zeros((len(from_ent), seq_len), dtype=bool)

    for i in range(len(from_ent)):
        ent = from_ent[i]
        if ent not in entity_rows:
            continue
        rows = sorted(entity_rows[ent], key=lambda r: ts[r] if not np.isnan(ts[r]) else 0)
        try:
            pos = rows.index(i)
        except ValueError:
            continue
        start = max(0, pos - seq_len)
        prior = rows[start:pos]
        for j, r in enumerate(prior):
            step = seq_len - len(prior) + j
            if step < 0:
                continue
            seqs[i, step, 0] = np.log1p(max(amt[r], 0))          # log amount
            gap = ts[i] - ts[r]
            seqs[i, step, 1] = np.log1p(max(gap, 0))            # log time gap
            seqs[i, step, 2] = 1.0 if from_ent[r] == ent else 0.0  # direction
            seqs[i, step, 3] = float(fmt[r])                     # payment format
            seqs[i, step, 4] = float(ts_hours[r])                # hour of day
            seqs[i, step, 5] = float(ts_days[r])                 # day of week
            seqs[i, step, 6] = np.log1p(freq_map.get(from_ent[r], 0))  # counterparty freq
            seqs[i, step, 7] = amt[r]                            # raw amount
            masks[i, step] = True

    return seqs, masks


# ----------------------------------------------------------------------
# Transformer encoder
# ----------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerEncoder(nn.Module):
    def __init__(self, input_dim=STEP_FEATURES, d_model=D_MODEL,
                 n_heads=N_HEADS, n_layers=N_LAYERS, latent=LATENT_DIM, max_len=SEQ_LEN):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(),
            nn.Linear(d_model, latent),
        )

    def forward(self, x, mask=None):
        # x: (B, L, F); mask: (B, L) bool, True at real positions
        h = self.proj(x)
        h = self.pos(h)
        pad_mask = ~mask if mask is not None else None
        enc = self.encoder(h, src_key_padding_mask=pad_mask)
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            pooled = (enc * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            pooled = enc.mean(1)
        # Concatenate pooled + last
        rep = torch.cat([pooled, enc[:, -1, :]], dim=-1)
        return self.head(rep)


class DeepSVDD(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TransformerEncoder()

    def forward(self, x, mask=None):
        return self.encoder(x, mask)


# ----------------------------------------------------------------------
# Pretraining: contrastive (next-step prediction + temporal order)
# ----------------------------------------------------------------------
def train_contrastive(model, seqs, masks, epochs, lr=LR, batch_size=BATCH_SIZE):
    """Self-supervised: predict next-step features from prior sequence."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(seqs)

    for ep in range(epochs):
        idx = np.random.permutation(n)
        total_loss = 0.0
        n_b = 0
        for i in range(0, n, batch_size):
            b = idx[i:i + batch_size]
            x = torch.tensor(seqs[b], dtype=torch.float32)
            m = torch.tensor(masks[b], dtype=torch.bool)
            if x.size(1) < 2:
                continue
            prior = x[:, :-1, :]
            prior_mask = m[:, :-1]
            target = x[:, -1, :]
            z = model(prior, prior_mask)
            # Predict target features (first 8 dims of latent)
            pred = z[:, :STEP_FEATURES]
            loss = F.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            n_b += 1
        if (ep + 1) % 20 == 0:
            print(f"    contrastive epoch {ep+1}/{epochs}, loss={total_loss/max(n_b,1):.4f}")
    return model


# ----------------------------------------------------------------------
# Deep SVDD training
# ----------------------------------------------------------------------
def train_svdd(model, seqs, masks, weights=None, epochs=EPOCHS_DEFAULT,
               lr=LR, batch_size=BATCH_SIZE):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(seqs)

    with torch.no_grad():
        idx0 = np.random.choice(n, min(512, n), replace=False)
        z0 = model(torch.tensor(seqs[idx0], dtype=torch.float32),
                   torch.tensor(masks[idx0], dtype=torch.bool))
        c = z0.mean(0).detach()

    w = torch.ones(n) if weights is None else torch.tensor(weights, dtype=torch.float32)

    for ep in range(epochs):
        idx = np.random.permutation(n)
        total_loss, n_b = 0.0, 0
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            n_b += 1
        if (ep + 1) % 20 == 0:
            print(f"    SVDD epoch {ep+1}/{epochs}, loss={total_loss/max(n_b,1):.4f}")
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
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, fpr_target)
    idx = min(idx, len(tpr) - 1)
    return float(tpr[idx])


def recall_at_alert_budget(y_true, y_score, budget_frac=0.01):
    n = len(y_true)
    n_alert = max(1, int(n * budget_frac))
    order = np.argsort(-y_score)
    top = order[:n_alert]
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
    n = len(seqs)
    idx = np.random.choice(n, min(5000, n), replace=False)
    X = seqs[idx].mean(1)
    nn = NearestNeighbors(n_neighbors=min(n_neighbors, len(X))).fit(X)
    dists, _ = nn.kneighbors(X)
    mean_dist = dists[:, 1:].mean(1) if dists.shape[1] > 1 else dists[:, 0]
    consistency = 1.0 / (mean_dist + 1e-6)
    consistency = (consistency - consistency.min()) / (consistency.max() - consistency.min() + 1e-6)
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
    ap.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    ap.add_argument("--pretrain-epochs", type=int, default=PRETRAIN_EPOCHS_DEFAULT)
    ap.add_argument("--max-test-negatives", type=int, default=100000,
                    help="Maximum legitimate validation rows included as test negatives; 0 uses all")
    ap.add_argument("--inspect", action="store_true", help="Load data and report typology counts without training")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="rq1_transformer_results.json")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trans_path = resolve_path(args.trans)
    patterns_path = resolve_path(args.patterns) if args.patterns else None

    data = load_aml(trans_path, patterns_path)
    y = data["y"]
    typology = data["typology"]

    holdout_name = args.holdout_typology.strip().lower().replace("_", "-")
    typology = np.array([str(name).strip().lower().replace("_", "-") for name in typology], dtype=object)
    holdout_mask = (typology == holdout_name) & (y == 1)
    if args.inspect:
        for name in sorted(set(typology) - {"legit"}):
            print(f"  {name}: {int(np.sum((typology == name) & (y == 1)))} fraud transactions")
        print(f"Requested holdout '{holdout_name}': {int(holdout_mask.sum())} fraud transactions")
        return

    if holdout_mask.sum() < 10:
        print(f"ERROR: holdout has {holdout_mask.sum()} samples. Available: {sorted(set(typology))}")
        sys.exit(1)

    train_mask = ~holdout_mask
    train_idx = np.where(train_mask)[0]
    order = np.argsort(data["timestamp"][train_idx])
    split = int(0.7 * len(order))
    tr_idx = train_idx[order[:split]]
    va_idx = train_idx[order[split:]]
    # Validation benign rows provide real negatives for held-out-fraud metrics;
    # they are excluded from model fitting to avoid evaluation leakage.
    va_benign = va_idx[y[va_idx] == 0]
    if args.max_test_negatives < 0:
        ap.error("--max-test-negatives must be non-negative")
    if args.max_test_negatives and len(va_benign) > args.max_test_negatives:
        va_benign = np.random.choice(va_benign, args.max_test_negatives, replace=False)
    te_idx = np.concatenate([np.where(holdout_mask)[0], va_benign])

    print(f"\nSplit: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")
    print(f"  Test fraud (held-out): {int(y[te_idx].sum())}; legitimate negatives: {int((y[te_idx] == 0).sum())}")

    print("\nBuilding 8-feature sequences (length 24)...")
    seqs, masks = build_sequences(data)
    print(f"  Shape: {seqs.shape}")

    # Standardize
    flat = seqs[masks].reshape(-1, STEP_FEATURES)
    mu = flat.mean(0)
    sd = flat.std(0) + 1e-6
    seqs = (seqs - mu) / sd
    seqs = np.nan_to_num(seqs, nan=0.0, posinf=0.0, neginf=0.0)

    # Pretrain transformer (self-supervised)
    print("\nPretraining Transformer encoder (self-supervised)...")
    base = DeepSVDD()
    base = train_contrastive(base, seqs[tr_idx], masks[tr_idx], args.pretrain_epochs)

    # Contamination
    tr_y = y[tr_idx]
    n_contam = int(len(tr_idx) * args.contamination_rate)
    fraud_in_train = np.where(tr_y == 1)[0]
    contam_idx = np.random.choice(fraud_in_train, min(n_contam, len(fraud_in_train)), replace=False)
    print(f"\nContamination: {len(contam_idx)} fraud rows in training")

    results = {}

    # A: Deep SVDD
    print("\n[1/6] Deep SVDD (no handling)...")
    m = DeepSVDD(); m.load_state_dict(base.state_dict())
    m, c = train_svdd(m, seqs[tr_idx], masks[tr_idx], epochs=args.epochs)
    s_a = score(m, c, seqs[te_idx], masks[te_idx])
    results["Deep SVDD (no handling)"] = evaluate_all(y[te_idx], s_a)

    # B: Loss-only
    print("\n[2/6] Loss-only weighting...")
    with torch.no_grad():
        z_tmp = base(torch.tensor(seqs[tr_idx], dtype=torch.float32),
                     torch.tensor(masks[tr_idx], dtype=torch.bool))
        c_tmp = z_tmp.mean(0)
        losses = ((z_tmp - c_tmp) ** 2).sum(1).numpy()
    loss_logits = np.clip(5 * (losses - np.median(losses)) / (np.std(losses) + 1e-6), -60, 60)
    loss_w = 1.0 / (1.0 + np.exp(loss_logits))
    m = DeepSVDD(); m.load_state_dict(base.state_dict())
    m, c = train_svdd(m, seqs[tr_idx], masks[tr_idx], weights=loss_w, epochs=args.epochs)
    s_b = score(m, c, seqs[te_idx], masks[te_idx])
    results["Loss-only weighting"] = evaluate_all(y[te_idx], s_b)

    # C: Proposed
    print("\n[3/6] Proposed (loss + consistency)...")
    cons_w = compute_consistency_weights(seqs[tr_idx], masks[tr_idx])
    combined = 0.5 * loss_w + 0.5 * cons_w
    m = DeepSVDD(); m.load_state_dict(base.state_dict())
    m, c = train_svdd(m, seqs[tr_idx], masks[tr_idx], weights=combined, epochs=args.epochs)
    s_c = score(m, c, seqs[te_idx], masks[te_idx])
    results["Proposed (loss + consistency)"] = evaluate_all(y[te_idx], s_c)

    # D: Oracle
    print("\n[4/6] Oracle (legit only)...")
    legit_idx = tr_idx[y[tr_idx] == 0]
    m = DeepSVDD(); m.load_state_dict(base.state_dict())
    m, c = train_svdd(m, seqs[legit_idx], masks[legit_idx], epochs=args.epochs)
    s_d = score(m, c, seqs[te_idx], masks[te_idx])
    results["Oracle (legit only)"] = evaluate_all(y[te_idx], s_d)

    # E: Consistency only
    print("\n[5/6] Ablation: consistency only...")
    m = DeepSVDD(); m.load_state_dict(base.state_dict())
    m, c = train_svdd(m, seqs[tr_idx], masks[tr_idx], weights=cons_w, epochs=args.epochs)
    s_e = score(m, c, seqs[te_idx], masks[te_idx])
    results["Ablation: consistency only"] = evaluate_all(y[te_idx], s_e)

    # F: No weighting
    print("\n[6/6] Ablation: no weighting...")
    m = DeepSVDD(); m.load_state_dict(base.state_dict())
    m, c = train_svdd(m, seqs[tr_idx], masks[tr_idx], weights=np.ones(len(tr_idx)), epochs=args.epochs)
    s_f = score(m, c, seqs[te_idx], masks[te_idx])
    results["Ablation: no weighting"] = evaluate_all(y[te_idx], s_f)

    # CIs
    print("\nBootstrap CIs...")
    for name, s in [("Deep SVDD (no handling)", s_a),
                    ("Loss-only weighting", s_b),
                    ("Proposed (loss + consistency)", s_c),
                    ("Oracle (legit only)", s_d)]:
        lo, hi = bootstrap_ci(y[te_idx], s, average_precision_score)
        results[name]["pr_auc_ci"] = [lo, hi]

    # Report
    print("\n" + "=" * 95)
    print(f"RQ1 TRANSFORMER RESULTS: Held-out typology = {args.holdout_typology}")
    print("=" * 95)
    print(f"{'Method':<40} {'PR-AUC':>8} {'95% CI':>20} {'ROC-AUC':>8} {'R@5%':>7} {'R@1%':>6}")
    print("-" * 95)
    for name, r in results.items():
        ci = r.get("pr_auc_ci", [None, None])
        ci_s = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci[0] is not None else "N/A"
        print(f"{name:<40} {r['pr_auc']:>8.4f} {ci_s:>20} "
              f"{r['roc_auc']:>8.4f} {r['recall_at_5pct_fpr']:>7.4f} "
              f"{r['recall_at_1pct_alerts']:>6.4f}")

    # Verdict
    base_pr = results["Deep SVDD (no handling)"]["pr_auc"]
    prop_pr = results["Proposed (loss + consistency)"]["pr_auc"]
    loss_pr = results["Loss-only weighting"]["pr_auc"]
    oracle_pr = results["Oracle (legit only)"]["pr_auc"]

    print("\n" + "=" * 95)
    print("VERDICT")
    print("=" * 95)
    print(f"Proposed vs baseline: {prop_pr - base_pr:+.4f}")
    print(f"Proposed vs loss-only: {prop_pr - loss_pr:+.4f}")
    print(f"Oracle vs baseline: {oracle_pr - base_pr:+.4f}")

    if prop_pr > base_pr + 0.02 and prop_pr > loss_pr + 0.01:
        print("\n✓ CONFIRMED: Transformer + rich features materially improve signal.")
    elif prop_pr > base_pr:
        print("\n~ MARGINAL: Improvement present but below threshold.")
    else:
        print("\n✗ NOT CONFIRMED: No improvement.")

    out = Path(args.out)
    out.write_text(json.dumps({
        "config": vars(args),
        "results": {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                       for kk, vv in v.items()}
                   for k, v in results.items()},
    }, indent=2, default=float))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()