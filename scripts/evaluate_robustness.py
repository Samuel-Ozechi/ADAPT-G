"""Robustness & distribution-shift suite.

Applies the versioned perturbation catalog to:
  - The compact-feature LightGBM baseline (16 features, matching AG-012-B).
  - The full-feature LightGBM baseline (all numeric features, matching AG-006).
  - The unified Transformer-GNN model.

The compact-feature model tests noise, categorical swap, and missingness.
The full-feature model tests time shift and identity drop (perturbations
that don't apply to the compact set).
The unified model tests sparse_graph (graph-level perturbation) by
truncating cached snapshots to k=1 hop on the fly.

No test-set tuning: all perturbations are pre-registered in the catalog
and applied in one batch.

Usage:
  python scripts/evaluate_robustness.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --unified-run runs/unified-2026-11-28-153756-3fbb8b \
    --seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.data.splits import four_window_split
from adapt_g.generative import GEN_NUM_COLS, GEN_CAT_COLS
from adapt_g.graph.sampler import SampledSubgraph
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig
from adapt_g.models.gnn import collate_snapshots
from adapt_g.seeding import set_seed
from adapt_g.stress.catalog import CATALOG_VERSION, PERTURBATION_CATALOG
from adapt_g.stress.perturbations import apply_perturbation


# ----------------------------------------------------------------------
# SampledSubgraph truncation for sparse_graph perturbation
# ----------------------------------------------------------------------
def truncate_snapshot(sg: SampledSubgraph, k_hops: int) -> SampledSubgraph:
    """Return a new SampledSubgraph containing only nodes within k_hops."""
    kept_nodes = [n for n in sg.nodes if sg.depth.get(n, 0) <= k_hops]
    kept_set = set(kept_nodes)
    kept_edges = [e for e in sg.edges
                  if e.src in kept_set and e.dst in kept_set]
    return SampledSubgraph(
        root=sg.root,
        nodes=kept_nodes,
        edges=kept_edges,
        node_last_active={n: sg.node_last_active.get(n, -1.0) for n in kept_nodes},
        is_isolated=sg.is_isolated,
        depth={n: sg.depth.get(n, 0) for n in kept_nodes},
    )


# ----------------------------------------------------------------------
# LightGBM training + prediction
# ----------------------------------------------------------------------
def _train_lgbm(W, feat_cols: list[str], target_col: str, seed: int, pos_weight: float):
    X = W[feat_cols].copy()
    y = W[target_col].values
    cat_cols = [
        c for c in feat_cols
        if X[c].dtype == object or X[c].dtype == "string"
    ]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X, y)
    # Persist fit-time category sets so perturbed/unseen frames encode-aligned.
    model._cat_categories = {c: X[c].cat.categories for c in cat_cols}
    return model, cat_cols


def _predict_lgbm(model, cat_cols, df, feat_cols):
    X = df[feat_cols].copy()
    cat_categories = getattr(model, "_cat_categories", {})
    for c in cat_cols:
        cats = cat_categories.get(c)
        if cats is not None:
            X[c] = pd.Categorical(X[c], categories=cats)
        else:
            X[c] = X[c].astype("category")
    return model.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------
# Unified model prediction
# ----------------------------------------------------------------------
def _predict_unified(model, cache_dir: Path, fold: str, device: str,
                     snapshot_transform=None):
    """Load cached fold, optionally transform each snapshot, then predict.

    snapshot_transform: callable SampledSubgraph -> SampledSubgraph
    """
    fold_dir = cache_dir / fold
    with open(fold_dir / "snapshots.pkl", "rb") as f:
        snapshots = pickle.load(f)
    if snapshot_transform is not None:
        snapshots = [snapshot_transform(s) for s in snapshots]

    npz = np.load(fold_dir / "sequences.npz")
    seq, mask, cur = npz["seq"], npz["mask"], npz["cur"]
    y = np.load(fold_dir / "y.npy")
    ids = np.load(fold_dir / "ids.npy")

    model.eval()
    scores = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, len(snapshots), batch_size):
            j = min(i + batch_size, len(snapshots))
            snapshots_chunk = [
                (snapshots[k], float(0.0), int(y[k])) for k in range(i, j)
            ]
            batch = collate_snapshots(snapshots_chunk, k_hops=2)
            logits = model(
                torch.from_numpy(seq[i:j]).float().to(device),
                torch.from_numpy(mask[i:j]).bool().to(device),
                torch.from_numpy(cur[i:j]).float().to(device),
                batch.X.to(device), batch.adj_index.to(device), batch.root_index.to(device),
            )
            scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores), y, ids


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def _metrics(y, s, threshold):
    from sklearn.metrics import (
        average_precision_score, roc_auc_score, f1_score,
        precision_score, recall_score, confusion_matrix,
    )
    if len(np.unique(y)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "flag": "single_class"}
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan"),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def _deltas(clean, stress):
    return {
        "pr_auc_delta": stress["pr_auc"] - clean["pr_auc"],
        "roc_auc_delta": stress["roc_auc"] - clean["roc_auc"],
        "precision_delta": stress["precision"] - clean["precision"],
        "recall_delta": stress["recall"] - clean["recall"],
        "f1_delta": stress["f1"] - clean["f1"],
    }


def _select_threshold(y_w2, s_w2):
    from adapt_g.evaluation.thresholds import select_threshold
    return select_threshold(y_w2, s_w2, rule="max_f1")["threshold"]


# ----------------------------------------------------------------------
# Full-feature set (for time_shift and drop_identity)
# ----------------------------------------------------------------------
def _full_feature_cols(df: pd.DataFrame, target_col: str, id_col: str,
                       time_col: str) -> list[str]:
    """All numeric + categorical columns except id, time, target."""
    excluded = {id_col, time_col, target_col}
    cols = []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == object:
            cols.append(c)
    return cols


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis_4win")
    ap.add_argument("--unified-run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    run_id = new_run_id("robustness")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.robustness", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])
    W0, W1, W2, W3, _ = four_window_split(
        df, time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
    )

    amt_W0 = W0["TransactionAmt"].astype(float)
    train_stats = {
        "amount_std": float(amt_W0.std(ddof=0)) or 1.0,
        "top_email_domains": W0["P_emaildomain"].fillna("__MISSING__")
                              .value_counts().head(20).index.tolist(),
    }

    # ---- Compact-feature LightGBM ----
    compact_cols = [c for c in GEN_NUM_COLS + GEN_CAT_COLS if c in W0.columns]
    pos_weight_compact = float(
        (W0["isFraud"] == 0).sum() / max(int(W0["isFraud"].sum()), 1)
    )
    logger.info("training compact-feature LightGBM on W0...",
                extra={"run_id": run_id})
    lgbm_compact, lgbm_compact_cat = _train_lgbm(
        W0, compact_cols, dcfg["target_column"], seed, pos_weight_compact,
    )

    # Clean + threshold on compact model.
    s_compact_w2 = _predict_lgbm(lgbm_compact, lgbm_compact_cat, W2, compact_cols)
    s_compact_w3 = _predict_lgbm(lgbm_compact, lgbm_compact_cat, W3, compact_cols)
    y_w2 = W2[dcfg["target_column"]].values
    y_w3 = W3[dcfg["target_column"]].values
    t_compact = _select_threshold(y_w2, s_compact_w2)
    clean_compact = _metrics(y_w3, s_compact_w3, t_compact)
    logger.info(f"compact LGBM threshold on W2: {t_compact:.4f}",
                extra={"run_id": run_id})

    # Stress compact model with the perturbations that apply to its features.
    compact_applies = {
        "gaussian_noise_amount", "gaussian_noise_time", "categorical_swap_domain",
        "random_missing_5pct", "random_missing_20pct",
    }
    compact_stress = {}
    for name in compact_applies:
        logger.info(f"compact LGBM stress: {name}", extra={"run_id": run_id})
        pert = apply_perturbation(W3, name, train_stats, seed)
        s = _predict_lgbm(lgbm_compact, lgbm_compact_cat, pert, compact_cols)
        m = _metrics(pert[dcfg["target_column"]].values, s, t_compact)
        compact_stress[name] = {**m, **_deltas(clean_compact, m)}

    # ---- Full-feature LightGBM ----
    full_cols = _full_feature_cols(W0, dcfg["target_column"],
                                    dcfg["id_column"], dcfg["time_column"])
    pos_weight_full = float(
        (W0["isFraud"] == 0).sum() / max(int(W0["isFraud"].sum()), 1)
    )
    logger.info(f"training full-feature LightGBM on W0 ({len(full_cols)} features)...",
                extra={"run_id": run_id})
    lgbm_full, lgbm_full_cat = _train_lgbm(
        W0, full_cols, dcfg["target_column"], seed, pos_weight_full,
    )

    s_full_w2 = _predict_lgbm(lgbm_full, lgbm_full_cat, W2, full_cols)
    s_full_w3 = _predict_lgbm(lgbm_full, lgbm_full_cat, W3, full_cols)
    t_full = _select_threshold(y_w2, s_full_w2)
    clean_full = _metrics(y_w3, s_full_w3, t_full)
    logger.info(f"full LGBM threshold on W2: {t_full:.4f}",
                extra={"run_id": run_id})

    full_applies = {"time_shift_forward", "drop_identity"}
    full_stress = {}
    for name in full_applies:
        logger.info(f"full LGBM stress: {name}", extra={"run_id": run_id})
        pert = apply_perturbation(W3, name, train_stats, seed)
        s = _predict_lgbm(lgbm_full, lgbm_full_cat, pert, full_cols)
        m = _metrics(pert[dcfg["target_column"]].values, s, t_full)
        full_stress[name] = {**m, **_deltas(clean_full, m)}

    # ---- Unified model ----
    logger.info("loading unified model...", extra={"run_id": run_id})
    unified = UnifiedAdaptG(UnifiedConfig()).to(device)
    unified.load_state_dict(torch.load(
        Path(args.unified_run) / "unified_model.pt", map_location=device
    ))

    s_uni_w2, y_uni_w2, _ = _predict_unified(unified, Path(args.cache_dir), "W2", device)
    s_uni_w3, y_uni_w3, _ = _predict_unified(unified, Path(args.cache_dir), "W3", device)
    t_uni = _select_threshold(y_uni_w2, s_uni_w2)
    clean_uni = _metrics(y_uni_w3, s_uni_w3, t_uni)
    logger.info(f"unified threshold on W2: {t_uni:.4f}", extra={"run_id": run_id})

    # Sparse-graph stress: actually truncate cached snapshots to k=1.
    logger.info("unified stress: sparse_graph (k_hops=1, truncated snapshots)",
                extra={"run_id": run_id})
    truncate_fn = lambda sg: truncate_snapshot(sg, k_hops=1)
    s_uni_w3_sparse, _, _ = _predict_unified(
        unified, Path(args.cache_dir), "W3", device, snapshot_transform=truncate_fn,
    )
    m_sparse = _metrics(y_uni_w3, s_uni_w3_sparse, t_uni)
    uni_stress = {"sparse_graph": {**m_sparse, **_deltas(clean_uni, m_sparse)}}

    # ---- Assemble report ----
    report = {
        "catalog_version": CATALOG_VERSION,
        "seed": seed,
        "thresholds": {
            "compact_lgbm_W2": t_compact,
            "full_lgbm_W2": t_full,
            "unified_W2": t_uni,
        },
        "compact_lgbm": {
            "n_features": len(compact_cols),
            "clean": clean_compact,
            "stress": compact_stress,
        },
        "full_lgbm": {
            "n_features": len(full_cols),
            "clean": clean_full,
            "stress": full_stress,
        },
        "unified": {
            "clean": clean_uni,
            "stress": uni_stress,
        },
        "coverage_notes": {
            "compact_lgbm": sorted(compact_applies),
            "full_lgbm": sorted(full_applies),
            "unified": ["sparse_graph"],
            "not_tested": sorted(
                set(PERTURBATION_CATALOG.keys()) - compact_applies
                - full_applies - {"sparse_graph"}
            ),
        },
    }
    (run_dir / "robustness_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-015", "catalog_version": CATALOG_VERSION,
               "unified_run": args.unified_run},
    )

    # ---- Console summary ----
    print()
    print(f"=== Robustness Suite (catalog v{CATALOG_VERSION}) ===")
    print()
    print("--- Compact-feature LightGBM ---")
    print(f"clean: PR-AUC {clean_compact['pr_auc']:.4f}, "
          f"ROC-AUC {clean_compact['roc_auc']:.4f}")
    for name, m in compact_stress.items():
        print(f"  {name}: PR-AUC {m['pr_auc']:.4f} ({m['pr_auc_delta']:+.4f}), "
              f"ROC-AUC {m['roc_auc']:.4f} ({m['roc_auc_delta']:+.4f})")
    print()
    print("--- Full-feature LightGBM ---")
    print(f"clean: PR-AUC {clean_full['pr_auc']:.4f}, "
          f"ROC-AUC {clean_full['roc_auc']:.4f}")
    for name, m in full_stress.items():
        print(f"  {name}: PR-AUC {m['pr_auc']:.4f} ({m['pr_auc_delta']:+.4f}), "
              f"ROC-AUC {m['roc_auc']:.4f} ({m['roc_auc_delta']:+.4f})")
    print()
    print("--- Unified model ---")
    print(f"clean: PR-AUC {clean_uni['pr_auc']:.4f}, "
          f"ROC-AUC {clean_uni['roc_auc']:.4f}")
    for name, m in uni_stress.items():
        print(f"  {name}: PR-AUC {m['pr_auc']:.4f} ({m['pr_auc_delta']:+.4f}), "
              f"ROC-AUC {m['roc_auc']:.4f} ({m['roc_auc_delta']:+.4f})")
    print()

    logger.info("Robustness suite complete", extra={"run_id": run_id})
    print(f"Wrote robustness report to {run_dir}")


if __name__ == "__main__":
    main()