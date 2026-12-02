"""Robustness & distribution-shift suite.

Applies the versioned perturbation catalog to the frozen LightGBM baseline
and the frozen unified Transformer-GNN model. Reports clean and stressed
performance with deltas.

No test-set tuning: all perturbations are pre-registered in the catalog
and applied in one batch.

Usage:
  python scripts/evaluate_robustness.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --unified-run runs/unified-2026-11-28-153756-3fbb8b
"""
from __future__ import annotations

import argparse
import json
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
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed
from adapt_g.stress.catalog import CATALOG_VERSION, PERTURBATION_CATALOG
from adapt_g.stress.perturbations import evaluate_under_perturbation


def _train_lgbm_on_w0(W0, feat_cols, target_col, seed, pos_weight):
    X = W0[feat_cols].copy()
    y = W0[target_col].values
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
    # Persist the exact category sets used at fit time so predictions encode
    # unseen/perturbed frames consistently.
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


def _predict_unified(model, cache_dir, fold, device, k_hops=2):
    ds = UnifiedDataset(cache_dir, fold)
    loader = DataLoader(ds, batch_size=256, shuffle=False,
                        collate_fn=collate_fn_factory(k_hops))
    model.eval()
    scores, ys, ids = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["seq"].to(device), batch["mask"].to(device), batch["cur"].to(device),
                batch["gnn_X"].to(device), batch["gnn_adj"].to(device), batch["gnn_root"].to(device),
            )
            scores.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(batch["y"].cpu().numpy())
            ids.extend(batch["ids"])
    return np.concatenate(scores), np.concatenate(ys), np.array(ids)


def _select_threshold_on_w2(y_w2, s_w2):
    from adapt_g.evaluation.thresholds import select_threshold
    return select_threshold(y_w2, s_w2, rule="max_f1")["threshold"]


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

    # Train stats for calibration.
    amt_W0 = W0["TransactionAmt"].astype(float)
    train_stats = {
        "amount_std": float(amt_W0.std(ddof=0)) or 1.0,
        "top_email_domains": W0["P_emaildomain"].fillna("__MISSING__")
                              .value_counts().head(20).index.tolist(),
    }

    # Feature columns (compact set, matching AG-012-B Phase 4).
    feat_cols = [c for c in GEN_NUM_COLS + GEN_CAT_COLS if c in W0.columns]
    pos_weight = float((W0["isFraud"] == 0).sum() / max(int(W0["isFraud"].sum()), 1))

    logger.info("training LightGBM on W0...", extra={"run_id": run_id})
    lgbm, lgbm_cat_cols = _train_lgbm_on_w0(W0, feat_cols, dcfg["target_column"], seed, pos_weight)

    # Clean performance on W2 (threshold selection), W3 (final eval).
    s_w2 = _predict_lgbm(lgbm, lgbm_cat_cols, W2, feat_cols)
    s_w3 = _predict_lgbm(lgbm, lgbm_cat_cols, W3, feat_cols)
    y_w2 = W2[dcfg["target_column"]].values
    y_w3 = W3[dcfg["target_column"]].values
    threshold = _select_threshold_on_w2(y_w2, s_w2)
    logger.info(f"threshold selected on W2: {threshold:.4f}", extra={"run_id": run_id})

    # LightGBM stress results.
    lgbm_clean = evaluate_under_perturbation(
        W3, "gaussian_noise_amount", train_stats,
        lambda d: _predict_lgbm(lgbm, lgbm_cat_cols, d, feat_cols),
        threshold, seed,
    )
    # Clean baseline (no perturbation).
    from adapt_g.stress.perturbations import evaluate_under_perturbation as eval_pert
    # Use a trivial perturbation to get clean metrics via the same function.
    # Instead, compute clean directly.
    def _clean_metrics(y, s, t):
        from sklearn.metrics import (average_precision_score, roc_auc_score,
                                     f1_score, precision_score, recall_score,
                                     confusion_matrix)
        pred = (s >= t).astype(int)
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

    lgbm_clean = _clean_metrics(y_w3, s_w3, threshold)

    lgbm_stress = {}
    for name, spec in PERTURBATION_CATALOG.items():
        if spec.applies_to not in ("both", "lightgbm"):
            continue
        logger.info(f"LGBM stress: {name}", extra={"run_id": run_id})
        lgbm_stress[name] = eval_pert(
            W3, name, train_stats,
            lambda d: _predict_lgbm(lgbm, lgbm_cat_cols, d, feat_cols),
            threshold, seed,
        )

    # Unified model stress.
    logger.info("loading unified model...", extra={"run_id": run_id})
    unified = UnifiedAdaptG(UnifiedConfig()).to(device)
    unified.load_state_dict(torch.load(
        Path(args.unified_run) / "unified_model.pt", map_location=device
    ))

    s_uni_w2, y_uni_w2, _ = _predict_unified(unified, Path(args.cache_dir), "W2", device)
    s_uni_w3, y_uni_w3, _ = _predict_unified(unified, Path(args.cache_dir), "W3", device)
    uni_threshold = _select_threshold_on_w2(y_uni_w2, s_uni_w2)
    logger.info(f"unified threshold on W2: {uni_threshold:.4f}", extra={"run_id": run_id})

    uni_clean = _clean_metrics(y_uni_w3, s_uni_w3, uni_threshold)

    # For unified perturbations that operate on sequences/snapshots (sparse_graph),
    # we can only test the graph-branch-level perturbation by re-loading cached
    # snapshots with k_hops=1. For DataFrame-level perturbations, we can't
    # re-build sequences without re-running the sequence builder — so we
    # restrict unified stress tests to graph-level perturbations only.
    uni_stress = {}
    logger.info("unified stress: sparse_graph (k_hops=1)", extra={"run_id": run_id})
    s_uni_w3_sparse, _, _ = _predict_unified(
        unified, Path(args.cache_dir), "W3", device, k_hops=1,
    )
    uni_stress["sparse_graph"] = _clean_metrics(y_uni_w3, s_uni_w3_sparse, uni_threshold)

    # Assemble report.
    def _deltas(clean, stress):
        return {
            "pr_auc_delta": stress["pr_auc"] - clean["pr_auc"],
            "roc_auc_delta": stress["roc_auc"] - clean["roc_auc"],
            "precision_delta": stress["precision"] - clean["precision"],
            "recall_delta": stress["recall"] - clean["recall"],
            "f1_delta": stress["f1"] - clean["f1"],
        }

    lgbm_stress_with_deltas = {
        name: {**metrics, **_deltas(lgbm_clean, metrics)}
        for name, metrics in lgbm_stress.items()
    }
    uni_stress_with_deltas = {
        name: {**metrics, **_deltas(uni_clean, metrics)}
        for name, metrics in uni_stress.items()
    }

    report = {
        "catalog_version": CATALOG_VERSION,
        "seed": seed,
        "thresholds": {
            "lightgbm_W2_selected": threshold,
            "unified_W2_selected": uni_threshold,
        },
        "lightgbm": {
            "clean": lgbm_clean,
            "stress": lgbm_stress_with_deltas,
        },
        "unified": {
            "clean": uni_clean,
            "stress": uni_stress_with_deltas,
        },
        "notes": {
            "unified_stress_scope": "Only sparse_graph (k_hops=1) is evaluated. "
                                    "DataFrame-level perturbations (noise, missingness, "
                                    "drop_identity) require re-running the sequence builder "
                                    "and snapshot sampler, which is deferred to a later run.",
        },
    }
    (run_dir / "robustness_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-015", "catalog_version": CATALOG_VERSION,
               "unified_run": args.unified_run},
    )

    # Console summary.
    print()
    print(f"=== Robustness Suite (catalog v{CATALOG_VERSION}) ===")
    print()
    print("--- LightGBM baseline ---")
    print(f"clean: PR-AUC {lgbm_clean['pr_auc']:.4f}, ROC-AUC {lgbm_clean['roc_auc']:.4f}")
    for name, m in lgbm_stress_with_deltas.items():
        print(f"{name}: PR-AUC {m['pr_auc']:.4f} ({m['pr_auc_delta']:+.4f}), "
              f"ROC-AUC {m['roc_auc']:.4f} ({m['roc_auc_delta']:+.4f})")
    print()
    print("--- Unified model ---")
    print(f"clean: PR-AUC {uni_clean['pr_auc']:.4f}, ROC-AUC {uni_clean['roc_auc']:.4f}")
    for name, m in uni_stress_with_deltas.items():
        print(f"{name}: PR-AUC {m['pr_auc']:.4f} ({m['pr_auc_delta']:+.4f}), "
              f"ROC-AUC {m['roc_auc']:.4f} ({m['roc_auc_delta']:+.4f})")
    print()

    logger.info("AG-015 complete", extra={"run_id": run_id, "ticket": "AG-015"})
    print(f"Wrote robustness report to {run_dir}")


if __name__ == "__main__":
    main()