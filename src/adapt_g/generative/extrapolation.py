"""Extrapolation gap metrics for Option B.

Measures how much a generator trained on window W0 improves downstream
detection on window W1 (near-future) and W3 (far-future).

Extrapolation gap = PR_AUC(target, real + gen) − PR_AUC(target, real only)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_downstream(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seed: int = 0,
    pos_weight: float = 1.0,
) -> dict:
    """Train a small LightGBM on train_df, evaluate on eval_df."""
    import lightgbm as lgb

    X_tr = train_df[feature_cols].copy()
    y_tr = train_df[target_col].values
    X_ev = eval_df[feature_cols].copy()
    y_ev = eval_df[target_col].values

    # Convert any non-numeric column (object, string, pandas category with
    # string values, etc.) to a category dtype LightGBM accepts. Use a shared
    # category set so train/eval agree on the encoding.
    for c in feature_cols:
        if X_tr[c].dtype == object or X_tr[c].dtype == "string":
            cats = pd.Categorical(
                pd.concat([X_tr[c], X_ev[c]], ignore_index=True)
            ).categories
            X_tr[c] = pd.Categorical(X_tr[c], categories=cats)
            X_ev[c] = pd.Categorical(X_ev[c], categories=cats)

    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X_tr, y_tr)
    s = model.predict_proba(X_ev)[:, 1]

    return {
        "pr_auc": float(average_precision_score(y_ev, s))
                  if len(np.unique(y_ev)) > 1 else float("nan"),
        "roc_auc": float(roc_auc_score(y_ev, s))
                   if len(np.unique(y_ev)) > 1 else float("nan"),
        "n_train": int(len(y_tr)),
        "n_train_fraud": int(y_tr.sum()),
        "n_eval": int(len(y_ev)),
        "n_eval_fraud": int(y_ev.sum()),
    }


def extrapolation_gap(
    pr_auc_baseline: float, pr_auc_augmented: float,
) -> dict:
    """PR-AUC lift from augmentation, as an extrapolation gap."""
    return {
        "pr_auc_baseline": float(pr_auc_baseline),
        "pr_auc_augmented": float(pr_auc_augmented),
        "gap": float(pr_auc_augmented - pr_auc_baseline),
        "gap_relative": float(
            (pr_auc_augmented - pr_auc_baseline) / pr_auc_baseline
        ) if pr_auc_baseline > 0 else None,
    }