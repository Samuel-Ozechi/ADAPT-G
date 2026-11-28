"""Selective prediction analysis with per-coverage threshold selection.

Two modes:
- fixed_threshold: use one threshold across all coverage levels
  (the "as-deployed" reality if you commit to one operating point).
- per_coverage_threshold: for each coverage level, select the max-F1
  threshold on the retained validation subset, then evaluate on the
  retained test subset at that coverage (the "best-case" selective).

Also reports precision-at-fixed-alert-budget (last N rows) for operational
interpretability.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def _metrics_at_threshold(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    pred = (s >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _best_threshold_on_subset(y: np.ndarray, s: np.ndarray) -> float:
    """Select max-F1 threshold on a subset (uses a grid; deterministic)."""
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    thresholds = np.linspace(0, 1, 201)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        f1 = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1 + 1e-9:
            best_f1, best_t = f1, float(t)
    return best_t


def selective_report(
    y_true: np.ndarray,
    y_score: np.ndarray,
    uncertainty: np.ndarray,
    threshold: float,
    coverages: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 0.95),
    val_y: np.ndarray | None = None,
    val_score: np.ndarray | None = None,
    val_uncertainty: np.ndarray | None = None,
) -> dict:
    """If val_* provided, also produce per-coverage-threshold selective report."""
    order = np.argsort(uncertainty)
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    u_sorted = uncertainty[order]

    fixed_rows = []
    for c in coverages:
        k = int(len(y_true) * c)
        if k == 0:
            continue
        metrics = _metrics_at_threshold(y_sorted[:k], s_sorted[:k], threshold)
        fixed_rows.append({
            "coverage": float(c), "retained": k,
            "uncertainty_threshold": float(u_sorted[k - 1]),
            **metrics,
        })

    result = {
        "threshold_used": float(threshold),
        "full_set": _metrics_at_threshold(y_true, y_score, threshold),
        "fixed_threshold": fixed_rows,
    }

    if val_y is not None and val_score is not None and val_uncertainty is not None:
        val_order = np.argsort(val_uncertainty)
        val_y_sorted = val_y[val_order]
        val_s_sorted = val_score[val_order]

        per_cov_rows = []
        for c in coverages:
            k_val = int(len(val_y) * c)
            k_te = int(len(y_true) * c)
            if k_val == 0 or k_te == 0:
                continue
            # Select threshold on retained val subset.
            t_c = _best_threshold_on_subset(val_y_sorted[:k_val], val_s_sorted[:k_val])
            # Apply to retained test subset.
            metrics = _metrics_at_threshold(y_sorted[:k_te], s_sorted[:k_te], t_c)
            per_cov_rows.append({
                "coverage": float(c),
                "retained_val": k_val, "retained_test": k_te,
                "selected_threshold": t_c,
                **metrics,
            })
        result["per_coverage_threshold"] = per_cov_rows

    return result