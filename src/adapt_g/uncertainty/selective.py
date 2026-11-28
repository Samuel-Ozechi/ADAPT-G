"""Selective prediction analysis: abstain on high-uncertainty cases.

For a given uncertainty ranking (ascending = most confident first), retain
the top-c fraction and report precision/recall/accuracy on the retained set.
Also reports precision@k for fixed alert budgets.
"""
from __future__ import annotations

import numpy as np


def _metrics_at_threshold(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    pred = (s >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def selective_report(
    y_true: np.ndarray,
    y_score: np.ndarray,
    uncertainty: np.ndarray,
    threshold: float,
    coverages: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 0.95),
) -> dict:
    """For each coverage level, retain lowest-uncertainty fraction, report metrics."""
    order = np.argsort(uncertainty)  # ascending: most confident first
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    u_sorted = uncertainty[order]

    coverage_rows = []
    for c in coverages:
        k = int(len(y_true) * c)
        if k == 0:
            continue
        metrics = _metrics_at_threshold(y_sorted[:k], s_sorted[:k], threshold)
        coverage_rows.append({
            "coverage": float(c),
            "retained": k,
            "uncertainty_threshold": float(u_sorted[k - 1]) if k > 0 else None,
            **metrics,
        })

    # Baseline: full set.
    full = _metrics_at_threshold(y_true, y_score, threshold)

    return {
        "threshold_used": float(threshold),
        "full_set": full,
        "coverage_rows": coverage_rows,
    }