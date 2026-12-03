"""Seed variance and reproducibility metrics."""
from __future__ import annotations

import numpy as np


def compute_seed_variance(metrics_by_seed: dict[int, dict]) -> dict:
    """Given {seed: {pr_auc, roc_auc, precision, recall, f1}}, compute
    mean, std, min, max across seeds for each metric."""
    if not metrics_by_seed:
        return {}
    keys = set(metrics_by_seed[0].keys()) if 0 in metrics_by_seed else \
           set(next(iter(metrics_by_seed.values())).keys())
    out = {}
    for k in keys:
        vals = [m[k] for m in metrics_by_seed.values() if k in m and m[k] is not None]
        if not vals:
            out[k] = None
            continue
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "n_seeds": len(vals),
        }
    return out