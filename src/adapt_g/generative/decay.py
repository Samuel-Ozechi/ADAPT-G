"""Extrapolation decay metrics: how does augmentation utility decay with
temporal distance?

For a generator trained on W0 and evaluated on two future horizons (W1 near,
W3 far), compute:

- gap_W1 = PR_AUC(W1, augmented) − PR_AUC(W1, real only)
- gap_W3 = PR_AUC(W3, augmented) − PR_AUC(W3, real only)
- decay_absolute = gap_W1 − gap_W3
- decay_relative = (gap_W1 − gap_W3) / gap_W1   (when gap_W1 > 0)
- survival_ratio = gap_W3 / gap_W1              (when gap_W1 > 0)

Interpretation:
- survival_ratio > 0.7: augmentation generalizes well to far-future.
- survival_ratio 0.3–0.7: partial decay; augmentation has a temporal horizon.
- survival_ratio 0–0.3: rapid decay; augmentation useful only near-future.
- survival_ratio < 0: augmentation hurts far-future.
"""
from __future__ import annotations


def extrapolation_decay(gap_w1: float, gap_w3: float) -> dict:
    """Compute decay metrics between W1 and W3 extrapolation gaps."""
    decay_abs = gap_w1 - gap_w3
    decay_rel = (decay_abs / gap_w1) if gap_w1 > 0 else None
    survival = (gap_w3 / gap_w1) if gap_w1 > 0 else None

    if survival is None:
        interpretation = "undefined (W1 gap <= 0)"
    elif survival < 0:
        interpretation = "far-future regression: augmentation hurts W3"
    elif survival < 0.3:
        interpretation = "rapid decay: augmentation useful only near-future"
    elif survival < 0.7:
        interpretation = "partial decay: augmentation has a temporal horizon"
    else:
        interpretation = "strong generalization: augmentation holds at W3"

    return {
        "gap_W1": float(gap_w1),
        "gap_W3": float(gap_w3),
        "decay_absolute": float(decay_abs),
        "decay_relative": float(decay_rel) if decay_rel is not None else None,
        "survival_ratio": float(survival) if survival is not None else None,
        "interpretation": interpretation,
    }