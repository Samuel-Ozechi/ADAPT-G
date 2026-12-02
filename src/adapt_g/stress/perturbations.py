"""Application functions for perturbations.

Each perturbation is deterministic given the seed and produces a perturbed
copy of the input. No global state; no modifications to the caller's data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from adapt_g.stress.catalog import get_perturbation


def apply_perturbation(
    df: pd.DataFrame,
    name: str,
    train_stats: dict,
    seed: int = 0,
) -> pd.DataFrame:
    """Apply a named perturbation to a DataFrame. Returns a new DataFrame.

    train_stats carries any statistics needed to calibrate the perturbation
    (e.g., amount_std). Must be computed on the training fold.
    """
    spec = get_perturbation(name)
    rng = np.random.default_rng(seed)
    out = df.copy()

    if name == "gaussian_noise_amount":
        std = train_stats.get("amount_std", 1.0) * spec.params["noise_frac_of_std"]
        noise = rng.normal(0.0, std, size=len(out))
        out["TransactionAmt"] = (out["TransactionAmt"] + noise).clip(lower=0.01)

    elif name == "gaussian_noise_time":
        bound = spec.params["jitter_seconds"]
        # Treat jitter_seconds as the absolute bound (±), per the catalog's
        # domain constraint ("bounded to ±5 minutes"), not as the std. A
        # half-normal gives values in [-bound, bound] concentrated near 0.
        noise = rng.normal(0.0, bound / 2.0, size=len(out))
        noise = np.clip(noise, -bound, bound)
        out["TransactionDT"] = (out["TransactionDT"] + noise).clip(lower=0.0)

    elif name == "categorical_swap_domain":
        top20 = train_stats.get("top_email_domains", [])
        if top20 and "P_emaildomain" in out.columns:
            mask = out["P_emaildomain"].isin(top20)
            choices = rng.choice(top20, size=mask.sum())
            current = out.loc[mask, "P_emaildomain"].values
            # Avoid no-ops: if choice == current, resample once.
            same = choices == current
            if same.any():
                resample = rng.choice(top20, size=same.sum())
                choices[same] = resample
            out.loc[mask, "P_emaildomain"] = choices

    elif name in ("random_missing_5pct", "random_missing_20pct"):
        pct = spec.params["pct"]
        num_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])
                    and c != "TransactionDT" and c != "isFraud"]
        for c in num_cols:
            mask = rng.random(len(out)) < pct
            out.loc[mask, c] = np.nan

    elif name == "time_shift_forward":
        out["TransactionDT"] = out["TransactionDT"] + spec.params["shift_seconds"]

    elif name == "drop_identity":
        id_cols = [c for c in out.columns if c.startswith("id_") or c in ("DeviceType", "DeviceInfo")]
        for c in id_cols:
            out[c] = np.nan

    elif name == "sparse_graph":
        # Placeholder: sparse_graph is applied at the sampler level, not on the DataFrame.
        # This function is a no-op for the DataFrame path; the unified model's
        # evaluation script handles it separately by re-sampling with k_hops=1.
        pass

    else:
        raise KeyError(f"unknown perturbation: {name}")

    return out


def evaluate_under_perturbation(
    df: pd.DataFrame,
    name: str,
    train_stats: dict,
    model_predict_fn,
    threshold: float,
    seed: int = 0,
) -> dict:
    """Apply perturbation, predict, compute metrics at the clean threshold."""
    from sklearn.metrics import (
        average_precision_score, roc_auc_score, f1_score,
        precision_score, recall_score, confusion_matrix,
    )

    if name == "sparse_graph":
        raise ValueError(
            "sparse_graph requires the unified model's sampler; "
            "handled separately by the evaluation script."
        )

    perturbed = apply_perturbation(df, name, train_stats, seed)
    y = perturbed["isFraud"].values
    s = model_predict_fn(perturbed)

    if len(np.unique(y)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"),
                "flag": "single_class"}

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