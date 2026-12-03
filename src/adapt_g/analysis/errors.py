"""Error characterization for fraud detection predictions.

Given y_true, y_score, and a threshold, classify each prediction as:
  - TP (true positive), FP (false positive), TN (true negative), FN (false negative)

Then aggregate errors by operational dimensions:
  - Transaction amount bucket
  - Time-of-day bucket
  - Card type
  - Product code
  - Has identity
  - Graph snapshot size

The output is an error taxonomy that tells the paper where the model fails
and how failures are concentrated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ErrorClass:
    TP = "TP"
    FP = "FP"
    TN = "TN"
    FN = "FN"


def classify_errors(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> np.ndarray:
    """Return array of 'TP', 'FP', 'TN', 'FN' labels per prediction."""
    y_pred = (y_score >= threshold).astype(int)
    labels = np.full(len(y_true), "", dtype=object)
    labels[(y_true == 1) & (y_pred == 1)] = ErrorClass.TP
    labels[(y_true == 0) & (y_pred == 1)] = ErrorClass.FP
    labels[(y_true == 0) & (y_pred == 0)] = ErrorClass.TN
    labels[(y_true == 1) & (y_pred == 0)] = ErrorClass.FN
    return labels


def _amount_bucket(amt: float) -> str:
    if pd.isna(amt): return "unknown"
    if amt < 50: return "<50"
    if amt < 200: return "50-200"
    if amt < 1000: return "200-1000"
    if amt < 10000: return "1000-10000"
    return "10000+"


def _time_bucket(dt_seconds: float) -> str:
    if pd.isna(dt_seconds): return "unknown"
    hour = (float(dt_seconds) / 3600.0) % 24.0
    if hour < 6: return "00-06"
    if hour < 12: return "06-12"
    if hour < 18: return "12-18"
    return "18-24"


def _graph_size_bucket(n_nodes: int) -> str:
    if n_nodes <= 1: return "isolated"
    if n_nodes < 20: return "sparse"
    return "dense"


def _enrich(df: pd.DataFrame, ids: np.ndarray, snapshots: list) -> pd.DataFrame:
    """Attach classification dimensions to a DataFrame of predictions."""
    df = df.copy()
    df["amount_bucket"] = df["TransactionAmt"].apply(_amount_bucket)
    df["time_bucket"] = df["TransactionDT"].apply(_time_bucket)
    df["card_type"] = df.get("card4", "unknown").astype("string").fillna("unknown")
    df["product_code"] = df.get("ProductCD", "unknown").astype("string").fillna("unknown")
    df["has_identity"] = df.get("has_identity", 0).astype(int)
    # Graph size requires aligning to snapshot ids — skip if snapshots not aligned.
    if snapshots is not None and len(snapshots) == len(df):
        df["graph_size"] = [_graph_size_bucket(len(s.nodes)) for s in snapshots]
    else:
        df["graph_size"] = "unknown"
    return df


def aggregate_by_partition(
    df: pd.DataFrame, partition_col: str, error_col: str = "error_class",
) -> dict:
    """For a partition column, compute TP/FP/TN/FN counts and error rates."""
    g = df.groupby(partition_col, dropna=False)[error_col].value_counts().unstack(fill_value=0)
    # Ensure all four columns exist.
    for c in (ErrorClass.TP, ErrorClass.FP, ErrorClass.TN, ErrorClass.FN):
        if c not in g.columns:
            g[c] = 0
    g["n"] = g.sum(axis=1)
    g["fraud_rate"] = (g[ErrorClass.TP] + g[ErrorClass.FN]) / g["n"].clip(lower=1)
    g["precision"] = g[ErrorClass.TP] / (g[ErrorClass.TP] + g[ErrorClass.FP]).clip(lower=1)
    g["recall"] = g[ErrorClass.TP] / (g[ErrorClass.TP] + g[ErrorClass.FN]).clip(lower=1)
    g["fp_share"] = g[ErrorClass.FP] / max(g[ErrorClass.FP].sum(), 1)
    g["fn_share"] = g[ErrorClass.FN] / max(g[ErrorClass.FN].sum(), 1)
    return {
        str(k): {
            "n": int(v["n"]),
            "tp": int(v[ErrorClass.TP]),
            "fp": int(v[ErrorClass.FP]),
            "tn": int(v[ErrorClass.TN]),
            "fn": int(v[ErrorClass.FN]),
            "fraud_rate": float(v["fraud_rate"]),
            "precision": float(v["precision"]),
            "recall": float(v["recall"]),
            "fp_share": float(v["fp_share"]),
            "fn_share": float(v["fn_share"]),
        }
        for k, v in g.iterrows()
    }


def generate_error_taxonomy(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    test_df: pd.DataFrame,
    test_ids: np.ndarray,
    snapshots: list | None = None,
) -> dict:
    """Full error taxonomy: TP/FP/TN/FN + partition aggregations."""
    errors = classify_errors(y_true, y_score, threshold)

    # Align test_df rows with the prediction order by TransactionID.
    test_df = test_df.set_index("TransactionID")
    aligned = test_df.reindex(test_ids).reset_index()
    aligned["error_class"] = errors

    enriched = _enrich(aligned, test_ids, snapshots)

    totals = enriched["error_class"].value_counts().to_dict()
    overall = {
        "tp": int(totals.get(ErrorClass.TP, 0)),
        "fp": int(totals.get(ErrorClass.FP, 0)),
        "tn": int(totals.get(ErrorClass.TN, 0)),
        "fn": int(totals.get(ErrorClass.FN, 0)),
        "n": len(enriched),
    }
    overall["precision"] = overall["tp"] / max(overall["tp"] + overall["fp"], 1)
    overall["recall"] = overall["tp"] / max(overall["tp"] + overall["fn"], 1)

    partitions = {}
    for col in ("amount_bucket", "time_bucket", "card_type",
                "product_code", "has_identity", "graph_size"):
        try:
            partitions[col] = aggregate_by_partition(enriched, col)
        except Exception as e:
            partitions[col] = {"error": str(e)}

    return {
        "threshold": float(threshold),
        "overall": overall,
        "partitions": partitions,
    }