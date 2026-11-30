"""Domain-constraint validity checks for generated fraud."""
from __future__ import annotations

import numpy as np
import pandas as pd


def repair_generated(
    df: pd.DataFrame, real_fraud: pd.DataFrame, seed: int = 0,
) -> pd.DataFrame:
    """Repair generated rows using domain constraints and real-fraud categories."""
    rng = np.random.default_rng(seed)
    out = df.copy()

    amt = pd.to_numeric(real_fraud["TransactionAmt"], errors="coerce")
    amt_max = amt.quantile(0.999)
    amt_max = float(amt_max) if pd.notna(amt_max) and np.isfinite(amt_max) else 0.01
    amt_max = max(0.01, amt_max)
    out["TransactionAmt"] = (
        pd.to_numeric(out["TransactionAmt"], errors="coerce")
        .clip(lower=0.01, upper=amt_max)
        .fillna(0.01)
    )

    categories = [
        ("ProductCD", ["W", "H", "C", "S", "R"]),
        ("card4", ["visa", "mastercard", "discover", "american express"]),
        ("card6", ["credit", "debit"]),
    ]
    for column, allowed in categories:
        if column not in out.columns:
            continue
        accepted = allowed + (["__MISSING__"] if column in {"card4", "card6"} else [])
        invalid = ~out[column].isin(accepted)
        if invalid.any():
            if column in real_fraud.columns:
                fills = real_fraud[column].dropna()
                fills = fills[fills.isin(allowed)]
            else:
                fills = pd.Series(dtype=object)
            choices = fills.to_numpy() if not fills.empty else np.asarray(allowed)
            out.loc[invalid, column] = rng.choice(choices, size=int(invalid.sum()))

    for column in [
        "addr1", "addr2", "D1", "D2", "D10", "D15", "C1", "C13", "C14",
    ]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").clip(lower=0.0)

    return out


def check_validity(df: pd.DataFrame) -> dict:
    """Return per-rule pass rates and overall validity fraction.

    Domain constraints (conservative, based on IEEE-CIS schema):
    - TransactionAmt > 0
    - ProductCD in {W, H, C, S, R}
    - card4 in {visa, mastercard, discover, american express, __MISSING__}
    - card6 in {credit, debit, __MISSING__}
    - addr1, addr2 ≥ 0 when present
    - D1, D2, D10, D15 ≥ 0 when present (Vesta time deltas)
    - C1, C13, C14 ≥ 0 (Vesta counts)
    """
    n = len(df)
    if n == 0:
        return {"validity": 0.0, "n": 0}

    rules = {
        "TransactionAmt>0": (df["TransactionAmt"] > 0),
        "ProductCD_valid": df["ProductCD"].isin(["W", "H", "C", "S", "R"]),
        "card4_valid": df["card4"].isin(["visa", "mastercard", "discover",
                                         "american express", "__MISSING__"]),
        "card6_valid": df["card6"].isin(["credit", "debit", "__MISSING__"]),
        "addr_nonneg": (df["addr1"].fillna(0) >= 0) & (df["addr2"].fillna(0) >= 0),
        "D_nonneg": (df["D1"].fillna(0) >= 0) & (df["D2"].fillna(0) >= 0)
                    & (df["D10"].fillna(0) >= 0) & (df["D15"].fillna(0) >= 0),
        "C_nonneg": (df["C1"].fillna(0) >= 0) & (df["C13"].fillna(0) >= 0)
                    & (df["C14"].fillna(0) >= 0),
    }
    all_pass = pd.concat(list(rules.values()), axis=1).all(axis=1)

    return {
        "n": n,
        "validity": float(all_pass.mean()),
        "per_rule": {k: float(v.mean()) for k, v in rules.items()},
    }