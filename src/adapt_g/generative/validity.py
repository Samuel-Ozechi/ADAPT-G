"""Domain-constraint validity checks for generated fraud."""
from __future__ import annotations

import pandas as pd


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