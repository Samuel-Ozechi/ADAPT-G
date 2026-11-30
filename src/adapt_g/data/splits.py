"""Chronological splitting on TransactionDT with entity-overlap reporting."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    train_max_dt: float
    val_max_dt: float
    train_q: float
    val_q: float
    n_train: int
    n_val: int
    n_test: int
    train_fraud_rate: float
    val_fraud_rate: float
    test_fraud_rate: float


@dataclass(frozen=True)
class EntityOverlap:
    entity: str
    train_entities: int
    val_entities: int
    test_entities: int
    val_seen_in_train: int
    test_seen_in_train: int
    test_seen_in_val: int
    val_seen_frac: float
    test_seen_frac: float


def chronological_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    id_col: str = "TransactionID",
    target_col: str = "isFraud",
    train_end_q: float = 0.8,
    val_end_q: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitBoundaries]:
    """Split by quantiles of time_col. Deterministic tie-break on id_col."""
    if not (0.0 < train_end_q < val_end_q < 1.0):
        raise ValueError("Require 0 < train_end_q < val_end_q < 1")

    df = df.sort_values([time_col, id_col], kind="mergesort").reset_index(drop=True)
    # Use observed timestamps rather than interpolated values, ensuring the
    # stored boundaries are valid dataset times and deterministic at ties.
    train_max_dt = float(df[time_col].quantile(train_end_q, interpolation="lower"))
    val_max_dt = float(df[time_col].quantile(val_end_q, interpolation="lower"))

    train = df[df[time_col] <= train_max_dt]
    val = df[(df[time_col] > train_max_dt) & (df[time_col] <= val_max_dt)]
    test = df[df[time_col] > val_max_dt]

    bounds = SplitBoundaries(
        train_max_dt=train_max_dt,
        val_max_dt=val_max_dt,
        train_q=train_end_q,
        val_q=val_end_q,
        n_train=len(train),
        n_val=len(val),
        n_test=len(test),
        train_fraud_rate=float(train[target_col].mean()) if len(train) else float("nan"),
        val_fraud_rate=float(val[target_col].mean()) if len(val) else float("nan"),
        test_fraud_rate=float(test[target_col].mean()) if len(test) else float("nan"),
    )
    return train, val, test, bounds


def entity_overlap_report(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    entity_cols: Iterable[str],
) -> list[EntityOverlap]:
    """Compute how many entities in val/test were seen in earlier folds.

    Documented for AG-004; used by the split report. High overlap means
    entity-level leakage is a real risk; low overlap means cold-start stress.
    """
    rows: list[EntityOverlap] = []
    for col in entity_cols:
        # Use observed timestamps rather than interpolated values, ensuring the
        # stored boundaries are valid dataset times and deterministic at ties.
        train_max_dt = float(df[time_col].quantile(train_end_q, interpolation="lower"))
        val_max_dt = float(df[time_col].quantile(val_end_q, interpolation="lower"))
        train_ids = set(train[col].dropna().unique())
        val_ids = set(val[col].dropna().unique())
        test_ids = set(test[col].dropna().unique())
        val_seen = len(val_ids & train_ids)
        test_seen_tr = len(test_ids & train_ids)
        test_seen_val = len(test_ids & val_ids)
        rows.append(EntityOverlap(
            entity=col,
            train_entities=len(train_ids),
            val_entities=len(val_ids),
            test_entities=len(test_ids),
            val_seen_in_train=val_seen,
            test_seen_in_train=test_seen_tr,
            test_seen_in_val=test_seen_val,
            val_seen_frac=val_seen / len(val_ids) if val_ids else 0.0,
            test_seen_frac=test_seen_tr / len(test_ids) if test_ids else 0.0,
        ))
    return rows


def bounds_as_dict(bounds: SplitBoundaries) -> dict:
    return asdict(bounds)

@dataclass(frozen=True)
class FourWindowBoundaries:
    t0_max: float
    t1_max: float
    t2_max: float
    q0: float
    q1: float
    q2: float
    n_W0: int
    n_W1: int
    n_W2: int
    n_W3: int
    fraud_rate_W0: float
    fraud_rate_W1: float
    fraud_rate_W2: float
    fraud_rate_W3: float


def four_window_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    id_col: str = "TransactionID",
    target_col: str = "isFraud",
    w0_frac: float = 0.60,
    w1_frac: float = 0.10,
    w2_frac: float = 0.15,
    w3_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, FourWindowBoundaries]:
    """Split into W0/W1/W2/W3 by chronological quantiles.

    W0: training (detector + generator)
    W1: generator-dev (extrapolation validation)
    W2: detector-validation (threshold selection)
    W3: final test (untouched until final evaluation)
    """
    if not abs(w0_frac + w1_frac + w2_frac + w3_frac - 1.0) < 1e-6:
        raise ValueError("window fractions must sum to 1.0")

    df = df.sort_values([time_col, id_col], kind="mergesort").reset_index(drop=True)
    q0 = w0_frac
    q1 = w0_frac + w1_frac
    q2 = w0_frac + w1_frac + w2_frac
    t0 = float(df[time_col].quantile(q0))
    t1 = float(df[time_col].quantile(q1))
    t2 = float(df[time_col].quantile(q2))

    W0 = df[df[time_col] <= t0]
    W1 = df[(df[time_col] > t0) & (df[time_col] <= t1)]
    W2 = df[(df[time_col] > t1) & (df[time_col] <= t2)]
    W3 = df[df[time_col] > t2]

    bounds = FourWindowBoundaries(
        t0_max=t0, t1_max=t1, t2_max=t2,
        q0=q0, q1=q1, q2=q2,
        n_W0=len(W0), n_W1=len(W1), n_W2=len(W2), n_W3=len(W3),
        fraud_rate_W0=float(W0[target_col].mean()) if len(W0) else float("nan"),
        fraud_rate_W1=float(W1[target_col].mean()) if len(W1) else float("nan"),
        fraud_rate_W2=float(W2[target_col].mean()) if len(W2) else float("nan"),
        fraud_rate_W3=float(W3[target_col].mean()) if len(W3) else float("nan"),
    )
    return W0, W1, W2, W3, bounds

# ---- Four-window split (Option B) ----

@dataclass(frozen=True)
class FourWindowBoundaries:
    t0_max: float
    t1_max: float
    t2_max: float
    q0: float
    q1: float
    q2: float
    n_W0: int
    n_W1: int
    n_W2: int
    n_W3: int
    fraud_rate_W0: float
    fraud_rate_W1: float
    fraud_rate_W2: float
    fraud_rate_W3: float


def four_window_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    id_col: str = "TransactionID",
    target_col: str = "isFraud",
    w0_frac: float = 0.60,
    w1_frac: float = 0.10,
    w2_frac: float = 0.15,
    w3_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, FourWindowBoundaries]:
    """Split into W0/W1/W2/W3 by chronological quantiles.

    W0: training (detector + generator)
    W1: generator-dev (extrapolation validation)
    W2: detector-validation (threshold selection)
    W3: final test (untouched until final evaluation)

    Ties broken by id_col ascending for determinism.
    """
    if not abs(w0_frac + w1_frac + w2_frac + w3_frac - 1.0) < 1e-6:
        raise ValueError(
            f"window fractions must sum to 1.0, got "
            f"{w0_frac + w1_frac + w2_frac + w3_frac}"
        )
    if not (w0_frac > 0 and w1_frac > 0 and w2_frac > 0 and w3_frac > 0):
        raise ValueError("all window fractions must be > 0")

    df = df.sort_values([time_col, id_col], kind="mergesort").reset_index(drop=True)
    q0 = w0_frac
    q1 = w0_frac + w1_frac
    q2 = w0_frac + w1_frac + w2_frac
    t0 = float(df[time_col].quantile(q0))
    t1 = float(df[time_col].quantile(q1))
    t2 = float(df[time_col].quantile(q2))

    W0 = df[df[time_col] <= t0]
    W1 = df[(df[time_col] > t0) & (df[time_col] <= t1)]
    W2 = df[(df[time_col] > t1) & (df[time_col] <= t2)]
    W3 = df[df[time_col] > t2]

    bounds = FourWindowBoundaries(
        t0_max=t0, t1_max=t1, t2_max=t2,
        q0=q0, q1=q1, q2=q2,
        n_W0=len(W0), n_W1=len(W1), n_W2=len(W2), n_W3=len(W3),
        fraud_rate_W0=float(W0[target_col].mean()) if len(W0) else float("nan"),
        fraud_rate_W1=float(W1[target_col].mean()) if len(W1) else float("nan"),
        fraud_rate_W2=float(W2[target_col].mean()) if len(W2) else float("nan"),
        fraud_rate_W3=float(W3[target_col].mean()) if len(W3) else float("nan"),
    )
    return W0, W1, W2, W3, bounds