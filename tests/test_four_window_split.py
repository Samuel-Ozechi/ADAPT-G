import numpy as np
import pandas as pd
import pytest

from adapt_g.data.splits import four_window_split


def _toy(n: int = 1000):
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 10,
        "isFraud": np.random.default_rng(0).integers(0, 2, n),
    })


def test_four_window_split_sizes():
    df = _toy(1000)
    W0, W1, W2, W3, bounds = four_window_split(
        df, w0_frac=0.6, w1_frac=0.1, w2_frac=0.15, w3_frac=0.15,
    )
    assert bounds.n_W0 == 600
    assert bounds.n_W1 == 100
    assert bounds.n_W2 == 150
    assert bounds.n_W3 == 150
    assert len(W0) + len(W1) + len(W2) + len(W3) == len(df)


def test_four_window_split_chronological():
    df = _toy(1000)
    W0, W1, W2, W3, bounds = four_window_split(df)
    assert W0["TransactionDT"].max() <= bounds.t0_max
    assert W1["TransactionDT"].min() > bounds.t0_max
    assert W1["TransactionDT"].max() <= bounds.t1_max
    assert W2["TransactionDT"].min() > bounds.t1_max
    assert W2["TransactionDT"].max() <= bounds.t2_max
    assert W3["TransactionDT"].min() > bounds.t2_max


def test_four_window_split_requires_unit_sum():
    df = _toy(100)
    with pytest.raises(ValueError):
        four_window_split(df, w0_frac=0.5, w1_frac=0.2, w2_frac=0.2, w3_frac=0.2)


def test_four_window_split_disjoint_and_exhaustive():
    df = _toy(500)
    W0, W1, W2, W3, _ = four_window_split(df)
    ids = set(W0["TransactionID"]) | set(W1["TransactionID"]) | \
          set(W2["TransactionID"]) | set(W3["TransactionID"])
    assert ids == set(df["TransactionID"])
    assert len(W0) + len(W1) + len(W2) + len(W3) == len(df)
    # Disjoint.
    for a, b in [(W0, W1), (W1, W2), (W2, W3), (W0, W3)]:
        assert not (set(a["TransactionID"]) & set(b["TransactionID"]))


def test_four_window_split_deterministic():
    df = _toy(500)
    W0a, W1a, W2a, W3a, _ = four_window_split(df)
    W0b, W1b, W2b, W3b, _ = four_window_split(df)
    assert list(W0a["TransactionID"]) == list(W0b["TransactionID"])
    assert list(W3a["TransactionID"]) == list(W3b["TransactionID"])