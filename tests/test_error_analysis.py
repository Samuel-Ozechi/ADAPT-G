import numpy as np
import pandas as pd

from adapt_g.analysis.errors import (
    classify_errors, aggregate_by_partition, generate_error_taxonomy,
)


def test_classify_errors_basic():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_score = np.array([0.9, 0.2, 0.8, 0.1, 0.6, 0.3])
    threshold = 0.5
    labels = classify_errors(y_true, y_score, threshold)
    assert labels.tolist() == ["TP", "FN", "FP", "TN", "TP", "TN"]


def test_aggregate_by_partition():
    df = pd.DataFrame({
        "bucket": ["A", "A", "B", "B", "A"],
        "error_class": ["TP", "FN", "FP", "TN", "TP"],
    })
    out = aggregate_by_partition(df, "bucket")
    assert out["A"]["tp"] == 2
    assert out["A"]["fn"] == 1
    assert out["B"]["fp"] == 1
    assert out["B"]["tn"] == 1


def test_taxonomy_with_amount_buckets():
    test_df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "TransactionAmt": [30, 100, 500, 2000],
        "TransactionDT": [1000, 10000, 50000, 70000],
        "card4": ["visa", "visa", "mastercard", "visa"],
        "ProductCD": ["W", "W", "H", "C"],
        "has_identity": [0, 1, 1, 0],
    })
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, 0.2, 0.8, 0.1])
    taxonomy = generate_error_taxonomy(
        y_true=y_true, y_score=y_score, threshold=0.5,
        test_df=test_df, test_ids=np.array([1, 2, 3, 4]), snapshots=None,
    )
    assert "amount_bucket" in taxonomy["partitions"]
    assert "<50" in taxonomy["partitions"]["amount_bucket"]
    assert taxonomy["overall"]["tp"] == 1
    assert taxonomy["overall"]["fn"] == 1
    assert taxonomy["overall"]["fp"] == 1
    assert taxonomy["overall"]["tn"] == 1