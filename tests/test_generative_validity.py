import pandas as pd

from adapt_g.generative.validity import check_validity


def _valid_df(n=10):
    return pd.DataFrame({
        "TransactionAmt": [10.0] * n,
        "ProductCD": ["W"] * n,
        "card4": ["visa"] * n,
        "card6": ["credit"] * n,
        "addr1": [100.0] * n,
        "addr2": [87.0] * n,
        "D1": [1.0] * n, "D2": [2.0] * n, "D10": [3.0] * n, "D15": [4.0] * n,
        "C1": [1.0] * n, "C13": [2.0] * n, "C14": [3.0] * n,
    })


def test_all_valid():
    r = check_validity(_valid_df())
    assert r["validity"] == 1.0
    assert all(v == 1.0 for v in r["per_rule"].values())


def test_negative_amount_invalid():
    df = _valid_df()
    df.loc[0, "TransactionAmt"] = -5.0
    r = check_validity(df)
    assert r["validity"] == 0.9


def test_invalid_product_invalid():
    df = _valid_df()
    df.loc[0, "ProductCD"] = "Z"
    r = check_validity(df)
    assert r["validity"] == 0.9
    assert r["per_rule"]["ProductCD_valid"] == 0.9