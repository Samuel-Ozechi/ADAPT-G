import pandas as pd

from adapt_g.generative.validity import check_validity, repair_generated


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


def test_repair_generated_enforces_domain_constraints_deterministically():
    real_fraud = _valid_df(20)
    real_fraud["TransactionAmt"] = range(1, 21)
    generated = _valid_df(4)
    generated["TransactionAmt"] = [-5.0, 10.0, 100.0, float("nan")]
    generated["ProductCD"] = ["Z", "W", None, "H"]
    generated["card4"] = ["unknown", "visa", None, "discover"]
    generated["card6"] = ["unknown", "credit", None, "debit"]
    for column in ["addr1", "addr2", "D1", "D2", "D10", "D15", "C1", "C13", "C14"]:
        generated.loc[0, column] = -1.0

    repaired = repair_generated(generated, real_fraud, seed=17)
    repaired_again = repair_generated(generated, real_fraud, seed=17)

    assert check_validity(repaired)["validity"] == 1.0
    assert repaired.equals(repaired_again)
    assert generated.loc[0, "TransactionAmt"] == -5.0
    assert repaired["TransactionAmt"].between(0.01, 20.0).all()
    for column in ["addr1", "addr2", "D1", "D2", "D10", "D15", "C1", "C13", "C14"]:
        assert (repaired[column] >= 0.0).all()


def test_repair_generated_falls_back_to_valid_category_when_real_vocab_empty():
    generated = _valid_df(1)
    generated.loc[0, "ProductCD"] = "invalid"
    real_fraud = _valid_df(1)
    real_fraud["ProductCD"] = "invalid"

    repaired = repair_generated(generated, real_fraud, seed=0)

    assert repaired.loc[0, "ProductCD"] in {"W", "H", "C", "S", "R"}
    assert check_validity(repaired)["validity"] == 1.0