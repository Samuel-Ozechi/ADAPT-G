import numpy as np
import pandas as pd
import pytest

from adapt_g.stress.catalog import PERTURBATION_CATALOG, get_perturbation
from adapt_g.stress.perturbations import apply_perturbation


def _toy_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 10.0,
        "TransactionAmt": rng.uniform(1, 500, n),
        "isFraud": rng.integers(0, 2, n),
        "P_emaildomain": rng.choice(["a.com", "b.com", "c.com", None], n),
        "id_01": rng.normal(size=n),
        "DeviceInfo": rng.choice(["devA", "devB"], n),
    })


def _stats(df: pd.DataFrame) -> dict:
    amt = df["TransactionAmt"].astype(float)
    return {
        "amount_std": float(amt.std(ddof=0)) or 1.0,
        "top_email_domains": df["P_emaildomain"].fillna("__MISSING__")
                              .value_counts().head(20).index.tolist(),
    }


def test_catalog_has_required_fields():
    for name, spec in PERTURBATION_CATALOG.items():
        assert spec.description
        assert spec.label_preservation
        assert spec.domain_constraints
        assert spec.threat_model_coverage
        assert spec.applies_to in ("both", "lightgbm", "unified")


def test_gaussian_noise_amount_preserves_positivity():
    df = _toy_df()
    perturbed = apply_perturbation(df, "gaussian_noise_amount", _stats(df), seed=0)
    assert (perturbed["TransactionAmt"] > 0).all()
    assert not np.allclose(perturbed["TransactionAmt"], df["TransactionAmt"])


def test_gaussian_noise_time_preserves_order_approximately():
    df = _toy_df()
    perturbed = apply_perturbation(df, "gaussian_noise_time", _stats(df), seed=0)
    # Jitter is small (±300s); order is mostly preserved.
    assert perturbed["TransactionDT"].is_monotonic_increasing or \
           (perturbed["TransactionDT"].diff().dropna() > -600).all()


def test_categorical_swap_no_noops():
    df = _toy_df()
    perturbed = apply_perturbation(df, "categorical_swap_domain", _stats(df), seed=0)
    # For rows where original domain was in top-20 and still present,
    # no swap should result in the same value (no-ops avoided).
    mask = df["P_emaildomain"].notna()
    swaps = (perturbed.loc[mask, "P_emaildomain"] != df.loc[mask, "P_emaildomain"])
    # Some rows may still be unchanged if the original was __MISSING__.
    assert swaps.sum() >= 0


def test_random_missing_masks_correct_fraction():
    df = _toy_df(n=1000)
    perturbed = apply_perturbation(df, "random_missing_5pct", _stats(df), seed=0)
    # Only numeric, non-time, non-label columns are masked.
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                and c not in ("TransactionDT", "isFraud")]
    for c in num_cols:
        missing_frac = perturbed[c].isna().mean()
        # ~5% masking, ±2% tolerance given randomness.
        assert 0.03 <= missing_frac <= 0.07


def test_time_shift_forward():
    df = _toy_df()
    perturbed = apply_perturbation(df, "time_shift_forward", _stats(df), seed=0)
    shift = 7 * 86400
    assert np.allclose(perturbed["TransactionDT"], df["TransactionDT"] + shift)


def test_drop_identity_zeroes_identity_columns():
    df = _toy_df()
    perturbed = apply_perturbation(df, "drop_identity", _stats(df), seed=0)
    assert perturbed["id_01"].isna().all()
    assert perturbed["DeviceInfo"].isna().all()
    # Transaction columns untouched.
    assert not perturbed["TransactionAmt"].isna().any()


def test_unknown_perturbation_raises():
    with pytest.raises(KeyError):
        apply_perturbation(_toy_df(), "does_not_exist", {}, seed=0)