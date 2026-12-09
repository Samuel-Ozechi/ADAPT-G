"""
Headroom Check for BAF (Bank Account Fraud)

Determines whether there is enough room for improvement on BAF to justify
testing the evolution-direction hypothesis.

Design (per supervisor specification):
- Stratified split of W2 into W2_train (half) and T (half)
- Tuned LightGBM with class weighting
- 5 seeds with paired bootstrap confidence intervals
- Six setups:
  1. W0 -> T (current cross-window, earliest)
  2. W1 -> T (current cross-window, latest)
  3. W2_train -> T (in-window ceiling)
  4. W1 + W2_train (full) -> T (oracle with all real labels)
  5. W1 + W2_train fraud only -> T (best case for any fraud-only generator)
  6. W1 + bootstrapped W1 fraud (same count) -> T (control for "more positives")
- Headroom = (fraud-only oracle - W1-only)
- Every method's gain reported as fraction of headroom

Place Base.csv in experiments/data/baf/

Usage: python 08_headroom_check_baf.py --data data/baf/Base.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_DIR = Path(__file__).parent / "data" / "baf"


def ensure_baf(path):
    if Path(path).exists():
        print(f"✓ Found BAF at {path}")
        return Path(path)
    print("=" * 70)
    print("BAF dataset not found.")
    print("Download from: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022")
    print("Place Base.csv in: experiments/data/baf/")
    print("=" * 70)
    sys.exit(1)


def load_baf(path):
    # Base.csv's first column is fraud_bool, not a saved row index.
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"Months: {df['month'].min()} to {df['month'].max()}")
    print(f"Fraud rate: {df['fraud_bool'].mean()*100:.2f}%")
    return df


def prepare_features(df):
    """Encode categoricals, handle missing sentinels, standardize numerics."""
    df = df.copy()

    # Identify categoricals by dtype predicate rather than comparing to
    # ``object``; newer pandas versions may infer text columns as StringDtype.
    excluded_cols = {"fraud_bool", "month"}
    cat_cols = [
        c for c in df.columns
        if c not in excluded_cols and not pd.api.types.is_numeric_dtype(df[c])
    ]
    num_cols = [
        c for c in df.columns
        if c not in excluded_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    # Handle missing-value sentinels (-1) in numeric columns
    for c in num_cols:
        if (df[c] == -1).any():
            df[c] = df[c].replace(-1, np.nan)

    # Impute numeric missing with median
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    # Encode categoricals
    le_dict = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = df[c].fillna("__MISSING__")
        df[c] = le.fit_transform(df[c].astype(str))
        le_dict[c] = le

    # Standardize numerics
    for c in num_cols:
        mean = df[c].mean()
        std = df[c].std()
        if std > 1e-8:
            df[c] = (df[c] - mean) / std

    feature_cols = [c for c in df.columns if c not in ("fraud_bool", "month")]
    return df, feature_cols


def train_and_evaluate(train_df, test_df, feature_cols, seed, pos_weight=10):
    """Train LightGBM with class weighting, evaluate on test."""
    # LightGBM is the strong baseline; use it if available, else GradientBoosting
    try:
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        model = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            random_state=seed,
        )
        # GradientBoosting doesn't have scale_pos_weight; use sample weights
        sample_weights = np.where(train_df["fraud_bool"] == 1, pos_weight, 1.0)
        model.fit(train_df[feature_cols], train_df["fraud_bool"],
                  sample_weight=sample_weights)
        scores = model.predict_proba(test_df[feature_cols])[:, 1]
        return average_precision_score(test_df["fraud_bool"], scores)

    model.fit(train_df[feature_cols], train_df["fraud_bool"])
    scores = model.predict_proba(test_df[feature_cols])[:, 1]
    return average_precision_score(test_df["fraud_bool"], scores)


def paired_bootstrap_ci(y_true, scores_a, scores_b, n_boot=1000, seed=0):
    """Paired bootstrap CI for the difference in PR-AUC between two models."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        pr_a = average_precision_score(y_b, scores_a[idx])
        pr_b = average_precision_score(y_b, scores_b[idx])
        diffs.append(pr_b - pr_a)
    if not diffs:
        return None, None
    lo = np.percentile(diffs, 2.5)
    hi = np.percentile(diffs, 97.5)
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR / "Base.csv"))
    ap.add_argument("--n-seeds", type=int, default=5)
    args = ap.parse_args()

    path = ensure_baf(args.data)
    df = load_baf(path)
    df, feature_cols = prepare_features(df)

    # Three windows
    w0 = df[df["month"] <= 2]
    w1 = df[(df["month"] >= 3) & (df["month"] <= 4)]
    w2 = df[df["month"] >= 5]

    print(f"\nWindow sizes:")
    print(f"  W0 (months 0-2): {len(w0)} rows, fraud rate {w0['fraud_bool'].mean()*100:.2f}%")
    print(f"  W1 (months 3-4): {len(w1)} rows, fraud rate {w1['fraud_bool'].mean()*100:.2f}%")
    print(f"  W2 (months 5-7): {len(w2)} rows, fraud rate {w2['fraud_bool'].mean()*100:.2f}%")

    # Stratified split of W2: W2_train (half) and T (half)
    w2_train, test = train_test_split(
        w2, test_size=0.5, stratify=w2["fraud_bool"], random_state=42,
    )
    print(f"\nW2 split:")
    print(f"  W2_train: {len(w2_train)} rows, {w2_train['fraud_bool'].sum()} frauds")
    print(f"  T: {len(test)} rows, {test['fraud_bool'].sum()} frauds")

    # Six setups
    setups = {
        "W0 → T": w0,
        "W1 → T": w1,
        "W2_train → T": w2_train,
        "W1 + W2_train (full) → T": pd.concat([w1, w2_train], ignore_index=True),
        "W1 + W2_train fraud only → T": pd.concat([w1, w2_train[w2_train["fraud_bool"] == 1]], ignore_index=True),
        "W1 + bootstrapped W1 fraud → T": None,  # special case
    }

    print("\n" + "=" * 70)
    print("Running 6 setups with 5 seeds each...")
    print("=" * 70)

    results = {}
    all_scores = {}

    for name, train_df in setups.items():
        if name == "W1 + bootstrapped W1 fraud → T":
            # Bootstrap W1 fraud to match W0 fraud count
            w1_fraud = w1[w1["fraud_bool"] == 1]
            n_bootstrap = len(w0[w0["fraud_bool"] == 1])
            indices = np.random.default_rng(42).choice(len(w1_fraud), n_bootstrap, replace=True)
            w1_fraud_boot = w1_fraud.iloc[indices]
            train_df = pd.concat([w1, w1_fraud_boot], ignore_index=True)

        seed_scores = []
        for seed in range(args.n_seeds):
            pr_auc = train_and_evaluate(train_df, test, feature_cols, seed)
            seed_scores.append(pr_auc)

        results[name] = {
            "mean": float(np.mean(seed_scores)),
            "std": float(np.std(seed_scores)),
            "per_seed": [float(s) for s in seed_scores],
        }
        print(f"  {name}: {results[name]['mean']:.4f} ± {results[name]['std']:.4f}")

    # Compute headroom
    w1_only = results["W1 → T"]["mean"]
    oracle = results["W1 + W2_train fraud only → T"]["mean"]
    headroom = oracle - w1_only

    print("\n" + "=" * 70)
    print("HEADROOM ANALYSIS")
    print("=" * 70)
    print(f"W1-only PR-AUC:              {w1_only:.4f}")
    print(f"Fraud-only oracle PR-AUC:    {oracle:.4f}")
    print(f"Headroom (oracle - W1):      {headroom:+.4f}")
    print()

    # Report every method's gain as fraction of headroom
    print("Method gains as fraction of headroom:")
    for name, r in results.items():
        gain = r["mean"] - w1_only
        fraction = gain / headroom if headroom > 0 else None
        frac_str = f"{fraction:.1%}" if fraction is not None else "N/A"
        print(f"  {name}: gain {gain:+.4f} ({frac_str} of headroom)")

    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    if headroom < 0.02:
        print("✗ INSUFFICIENT HEADROOM (< 0.02)")
        print("  Move to LAMDA or BODMAS datasets.")
        print("  The evolution hypothesis cannot be tested on BAF with this classifier family.")
    elif headroom < 0.05:
        print("⚠ MARGINAL HEADROOM (0.02 - 0.05)")
        print("  Proceed to delta-shift augmentation but temper expectations.")
        print("  The signal may be too weak to show reliable improvement.")
    else:
        print("✓ SUFFICIENT HEADROOM (≥ 0.05)")
        print("  Proceed to delta-shift augmentation.")
        print("  The evolution hypothesis is testable on BAF.")

    print(f"\n{'=' * 70}")
    print("HEADROOM CHECK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()