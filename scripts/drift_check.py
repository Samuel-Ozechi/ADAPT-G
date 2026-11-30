"""Phase 1 of Option B: measure temporal drift in fraud distribution.

Compares fraud distributions between W0 (early) and each later window
(W1, W2, W3) using per-feature KS tests. Determines whether IEEE-CIS has
enough temporal drift for the Option B experiment (generator extrapolation)
to be a meaningful test.

Usage:
  python scripts/drift_check.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --w0-frac 0.60 --w1-frac 0.10 --w2-frac 0.15 --w3-frac 0.15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.generative import GEN_NUM_COLS, GEN_CAT_COLS
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.seeding import set_seed


def _four_way_split(
    df: pd.DataFrame,
    time_col: str,
    id_col: str,
    w0: float, w1: float, w2: float, w3: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if not abs(w0 + w1 + w2 + w3 - 1.0) < 1e-6:
        raise ValueError(f"window fractions must sum to 1.0, got {w0+w1+w2+w3}")
    df = df.sort_values([time_col, id_col], kind="mergesort").reset_index(drop=True)
    q0 = w0
    q1 = w0 + w1
    q2 = w0 + w1 + w2
    t0 = float(df[time_col].quantile(q0))
    t1 = float(df[time_col].quantile(q1))
    t2 = float(df[time_col].quantile(q2))

    W0 = df[df[time_col] <= t0]
    W1 = df[(df[time_col] > t0) & (df[time_col] <= t1)]
    W2 = df[(df[time_col] > t1) & (df[time_col] <= t2)]
    W3 = df[df[time_col] > t2]

    bounds = {
        "q0": q0, "q1": q1, "q2": q2,
        "t0_max": t0, "t1_max": t1, "t2_max": t2,
        "n_W0": len(W0), "n_W1": len(W1), "n_W2": len(W2), "n_W3": len(W3),
    }
    return W0, W1, W2, W3, bounds


def _fraud_stats(df: pd.DataFrame, target_col: str) -> dict:
    return {
        "n_rows": int(len(df)),
        "n_fraud": int(df[target_col].sum()),
        "fraud_rate": float(df[target_col].mean()),
    }


def _ks_fraud_feature(
    W0: pd.DataFrame, W_other: pd.DataFrame, target_col: str, cols: list[str],
) -> dict:
    fraud_a = W0[W0[target_col] == 1]
    fraud_b = W_other[W_other[target_col] == 1]
    out: dict = {}
    for c in cols:
        if c not in fraud_a.columns or c not in fraud_b.columns:
            continue
        a = pd.to_numeric(fraud_a[c], errors="coerce").dropna()
        b = pd.to_numeric(fraud_b[c], errors="coerce").dropna()
        if len(a) < 30 or len(b) < 30:
            out[c] = {"ks_stat": None, "p_value": None,
                      "note": "insufficient_n"}
            continue
        stat, p = ks_2samp(a, b)
        out[c] = {"ks_stat": float(stat), "p_value": float(p),
                  "n_a": int(len(a)), "n_b": int(len(b))}
    return out


def _categorical_shift(
    W0: pd.DataFrame, W_other: pd.DataFrame, target_col: str, cols: list[str],
) -> dict:
    out: dict = {}
    for c in cols:
        if c not in W0.columns or c not in W_other.columns:
            continue
        a = W0[W0[target_col] == 1][c].astype("string").fillna("__MISSING__")
        b = W_other[W_other[target_col] == 1][c].astype("string").fillna("__MISSING__")
        if len(a) < 30 or len(b) < 30:
            out[c] = {"tv_distance": None, "note": "insufficient_n"}
            continue
        # Total variation distance over the union of categories.
        all_cats = sorted(set(a.unique()) | set(b.unique()))
        pa = a.value_counts(normalize=True).reindex(all_cats, fill_value=0.0).values
        pb = b.value_counts(normalize=True).reindex(all_cats, fill_value=0.0).values
        tv = 0.5 * float(np.abs(pa - pb).sum())
        # A TV distance of 0 means identical distributions; 1 means disjoint.
        out[c] = {"tv_distance": tv, "n_a": int(len(a)), "n_b": int(len(b))}
    return out


def _drift_classification(median_ks_p: float, median_tv: float) -> str:
    """Classify overall drift strength based on median p-value and TV.

    Conventions:
    - STRONG drift: median KS p < 0.01 (fraud distributions clearly differ).
    - MILD drift: median KS p between 0.01 and 0.10 (differences detectable).
    - WEAK drift: median KS p > 0.10 (no meaningful distributional shift).
    """
    if median_ks_p is None or median_tv is None:
        return "UNKNOWN"
    if median_ks_p < 0.01:
        return "STRONG"
    if median_ks_p < 0.10:
        return "MILD"
    return "WEAK"


def _load_cli_config(argv: list[str] | None = None) -> tuple[dict, argparse.Namespace]:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--w0-frac", type=float, default=0.60)
    ap.add_argument("--w1-frac", type=float, default=0.10)
    ap.add_argument("--w2-frac", type=float, default=0.15)
    ap.add_argument("--w3-frac", type=float, default=0.15)
    args = ap.parse_args(argv)

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    return load_config(*config_paths), args


def main() -> None:
    cfg, args = _load_cli_config()
    set_seed(int(cfg["project"]["seed"]))
    run_id = new_run_id("drift")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.drift", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])

    W0, W1, W2, W3, bounds = _four_way_split(
        df, dcfg["time_column"], dcfg["id_column"],
        args.w0_frac, args.w1_frac, args.w2_frac, args.w3_frac,
    )
    logger.info(f"split: W0={len(W0)} W1={len(W1)} W2={len(W2)} W3={len(W3)}",
                extra={"run_id": run_id, "ticket": "AG-012-B"})

    stats = {
        "W0": _fraud_stats(W0, dcfg["target_column"]),
        "W1": _fraud_stats(W1, dcfg["target_column"]),
        "W2": _fraud_stats(W2, dcfg["target_column"]),
        "W3": _fraud_stats(W3, dcfg["target_column"]),
    }

    # Numeric drift: KS test per feature, W0 fraud vs. each later-window fraud.
    numeric_cols = [c for c in GEN_NUM_COLS if c in W0.columns]
    ks_W1 = _ks_fraud_feature(W0, W1, dcfg["target_column"], numeric_cols)
    ks_W2 = _ks_fraud_feature(W0, W2, dcfg["target_column"], numeric_cols)
    ks_W3 = _ks_fraud_feature(W0, W3, dcfg["target_column"], numeric_cols)

    # Categorical drift: TV distance per feature.
    cat_cols = [c for c in GEN_CAT_COLS if c in W0.columns]
    tv_W1 = _categorical_shift(W0, W1, dcfg["target_column"], cat_cols)
    tv_W2 = _categorical_shift(W0, W2, dcfg["target_column"], cat_cols)
    tv_W3 = _categorical_shift(W0, W3, dcfg["target_column"], cat_cols)

    def _median_p(ks_dict: dict) -> float | None:
        ps = [v["p_value"] for v in ks_dict.values()
              if v.get("p_value") is not None]
        return float(np.median(ps)) if ps else None

    def _median_tv(tv_dict: dict) -> float | None:
        tvs = [v["tv_distance"] for v in tv_dict.values()
               if v.get("tv_distance") is not None]
        return float(np.median(tvs)) if tvs else None

    summary = {
        "W1_vs_W0": {
            "median_ks_p_numeric": _median_p(ks_W1),
            "median_tv_categorical": _median_tv(tv_W1),
            "classification": _drift_classification(_median_p(ks_W1), _median_tv(tv_W1)),
        },
        "W2_vs_W0": {
            "median_ks_p_numeric": _median_p(ks_W2),
            "median_tv_categorical": _median_tv(tv_W2),
            "classification": _drift_classification(_median_p(ks_W2), _median_tv(tv_W2)),
        },
        "W3_vs_W0": {
            "median_ks_p_numeric": _median_p(ks_W3),
            "median_tv_categorical": _median_tv(tv_W3),
            "classification": _drift_classification(_median_p(ks_W3), _median_tv(tv_W3)),
        },
    }

    report = {
        "windows": bounds,
        "fraud_stats": stats,
        "numeric_drift": {"W1": ks_W1, "W2": ks_W2, "W3": ks_W3},
        "categorical_drift": {"W1": tv_W1, "W2": tv_W2, "W3": tv_W3},
        "summary": summary,
    }
    (run_dir / "drift_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=bounds,
        extra={"ticket": "AG-012-B", "phase": "drift_check"},
    )

    # Print summary to stdout for quick reading.
    print()
    print("=== Fraud-window stats ===")
    for w, s in stats.items():
        print(f"{w}: n={s['n_rows']}, fraud={s['n_fraud']}, rate={s['fraud_rate']:.4f}")
    print()
    print("=== Temporal drift (median across features) ===")
    for w, s in summary.items():
        print(f"{w}: median KS p={s['median_ks_p_numeric']}, "
              f"median TV={s['median_tv_categorical']:.4f}, "
              f"classification={s['classification']}")
    print()

    overall = summary["W3_vs_W0"]["classification"]
    if overall == "STRONG":
        verdict = ("STRONG DRIFT: Option B is a valid testbed. Proceed to Phase 2 "
                   "(four-window split) and Phase 3 (generator extrapolation).")
    elif overall == "MILD":
        verdict = ("MILD DRIFT: Option B is a weak-but-usable testbed. Expect "
                   "smaller effects; document the caveat prominently.")
    elif overall == "WEAK":
        verdict = ("WEAK DRIFT: Option B cannot demonstrate extrapolation on this "
                   "data. Either fall back to Option A (data-limited regime) or "
                   "proceed with strong caveats and treat results as 'does "
                   "augmentation help when drift is minimal?'")
    else:
        verdict = "UNKNOWN: insufficient data to classify."
    print(verdict)
    (run_dir / "verdict.txt").write_text(verdict)


if __name__ == "__main__":
    main()