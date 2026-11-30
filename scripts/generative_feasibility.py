"""Synthetic Fraud Generator Feasibility Study.

Trains copula and diffusion generators on real training-fold frauds,
generates synthetic samples, validates them, and evaluates downstream
utility vs. simpler augmentation baselines.

Produces a go/no-go decision per the pre-declared thresholds.

Usage:
  python scripts/generative_feasibility.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --n-synthetic 10000 \
    --epochs 100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.data.splits import chronological_split
from adapt_g.generative import (
    CopulaGenerator, DiffusionGenerator, GEN_CAT_COLS, GEN_NUM_COLS,
    GeneratorPreprocessor, check_memorization, check_validity, repair_generated,
)
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.seeding import set_seed


def _prep_for_lgbm(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal preprocessing so LightGBM can consume raw+generated together."""
    out = df.copy()
    for c in GEN_CAT_COLS:
        if c not in out.columns and c == "P_emaildomain_top":
            continue
        out[c] = out[c].astype("category") if c in out.columns else "missing"
    return out


def _train_eval_lgbm(
    train_df: pd.DataFrame, test_df: pd.DataFrame, feat_cols: list[str],
    seed: int, pos_weight: float = 1.0,
) -> dict:
    X_tr = train_df[feat_cols]
    y_tr = train_df["isFraud"].values
    X_te = test_df[feat_cols]
    y_te = test_df["isFraud"].values

    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1,
    )
    for c in GEN_CAT_COLS:
        if c in X_tr.columns:
            X_tr[c] = X_tr[c].astype("category")
            X_te[c] = X_te[c].astype("category")
    model.fit(X_tr, y_tr)
    s = model.predict_proba(X_te)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y_te, s)),
        "roc_auc": float(roc_auc_score(y_te, s)) if len(np.unique(y_te)) > 1 else float("nan"),
        "n_train": int(len(y_tr)),
        "n_train_fraud": int(y_tr.sum()),
    }


def _smote_augment(train_df: pd.DataFrame, target_fraud: int, seed: int) -> pd.DataFrame:
    """SMOTE-style augmentation: interpolate between nearest real fraud neighbors."""
    fraud = train_df[train_df["isFraud"] == 1].copy()
    if len(fraud) < 2:
        return train_df
    n_synthetic = target_fraud - len(fraud)
    if n_synthetic <= 0:
        return train_df

    rng = np.random.default_rng(seed)
    # Use numeric subset for distance; keep categoricals from a random parent.
    num_cols = [c for c in GEN_NUM_COLS if c in fraud.columns]
    X = fraud[num_cols].fillna(fraud[num_cols].median()).to_numpy(np.float64)
    nn = NearestNeighbors(n_neighbors=min(6, len(fraud))).fit(X)
    _, idx = nn.kneighbors(X)

    synth_rows = []
    for _ in range(n_synthetic):
        i = rng.integers(0, len(fraud))
        j = idx[i, rng.integers(1, idx.shape[1])]
        lam = rng.random()
        row = fraud.iloc[i].copy()
        for c in num_cols:
            a = fraud.iloc[i][c] if pd.notna(fraud.iloc[i][c]) else 0.0
            b = fraud.iloc[j][c] if pd.notna(fraud.iloc[j][c]) else 0.0
            row[c] = lam * a + (1 - lam) * b
        synth_rows.append(row)
    synth_df = pd.DataFrame(synth_rows)
    return pd.concat([train_df, synth_df], ignore_index=True)


def _load_cli_config(argv: list[str] | None = None) -> tuple[dict, argparse.Namespace]:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--n-synthetic", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--diffusion-batch-size", type=int, default=256)
    args = ap.parse_args(argv)

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    return load_config(*config_paths), args


def main() -> None:
    cfg, args = _load_cli_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    run_id = new_run_id("feasibility")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.ag012", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    # ---- Load data, split ----
    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])
    train, val, test, bounds = chronological_split(
        df, time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
        train_end_q=cfg["split"]["train_end_q"], val_end_q=cfg["split"]["val_end_q"],
    )
    real_fraud_train = train[train[dcfg["target_column"]] == 1].copy()
    logger.info(f"real fraud train: {len(real_fraud_train)}, "
                f"val: {len(val)}, test: {len(test)}",
                extra={"run_id": run_id, "ticket": "AG-012"})

    # ---- Fit preprocessor on real fraud training rows ----
    prep = GeneratorPreprocessor().fit(real_fraud_train)
    X_real_fraud = prep.transform(real_fraud_train)
    logger.info(f"generator feature dim: {X_real_fraud.shape[1]}",
                extra={"run_id": run_id, "ticket": "AG-012"})

    # ---- Train generators ----
    logger.info("training copula...", extra={"run_id": run_id})
    copula = CopulaGenerator().fit(X_real_fraud)
    X_copula = copula.sample(args.n_synthetic, seed=seed)

    logger.info(f"training diffusion ({args.epochs} epochs)...",
                extra={"run_id": run_id})
    diffusion = DiffusionGenerator(
        dim=X_real_fraud.shape[1], epochs=args.epochs,
        batch_size=args.diffusion_batch_size, hidden=512, depth=6,
    ).fit(X_real_fraud, cond_label=1, seed=seed)
    X_diffusion = diffusion.sample(args.n_synthetic, cond_label=1, seed=seed)

    # ---- Inverse-transform to DataFrames ----
    gen_copula_df = repair_generated(
        prep.inverse_transform(X_copula), real_fraud_train, seed=seed,
    )
    gen_diffusion_df = repair_generated(
        prep.inverse_transform(X_diffusion), real_fraud_train, seed=seed,
    )
    # Attach isFraud=1 (they are synthetic frauds by construction).
    gen_copula_df["isFraud"] = 1
    gen_diffusion_df["isFraud"] = 1

    # ---- Quality checks ----
    def _quality_report(name: str, gen_df: pd.DataFrame, gen_arr: np.ndarray) -> dict:
        validity = check_validity(gen_df)
        # Restrict to validity-passing rows for further checks.
        valid_mask = gen_df.apply(
            lambda r: (r["TransactionAmt"] > 0)
                      and (r["ProductCD"] in ["W", "H", "C", "S", "R"]),
            axis=1,
        )
        # Diversity: within-generated pairwise distance mean.
        from sklearn.metrics import pairwise_distances
        gen_sample = gen_arr[: min(1000, len(gen_arr))]
        gen_div = float(pairwise_distances(gen_sample).mean())
        real_sample = X_real_fraud[: min(1000, len(X_real_fraud))]
        real_div = float(pairwise_distances(real_sample).mean())
        mem = check_memorization(gen_arr, X_real_fraud, k=1, eps_quantile=0.01)
        return {
            "name": name,
            "validity": validity,
            "diversity_within_generated": gen_div,
            "diversity_within_real": real_div,
            "diversity_ratio": gen_div / real_div if real_div > 0 else None,
            "memorization": mem,
            "n_generated": int(len(gen_df)),
            "n_validity_pass": int(valid_mask.sum()),
        }

    copula_quality = _quality_report("copula", gen_copula_df, X_copula)
    diffusion_quality = _quality_report("diffusion", gen_diffusion_df, X_diffusion)

    # ---- Realism: per-numeric feature KS test ----
    from scipy.stats import ks_2samp
    def _realism(gen_df: pd.DataFrame) -> dict:
        out = {}
        for c in GEN_NUM_COLS:
            a = pd.to_numeric(gen_df[c], errors="coerce").dropna()
            b = pd.to_numeric(real_fraud_train[c], errors="coerce").dropna()
            if len(a) < 10 or len(b) < 10:
                out[c] = {"ks_stat": None, "p_value": None}
                continue
            stat, p = ks_2samp(a, b)
            out[c] = {"ks_stat": float(stat), "p_value": float(p)}
        return out

    copula_realism = _realism(gen_copula_df)
    diffusion_realism = _realism(gen_diffusion_df)

    # ---- Downstream utility comparison ----
    feat_cols = [c for c in GEN_NUM_COLS + GEN_CAT_COLS if c in train.columns]
    pos_weight = float((train["isFraud"] == 0).sum() / max(int(train["isFraud"].sum()), 1))

    logger.info("training LightGBM: real only, class-weighted", extra={"run_id": run_id})
    utility = {}
    utility["real_only_weighted"] = _train_eval_lgbm(
        train, test, feat_cols, seed, pos_weight=pos_weight,
    )

    logger.info("training LightGBM: real only, no weighting", extra={"run_id": run_id})
    utility["real_only_unweighted"] = _train_eval_lgbm(
        train, test, feat_cols, seed, pos_weight=1.0,
    )

    logger.info("training LightGBM: real + SMOTE-style", extra={"run_id": run_id})
    smote_aug = _smote_augment(train, target_fraud=len(real_fraud_train) + args.n_synthetic, seed=seed)
    utility["real_plus_smote"] = _train_eval_lgbm(
        smote_aug, test, feat_cols, seed, pos_weight=1.0,
    )

    logger.info("training LightGBM: real + copula", extra={"run_id": run_id})
    # Bridge the generated DataFrame's columns to the real training schema.
    # For columns not generated, fill from a random real fraud row.
    def _align_generated(gen_df: pd.DataFrame) -> pd.DataFrame:
        base_cols = [c for c in train.columns if c not in [dcfg["id_column"], dcfg["time_column"]]]
        out = pd.DataFrame(index=gen_df.index, columns=base_cols)
        # Copy generated columns.
        for c in gen_df.columns:
            if c in out.columns:
                out[c] = gen_df[c].values
        # Fill missing columns from random real frauds (keeps the row valid).
        for c in base_cols:
            if out[c].isna().any():
                fill_vals = real_fraud_train[c].dropna()
                if len(fill_vals) > 0:
                    # pandas fillna expects a scalar or Series. 
                    # We convert the sampled values to a Series with the same index as 'out'.
                    samples = fill_vals.sample(len(out), replace=True, random_state=seed).values
                    out[c] = out[c].fillna(pd.Series(samples, index=out.index))
                else:
                    out[c] = 0.0
        return out

    combined_copula = pd.concat([train, _align_generated(gen_copula_df)], ignore_index=True)
    utility["real_plus_copula"] = _train_eval_lgbm(
        combined_copula, test, feat_cols, seed, pos_weight=1.0,
    )

    logger.info("training LightGBM: real + diffusion", extra={"run_id": run_id})
    combined_diff = pd.concat([train, _align_generated(gen_diffusion_df)], ignore_index=True)
    utility["real_plus_diffusion"] = _train_eval_lgbm(
        combined_diff, test, feat_cols, seed, pos_weight=1.0,
    )

    # Sanity check: real-only should not achieve near-perfect PR-AUC.
    assert utility["real_only_weighted"]["pr_auc"] < 0.95, (
        f"Suspiciously high PR-AUC: {utility['real_only_weighted']['pr_auc']}. "
        "Check for label leakage in feat_cols."
    )

    # ---- Go/no-go decision ----
    base_pr = utility["real_only_weighted"]["pr_auc"]
    lift_smote = utility["real_plus_smote"]["pr_auc"] - base_pr
    lift_copula = utility["real_plus_copula"]["pr_auc"] - base_pr
    lift_diffusion = utility["real_plus_diffusion"]["pr_auc"] - base_pr

    # Median p-value across numeric KS tests.
    def _median_p(realism: dict) -> float:
        ps = [v["p_value"] for v in realism.values() if v["p_value"] is not None]
        return float(np.median(ps)) if ps else 0.0

    def _decision(quality: dict, realism: dict, lift: float) -> dict:
        checks = {
            "validity_pass": quality["validity"]["validity"] >= 0.95,
            "realism_pass": _median_p(realism) > 0.05,
            "diversity_pass": (quality["diversity_ratio"] or 0.0) >= 0.5,
            "memorization_pass": quality["memorization"]["memorization_rate"] < 0.01,
            "utility_pass": lift > 0.02,
        }
        decision = "GO" if all(checks.values()) else (
            "NO-GO" if not (checks["validity_pass"] and checks["memorization_pass"])
            else "GO-WITH-CAUTION"
        )
        return {"checks": checks, "decision": decision}

    copula_decision = _decision(copula_quality, copula_realism, lift_copula)
    diffusion_decision = _decision(diffusion_quality, diffusion_realism, lift_diffusion)

    report = {
        "n_synthetic": args.n_synthetic,
        "generator_feature_dim": int(X_real_fraud.shape[1]),
        "baseline_pr_auc_real_only_weighted": base_pr,
        "utility": utility,
        "lift_over_base": {
            "smote": float(lift_smote),
            "copula": float(lift_copula),
            "diffusion": float(lift_diffusion),
        },
        "quality": {
            "copula": copula_quality,
            "diffusion": diffusion_quality,
        },
        "realism": {
            "copula": copula_realism,
            "diffusion": diffusion_realism,
            "copula_median_p": _median_p(copula_realism),
            "diffusion_median_p": _median_p(diffusion_realism),
        },
        "decision": {
            "copula": copula_decision,
            "diffusion": diffusion_decision,
        },
    }
    (run_dir / "feasibility_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg,
        dataset_version="ieee_cis",
        split_boundaries=bounds.__dict__,
        extra={"ticket": "AG-012", "n_synthetic": args.n_synthetic,
               "diffusion_decision": diffusion_decision["decision"]},
    )
    logger.info(f"AG-012 complete. Copula: {copula_decision['decision']}, "
                f"Diffusion: {diffusion_decision['decision']}",
                extra={"run_id": run_id, "ticket": "AG-012"})
    print(f"Wrote feasibility report to {run_dir}")


if __name__ == "__main__":
    main()