"""Train a diffusion generator on W0 fraud, validate whether its samples
improve detection on W1 (near-future). First real test of the temporal-
extrapolation hypothesis.

Trains:
  - Copula generator on W0 fraud.
  - Diffusion generator on W0 fraud.

Generates N synthetic samples. Trains four LightGBM detectors (real-only,
SMOTE, copula, diffusion) on W0 mixes. Evaluates on W1.

W2 (detector-val) and W3 (test) are untouched by this script.

Usage:
  python scripts/extrapolator.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --n-synthetic 10000 \
    --diffusion-epochs 100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.data.splits import four_window_split
from adapt_g.generative import (
    CopulaGenerator, DiffusionGenerator, GEN_CAT_COLS, GEN_NUM_COLS,
    GeneratorPreprocessor,
)
from adapt_g.generative.extrapolation import (
    evaluate_downstream, extrapolation_gap,
)
from adapt_g.generative.memorization import check_memorization
from adapt_g.generative.validity import check_validity, repair_generated
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.seeding import set_seed


def _smote_augment(
    train_df: pd.DataFrame, n_synthetic: int, num_cols: list[str], seed: int,
) -> pd.DataFrame:
    fraud = train_df[train_df["isFraud"] == 1].copy()
    if len(fraud) < 2:
        return train_df
    rng = np.random.default_rng(seed)
    # Guard against schema drift: keep only columns present in the frame.
    num_cols = [c for c in num_cols if c in fraud.columns]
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
    return pd.concat([train_df, pd.DataFrame(synth_rows)], ignore_index=True)


def _align_generated(
    gen_df: pd.DataFrame, base_df: pd.DataFrame,
    real_fraud: pd.DataFrame, seed: int, id_col: str, time_col: str,
) -> pd.DataFrame:
    """Align generated DataFrame columns to base_df's schema for LightGBM."""
    base_cols = [c for c in base_df.columns if c not in [id_col, time_col]]
    out = pd.DataFrame(index=gen_df.index, columns=base_cols)
    for c in gen_df.columns:
        if c in out.columns:
            out[c] = gen_df[c].values
    for c in base_cols:
        if out[c].isna().any():
            fill = real_fraud[c].dropna()
            if len(fill) > 0:
                samples = fill.sample(len(out), replace=True, random_state=seed).values
                out[c] = out[c].fillna(pd.Series(samples, index=out.index))
            else:
                out[c] = 0.0
    return out


def _load_cli_config(argv: list[str] | None = None) -> tuple[dict, argparse.Namespace]:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis_4win")
    ap.add_argument("--n-synthetic", type=int, default=10000)
    ap.add_argument("--diffusion-epochs", type=int, default=100)
    ap.add_argument("--diffusion-batch-size", type=int, default=256)
    args = ap.parse_args(argv)

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    return load_config(*config_paths), args


def main() -> None:
    cfg, args = _load_cli_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    run_id = new_run_id("generator-extrapolation")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.ag012b", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])
    W0, W1, W2, W3, _ = four_window_split(
        df, time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
    )
    # W2 is detector-validation only; not used in the near-future run.
    # W3 is untouched until the far-future run.
    real_fraud_W0 = W0[W0[dcfg["target_column"]] == 1].copy()
    real_fraud_W1 = W1[W1[dcfg["target_column"]] == 1].copy()
    logger.info(
        f"W0: {len(W0)} rows ({len(real_fraud_W0)} fraud), "
        f"W1: {len(W1)} rows ({len(real_fraud_W1)} fraud)",
        extra={"run_id": run_id, "ticket": "AG-012-B-near-future"},
    )

    # ---- Fit generator preprocessor on W0 fraud ----
    prep = GeneratorPreprocessor().fit(real_fraud_W0)
    X_W0_fraud = prep.transform(real_fraud_W0)
    logger.info(f"generator feature dim: {X_W0_fraud.shape[1]}",
                extra={"run_id": run_id})

    # ---- Train generators ----
    logger.info("training copula on W0 fraud...", extra={"run_id": run_id})
    copula = CopulaGenerator().fit(X_W0_fraud)
    X_copula = copula.sample(args.n_synthetic, seed=seed)

    logger.info(f"training diffusion on W0 fraud ({args.diffusion_epochs} epochs)...",
                extra={"run_id": run_id})
    diffusion = DiffusionGenerator(
        dim=X_W0_fraud.shape[1], epochs=args.diffusion_epochs,
        batch_size=args.diffusion_batch_size, hidden=512, depth=6,
    ).fit(X_W0_fraud, cond_label=1, seed=seed)
    X_diffusion = diffusion.sample(args.n_synthetic, cond_label=1, seed=seed)

    # ---- Inverse-transform + repair ----
    gen_copula_df = repair_generated(
        prep.inverse_transform(X_copula), real_fraud_W0, seed=seed,
    )
    gen_diffusion_df = repair_generated(
        prep.inverse_transform(X_diffusion), real_fraud_W0, seed=seed,
    )
    gen_copula_df["isFraud"] = 1
    gen_diffusion_df["isFraud"] = 1

    # ---- Quality metrics ----
    def _quality(gen_df, gen_arr):
        validity = check_validity(gen_df)
        mem = check_memorization(gen_arr, X_W0_fraud, k=1, eps_quantile=0.01)
        from sklearn.metrics import pairwise_distances
        gen_sample = gen_arr[:min(1000, len(gen_arr))]
        real_sample = X_W0_fraud[:min(1000, len(X_W0_fraud))]
        gen_div = float(pairwise_distances(gen_sample).mean())
        real_div = float(pairwise_distances(real_sample).mean())
        return {
            "validity": validity["validity"],
            "memorization_rate": mem["memorization_rate"],
            "diversity_ratio": gen_div / real_div if real_div > 0 else None,
        }

    # ---- Downstream utility evaluation on W1 ----
    feat_cols = [c for c in GEN_NUM_COLS + GEN_CAT_COLS if c in W0.columns]
    pos_weight = float((W0["isFraud"] == 0).sum() / max(int(W0["isFraud"].sum()), 1))

    logger.info("evaluating: W0 real only (weighted)", extra={"run_id": run_id})
    real_only = evaluate_downstream(
        W0, W1, feat_cols, dcfg["target_column"], seed=seed, pos_weight=pos_weight,
    )

    logger.info("evaluating: W0 + SMOTE", extra={"run_id": run_id})
    smote_train = _smote_augment(W0, args.n_synthetic, GEN_NUM_COLS, seed)
    real_plus_smote = evaluate_downstream(
        smote_train, W1, feat_cols, dcfg["target_column"], seed=seed, pos_weight=1.0,
    )

    logger.info("evaluating: W0 + copula", extra={"run_id": run_id})
    copula_train = pd.concat(
        [W0, _align_generated(gen_copula_df, W0, real_fraud_W0, seed,
                              dcfg["id_column"], dcfg["time_column"])],
        ignore_index=True,
    )
    real_plus_copula = evaluate_downstream(
        copula_train, W1, feat_cols, dcfg["target_column"], seed=seed, pos_weight=1.0,
    )

    logger.info("evaluating: W0 + diffusion", extra={"run_id": run_id})
    diffusion_train = pd.concat(
        [W0, _align_generated(gen_diffusion_df, W0, real_fraud_W0, seed,
                              dcfg["id_column"], dcfg["time_column"])],
        ignore_index=True,
    )
    real_plus_diffusion = evaluate_downstream(
        diffusion_train, W1, feat_cols, dcfg["target_column"], seed=seed, pos_weight=1.0,
    )

    # ---- Extrapolation gaps ----
    gaps = {
        "smote": extrapolation_gap(real_only["pr_auc"], real_plus_smote["pr_auc"]),
        "copula": extrapolation_gap(real_only["pr_auc"], real_plus_copula["pr_auc"]),
        "diffusion": extrapolation_gap(real_only["pr_auc"], real_plus_diffusion["pr_auc"]),
    }

    # ---- Report ----
    report = {
        "windows": {
            "W0_rows": int(len(W0)), "W0_fraud": int(len(real_fraud_W0)),
            "W1_rows": int(len(W1)), "W1_fraud": int(len(real_fraud_W1)),
            "W3_untouched": True,
        },
        "n_synthetic": args.n_synthetic,
        "diffusion": {
            "epochs": args.diffusion_epochs,
            "batch_size": args.diffusion_batch_size,
            "feature_dim": int(X_W0_fraud.shape[1]),
            "quality": _quality(gen_diffusion_df, X_diffusion),
        },
        "copula": {
            "quality": _quality(gen_copula_df, X_copula),
        },
        "downstream_on_W1": {
            "real_only": real_only,
            "real_plus_smote": real_plus_smote,
            "real_plus_copula": real_plus_copula,
            "real_plus_diffusion": real_plus_diffusion,
        },
        "extrapolation_gaps": gaps,
    }
    (run_dir / "near_future_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={
            "tag": "generator-extrapolation",
            "ticket": "AG-012-B",
            "phase": "near_future",
        },
    )

    # ---- Console summary ----
    print()
    print("=== Generator extrapolation (W0-trained, W1-validated) ===")
    print(f"Real-only on W1: PR-AUC {real_only['pr_auc']:.4f}, "
          f"ROC-AUC {real_only['roc_auc']:.4f}")
    for name, u in [("SMOTE", real_plus_smote),
                    ("Copula", real_plus_copula),
                    ("Diffusion", real_plus_diffusion)]:
        g = gaps[name.lower()]
        print(f"+ {name}: PR-AUC {u['pr_auc']:.4f} "
              f"(gap {g['gap']:+.4f}, relative {g['gap_relative']:+.2%})")
    print()
    print("Quality:")
    for name, q in [("Copula", report["copula"]["quality"]),
                    ("Diffusion", report["diffusion"]["quality"])]:
        print(f"  {name}: validity={q['validity']:.4f}, "
              f"memorization={q['memorization_rate']:.4f}, "
              f"diversity_ratio={q['diversity_ratio']:.4f}")
    print()

    # ---- Decision ----
    diff_gap = gaps["diffusion"]["gap"]
    if diff_gap > 0.02:
        verdict = ("GO: diffusion extrapolation improves W1 detection by "
                   f"{diff_gap:+.4f} PR-AUC. Proceed to the far-future run.")
    elif diff_gap > 0:
        verdict = ("GO-WITH-CAUTION: diffusion gives small positive lift "
                   f"({diff_gap:+.4f}). Proceed to the far-future run but temper claims.")
    else:
        verdict = ("NO-GO: diffusion does not improve W1 detection "
                   f"({diff_gap:+.4f}). Report negative finding; do not proceed "
                   "to full far-future diffusion integration.")
    print(f"VERDICT: {verdict}")
    (run_dir / "verdict.txt").write_text(verdict)

    logger.info(f"Near-future run complete: {verdict}",
                extra={"run_id": run_id, "ticket": "AG-012-B"})


if __name__ == "__main__":
    main()