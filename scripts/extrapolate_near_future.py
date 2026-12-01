"""Far-future extrapolation test.

Trains copula and diffusion generators on W0 fraud, then trains four
LightGBM detectors (real-only, SMOTE, copula, diffusion) on W0 mixes and
evaluates them on W1 (near-future), W2 (detector-validation threshold
selection), and W3 (far-future test). Measures how much augmentation lift
survives from W1 to W3 (temporal decay).

Usage:
  python scripts/extrapolate_near_future.py \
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
from adapt_g.evaluation.thresholds import select_threshold
from adapt_g.generative import (
    CopulaGenerator, DiffusionGenerator, GEN_CAT_COLS, GEN_NUM_COLS,
    GeneratorPreprocessor,
)
from adapt_g.generative.decay import extrapolation_decay
from adapt_g.generative.extrapolation import evaluate_downstream
from adapt_g.generative.memorization import check_memorization
from adapt_g.generative.validity import check_validity, repair_generated
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.seeding import set_seed


def _smote_augment(train_df, n_synthetic, num_cols, seed):
    fraud = train_df[train_df["isFraud"] == 1].copy()
    if len(fraud) < 2:
        return train_df
    rng = np.random.default_rng(seed)
    # Guard against schema drift: keep only columns present in the frame.
    num_cols = [c for c in num_cols if c in fraud.columns]
    X = fraud[num_cols].fillna(fraud[num_cols].median()).to_numpy(np.float64)
    nn = NearestNeighbors(n_neighbors=min(6, len(fraud))).fit(X)
    _, idx = nn.kneighbors(X)
    rows = []
    for _ in range(n_synthetic):
        i = rng.integers(0, len(fraud))
        j = idx[i, rng.integers(1, idx.shape[1])]
        lam = rng.random()
        row = fraud.iloc[i].copy()
        for c in num_cols:
            a = fraud.iloc[i][c] if pd.notna(fraud.iloc[i][c]) else 0.0
            b = fraud.iloc[j][c] if pd.notna(fraud.iloc[j][c]) else 0.0
            row[c] = lam * a + (1 - lam) * b
        rows.append(row)
    return pd.concat([train_df, pd.DataFrame(rows)], ignore_index=True)


def _align_generated(gen_df, base_df, real_fraud, seed, id_col, time_col):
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


def _train_lgbm_and_predict(
    train_df, predict_dfs, feature_cols, target_col, seed,
    pos_weight=1.0,
):
    """Train once; return predictions for each fold in predict_dfs dict."""
    import lightgbm as lgb

    X_tr = train_df[feature_cols].copy()
    y_tr = train_df[target_col].values
    cat_cols = [
        c for c in feature_cols
        if X_tr[c].dtype == object or X_tr[c].dtype == "string"
    ]
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype("category")

    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X_tr, y_tr)

    out = {}
    for name, df in predict_dfs.items():
        X = df[feature_cols].copy()
        for c in cat_cols:
            X[c] = pd.Categorical(
                X[c], categories=X_tr[c].cat.categories
            )
        out[name] = {
            "y_true": df[target_col].values,
            "y_score": model.predict_proba(X)[:, 1],
        }
    return out


def _eval_at_threshold(y_true, y_score, threshold):
    pred = (y_score >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    return {
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "threshold": float(threshold),
    }


def main() -> None:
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
    ap.add_argument("--near-future-run", default=None,
                    help="Optional near-future run dir; if given, its W1 gaps "
                         "are compared against this run's for consistency")
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    run_id = new_run_id("generator-extrapolation-far")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.ag012b", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    # ---- Optionally load near-future gaps for comparison ----
    near_future_gaps = None
    if args.near_future_run:
        near_future_report_path = Path(args.near_future_run) / "near_future_report.json"
        if not near_future_report_path.exists():
            raise SystemExit(f"Near-future report not found: {near_future_report_path}")
        near_future = json.loads(near_future_report_path.read_text())
        near_future_gaps = near_future["extrapolation_gaps"]
        logger.info(f"loaded near-future gaps: {list(near_future_gaps.keys())}",
                    extra={"run_id": run_id, "ticket": "AG-012-B-far-future"})
    else:
        logger.info("no --near-future-run given; skipping consistency check",
                    extra={"run_id": run_id, "ticket": "AG-012-B-far-future"})

    # ---- Data ----
    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])
    W0, W1, W2, W3, _ = four_window_split(
        df, time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
    )
    real_fraud_W0 = W0[W0[dcfg["target_column"]] == 1].copy()
    logger.info(
        f"windows: W0={len(W0)} ({len(real_fraud_W0)} fraud), "
        f"W1={len(W1)}, W2={len(W2)}, W3={len(W3)}",
        extra={"run_id": run_id},
    )

    # ---- Train generators (same as near-future run) ----
    prep = GeneratorPreprocessor().fit(real_fraud_W0)
    X_W0_fraud = prep.transform(real_fraud_W0)

    logger.info("training copula...", extra={"run_id": run_id})
    copula = CopulaGenerator().fit(X_W0_fraud)
    X_copula = copula.sample(args.n_synthetic, seed=seed)

    logger.info(f"training diffusion ({args.diffusion_epochs} epochs)...",
                extra={"run_id": run_id})
    diffusion = DiffusionGenerator(
        dim=X_W0_fraud.shape[1], epochs=args.diffusion_epochs,
        batch_size=args.diffusion_batch_size, hidden=512, depth=6,
    ).fit(X_W0_fraud, cond_label=1, seed=seed)
    X_diffusion = diffusion.sample(args.n_synthetic, cond_label=1, seed=seed)

    gen_copula_df = repair_generated(
        prep.inverse_transform(X_copula), real_fraud_W0, seed=seed,
    )
    gen_diffusion_df = repair_generated(
        prep.inverse_transform(X_diffusion), real_fraud_W0, seed=seed,
    )
    gen_copula_df["isFraud"] = 1
    gen_diffusion_df["isFraud"] = 1

    # ---- Build four training sets ----
    feat_cols = [c for c in GEN_NUM_COLS + GEN_CAT_COLS if c in W0.columns]
    pos_weight = float((W0["isFraud"] == 0).sum() / max(int(W0["isFraud"].sum()), 1))

    smote_train = _smote_augment(W0, args.n_synthetic, GEN_NUM_COLS, seed)
    copula_train = pd.concat(
        [W0, _align_generated(gen_copula_df, W0, real_fraud_W0, seed,
                              dcfg["id_column"], dcfg["time_column"])],
        ignore_index=True,
    )
    diffusion_train = pd.concat(
        [W0, _align_generated(gen_diffusion_df, W0, real_fraud_W0, seed,
                              dcfg["id_column"], dcfg["time_column"])],
        ignore_index=True,
    )

    # ---- Train + predict on W1, W2, W3 ----
    predict_dfs = {"W1": W1, "W2": W2, "W3": W3}

    logger.info("training + predicting: real-only (weighted)", extra={"run_id": run_id})
    preds_real = _train_lgbm_and_predict(
        W0, predict_dfs, feat_cols, dcfg["target_column"], seed, pos_weight,
    )

    logger.info("training + predicting: real + SMOTE", extra={"run_id": run_id})
    preds_smote = _train_lgbm_and_predict(
        smote_train, predict_dfs, feat_cols, dcfg["target_column"], seed, 1.0,
    )

    logger.info("training + predicting: real + copula", extra={"run_id": run_id})
    preds_copula = _train_lgbm_and_predict(
        copula_train, predict_dfs, feat_cols, dcfg["target_column"], seed, 1.0,
    )

    logger.info("training + predicting: real + diffusion", extra={"run_id": run_id})
    preds_diff = _train_lgbm_and_predict(
        diffusion_train, predict_dfs, feat_cols, dcfg["target_column"], seed, 1.0,
    )

    # ---- PR-AUC on W1, W2, W3 for each method ----
    from sklearn.metrics import average_precision_score, roc_auc_score

    def _pr_auc(pred_block):
        y = pred_block["y_true"]; s = pred_block["y_score"]
        if len(np.unique(y)) < 2:
            return {"pr_auc": float("nan"), "roc_auc": float("nan")}
        return {
            "pr_auc": float(average_precision_score(y, s)),
            "roc_auc": float(roc_auc_score(y, s)),
        }

    metrics = {}
    for method, pred in [("real_only", preds_real), ("smote", preds_smote),
                         ("copula", preds_copula), ("diffusion", preds_diff)]:
        metrics[method] = {
            window: _pr_auc(pred_block)
            for window, pred_block in pred.items()
        }

    # ---- Threshold selection on W2 (using real-only predictions) ----
    w2_real = preds_real["W2"]
    sel = select_threshold(w2_real["y_true"], w2_real["y_score"], rule="max_f1")
    threshold = sel["threshold"]
    logger.info(f"threshold selected on W2: {threshold:.4f}", extra={"run_id": run_id})

    # ---- Operational metrics on W3 at W2-selected threshold ----
    operational = {}
    for method, pred in [("real_only", preds_real), ("smote", preds_smote),
                         ("copula", preds_copula), ("diffusion", preds_diff)]:
        operational[method] = _eval_at_threshold(
            pred["W3"]["y_true"], pred["W3"]["y_score"], threshold,
        )

    # ---- Extrapolation gaps at W1 and W3 ----
    baseline_w1 = metrics["real_only"]["W1"]["pr_auc"]
    baseline_w3 = metrics["real_only"]["W3"]["pr_auc"]

    gaps_w1 = {}
    gaps_w3 = {}
    for method in ["smote", "copula", "diffusion"]:
        gaps_w1[method] = metrics[method]["W1"]["pr_auc"] - baseline_w1
        gaps_w3[method] = metrics[method]["W3"]["pr_auc"] - baseline_w3

    # ---- Decay ----
    decay = {
        method: extrapolation_decay(gaps_w1[method], gaps_w3[method])
        for method in ["smote", "copula", "diffusion"]
    }

    # ---- Quality (near-future consistency) ----
    def _quality(gen_df, gen_arr):
        validity = check_validity(gen_df)
        mem = check_memorization(gen_arr, X_W0_fraud, k=1, eps_quantile=0.01)
        from sklearn.metrics import pairwise_distances
        gs = gen_arr[:min(1000, len(gen_arr))]
        rs = X_W0_fraud[:min(1000, len(X_W0_fraud))]
        gd = float(pairwise_distances(gs).mean())
        rd = float(pairwise_distances(rs).mean())
        return {
            "validity": validity["validity"],
            "memorization_rate": mem["memorization_rate"],
            "diversity_ratio": gd / rd if rd > 0 else None,
        }

    # ---- Report ----
    report = {
        "near_future_run": args.near_future_run,
        "windows": {
            "W0_rows": int(len(W0)), "W0_fraud": int(len(real_fraud_W0)),
            "W1_rows": int(len(W1)), "W1_fraud": int(int(W1["isFraud"].sum())),
            "W2_rows": int(len(W2)), "W2_fraud": int(int(W2["isFraud"].sum())),
            "W3_rows": int(len(W3)), "W3_fraud": int(int(W3["isFraud"].sum())),
        },
        "n_synthetic": args.n_synthetic,
        "threshold_W2": {"value": threshold, "rule": sel["rule"],
                         "val_f1": sel.get("val_f1")},
        "metrics_by_window": metrics,
        "operational_W3_at_W2_threshold": operational,
        "gaps_W1": {k: float(v) for k, v in gaps_w1.items()},
        "gaps_W3": {k: float(v) for k, v in gaps_w3.items()},
        "decay": decay,
        "near_future_consistency": {
            "near_future_gaps_W1": near_future_gaps,
            "far_future_recomputed_gaps_W1": gaps_w1,
            "consistent": (
                all(
                    abs(near_future_gaps[m]["gap"] - gaps_w1[m]) < 1e-3
                    for m in ["smote", "copula", "diffusion"]
                )
                if near_future_gaps is not None else None
            ),
        },
        "quality": {
            "copula": _quality(gen_copula_df, X_copula),
            "diffusion": _quality(gen_diffusion_df, X_diffusion),
        },
    }
    (run_dir / "far_future_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-012-B", "phase": "far_future",
               "near_future_run": args.near_future_run},
    )

    # ---- Console summary ----
    print()
    print("=== Far-future test (W0-trained, W2-val, W3-test) ===")
    print()
    print(f"{'Method':<12} {'W1 PR-AUC':>12} {'W3 PR-AUC':>12} "
          f"{'W1 gap':>10} {'W3 gap':>10}")
    for m in ["real_only", "smote", "copula", "diffusion"]:
        w1 = metrics[m]["W1"]["pr_auc"]
        w3 = metrics[m]["W3"]["pr_auc"]
        g1 = gaps_w1.get(m, 0.0) if m != "real_only" else 0.0
        g3 = gaps_w3.get(m, 0.0) if m != "real_only" else 0.0
        print(f"{m:<12} {w1:>12.4f} {w3:>12.4f} "
              f"{g1:>+10.4f} {g3:>+10.4f}")
    print()
    print("=== Decay (W1 → W3) ===")
    for method, d in decay.items():
        print(f"{method}: survival_ratio={d['survival_ratio']:.3f}, "
              f"interpretation='{d['interpretation']}'")
    print()
    print("=== Operational on W3 at W2-selected threshold ===")
    for method, op in operational.items():
        print(f"{method}: precision={op['precision']:.4f}, "
              f"recall={op['recall']:.4f}, f1={op['f1']:.4f}")
    print()
    consistency = report["near_future_consistency"]["consistent"]
    if consistency is not None:
        print(f"Near-future consistency: {consistency}")
        print()

    # ---- Verdict ----
    diff_decay = decay["diffusion"]
    survival = diff_decay["survival_ratio"]
    if survival is None:
        verdict = "INCONCLUSIVE: W1 gap was non-positive; cannot assess decay."
    elif survival >= 0.7:
        verdict = (f"STRONG GENERALIZATION: diffusion augmentation retains "
                   f"{survival:.0%} of its W1 utility on W3. Far-future "
                   f"extrapolation works. Proceed to AG-013/AG-014.")
    elif survival >= 0.3:
        verdict = (f"PARTIAL DECAY: diffusion retains {survival:.0%} of W1 "
                   f"utility on W3. Augmentation has a temporal horizon but "
                   f"still helps far-future detection.")
    elif survival >= 0:
        verdict = (f"RAPID DECAY: diffusion retains only {survival:.0%} of W1 "
                   f"utility on W3. Near-future augmentation works; far-future "
                   f"does not.")
    else:
        verdict = (f"REGRESSION: diffusion augmentation hurts W3 detection "
                   f"(survival={survival:.0%}). Near-future only.")
    print(f"VERDICT: {verdict}")
    (run_dir / "verdict.txt").write_text(verdict)
    logger.info(f"Far-future run complete: {verdict}",
                extra={"run_id": run_id, "ticket": "AG-012-B"})


if __name__ == "__main__":
    main()