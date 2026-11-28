"""Evaluate MC Dropout uncertainty on the frozen unified model.

Does NOT retrain. Loads unified_model.pt, runs MC Dropout on val/test,
produces calibration + error-detection + selective-prediction reports.

Usage:
  python scripts/evaluate_uncertainty.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis \
    --unified-run runs/unified-2026-11-28-153756-3fbb8b \
    --n-samples 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from adapt_g.config import load_config
from adapt_g.evaluation.metrics import (
    calibration_metrics, uncertainty_metrics,
)
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed
from adapt_g.uncertainty import mc_predict_batch, selective_report


def _run_mc(model, loader, device, n_samples):
    means, stds, ys, ids = [], [], [], []
    for batch in loader:
        m, s = mc_predict_batch(model, batch, device, n_samples=n_samples)
        means.append(m.cpu().numpy())
        stds.append(s.cpu().numpy())
        ys.append(batch["y"].cpu().numpy())
        ids.extend(batch["ids"])
    return (np.concatenate(means), np.concatenate(stds),
            np.concatenate(ys), np.array(ids))


def _run_deterministic(model, loader, device):
    means, ys, ids = [], [], []
    for batch in loader:
        m = deterministic_predict_batch(model, batch, device)
        means.append(m.cpu().numpy())
        ys.append(batch["y"].cpu().numpy())
        ids.extend(batch["ids"])
    return np.concatenate(means), np.concatenate(ys), np.array(ids)


def deterministic_predict_batch(model, batch, device):
    from adapt_g.uncertainty.mc_dropout import deterministic_predict_batch as _det
    return _det(model, batch, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis")
    ap.add_argument("--unified-run", required=True)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    set_seed(int(cfg["project"]["seed"]))
    run_id = new_run_id("uncertainty")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.ag011", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    unified_run = Path(args.unified_run)
    if not unified_run.exists():
        raise SystemExit(f"unified run not found: {unified_run}")
    ckpt_path = unified_run / "unified_model.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"unified checkpoint not found: {ckpt_path}")

    model = UnifiedAdaptG(UnifiedConfig()).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    logger.info(f"loaded unified checkpoint from {ckpt_path}",
                extra={"run_id": run_id, "ticket": "AG-011"})

    collate = collate_fn_factory(k_hops=2)
    val_ds = UnifiedDataset(Path(args.cache_dir), "val")
    test_ds = UnifiedDataset(Path(args.cache_dir), "test")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, collate_fn=collate)

    # ---- MC Dropout on val and test ----
    logger.info(f"running MC Dropout n={args.n_samples} on val...",
                extra={"run_id": run_id})
    val_mean, val_std, val_y, _ = _run_mc(model, val_loader, device, args.n_samples)
    logger.info(f"running MC Dropout n={args.n_samples} on test...",
                extra={"run_id": run_id})
    test_mean, test_std, test_y, test_ids = _run_mc(model, test_loader, device, args.n_samples)

    # ---- Deterministic head on val and test ----
    det_val_mean, det_val_y, _ = _run_deterministic(model, val_loader, device)
    det_test_mean, det_test_y, _ = _run_deterministic(model, test_loader, device)

    # ---- Threshold selection on val (using MC mean) ----
    from adapt_g.evaluation.thresholds import select_threshold
    sel = select_threshold(val_y, val_mean, rule="max_f1")
    threshold = sel["threshold"]
    logger.info(f"threshold={threshold:.4f} (rule=max_f1 on val MC mean)",
                extra={"run_id": run_id})

    # ---- Metrics ----
    mc_cal = calibration_metrics(test_y, test_mean)
    mc_unc = uncertainty_metrics(test_y, test_mean, test_std)
    det_cal = calibration_metrics(test_y, det_test_mean)

    # Selective prediction on test using MC std as uncertainty.
    sel_report = selective_report(
    test_y, test_mean, test_std, threshold,
    val_y=val_y, val_score=val_mean, val_uncertainty=val_std,
            )   

    # Deterministic comparison: same threshold, same selectivity ordering
    # (using std is meaningless for deterministic; use MC std for ordering
    # but deterministic score for prediction).
    det_selective = selective_report(
    test_y, det_test_mean, test_std, threshold,
    val_y=det_val_y, val_score=det_val_mean, val_uncertainty=val_std,
        )

    # ---- Assemble report ----
    report = {
        "unified_run": str(unified_run),
        "n_samples": args.n_samples,
        "threshold": {"value": threshold, "rule": sel["rule"]},
        "mc_dropout": {
            "test_mean_score_mean": float(test_mean.mean()),
            "test_mean_score_std": float(test_mean.std()),
            "test_uncertainty_mean": float(test_std.mean()),
            "test_uncertainty_std": float(test_std.std()),
            "test_uncertainty_p95": float(np.quantile(test_std, 0.95)),
            "calibration": mc_cal,
            "error_detection": {
                "error_auroc": mc_unc["error_auroc"],
                "error_auprc": mc_unc["error_auprc"],
            },
            "selective_prediction": sel_report,
        },
        "deterministic": {
            "test_mean_score_mean": float(det_test_mean.mean()),
            "test_mean_score_std": float(det_test_mean.std()),
            "calibration": det_cal,
            "selective_prediction": det_selective,
        },
        "comparison": {
            "brier_delta": mc_cal["brier"] - det_cal["brier"],
            "ece_delta": mc_cal["ece"] - det_cal["ece"],
        },
    }
    (run_dir / "uncertainty_analysis.json").write_text(json.dumps(report, indent=2))

    # Save per-row predictions + uncertainty for downstream use.
    pd.DataFrame({
        "TransactionID": test_ids,
        "y_true": test_y,
        "y_score_mc_mean": test_mean,
        "y_score_mc_std": test_std,
        "y_score_det": det_test_mean,
    }).to_csv(run_dir / "test_predictions_with_uncertainty.csv", index=False)

    write_manifest(
        run_dir=run_dir, cfg=cfg,
        dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-011", "unified_run": str(unified_run),
               "n_samples": args.n_samples},
    )
    logger.info("AG-011 complete", extra={"run_id": run_id, "ticket": "AG-011"})
    print(f"Wrote uncertainty analysis to {run_dir}")


if __name__ == "__main__":
    main()