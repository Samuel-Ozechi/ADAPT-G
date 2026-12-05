"""Error analysis for the attention fusion variant.

Loads W3 test predictions from an ablation run, classifies errors,
aggregates by operational partitions, and produces the error taxonomy.

Usage:
  python scripts/analyze_errors.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --ablation-run runs/ablations-2026-12-02-133035-ddbf72 \
    --variant attention_fusion
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from adapt_g.analysis.errors import generate_error_taxonomy
from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.data.splits import four_window_split
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.seeding import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis_4win")
    ap.add_argument("--ablation-run", required=True)
    ap.add_argument("--variant", default="attention_fusion")
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    set_seed(int(cfg["project"]["seed"]))
    run_id = new_run_id("error-analysis")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.error_analysis", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    # Load predictions and threshold.
    ablation_run = Path(args.ablation_run)
    preds_path = ablation_run / "preds" / args.variant / "test.csv"
    if not preds_path.exists():
        raise SystemExit(f"predictions not found: {preds_path}")
    preds = pd.read_csv(preds_path)

    eval_path = ablation_run / "evaluation" / args.variant / "max_f1" / "evaluation_report.json"
    eval_report = json.loads(eval_path.read_text())
    threshold = eval_report["threshold_selection"]["threshold"]

    logger.info(f"variant={args.variant}, threshold={threshold:.4f}",
                extra={"run_id": run_id})

    # Load W3 test data.
    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])
    _, _, _, W3, _ = four_window_split(
        df, time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
    )

    # Load snapshots for graph-size classification.
    snapshots = None
    snap_path = Path(args.cache_dir) / "W3" / "snapshots.pkl"
    if snap_path.exists():
        with open(snap_path, "rb") as f:
            snapshots = pickle.load(f)
        # Align snapshots to the prediction order.
        cache_ids = np.load(Path(args.cache_dir) / "W3" / "ids.npy")
        id_to_idx = {int(tid): i for i, tid in enumerate(cache_ids)}
        snapshots = [snapshots[id_to_idx[int(tid)]] if int(tid) in id_to_idx else None
                     for tid in preds["TransactionID"].values]
        if any(s is None for s in snapshots):
            snapshots = None

    taxonomy = generate_error_taxonomy(
        y_true=preds["y_true"].values,
        y_score=preds["y_score"].values,
        threshold=threshold,
        test_df=W3,
        test_ids=preds["TransactionID"].values,
        snapshots=snapshots,
    )

    (run_dir / "error_analysis.json").write_text(json.dumps(taxonomy, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-017", "variant": args.variant,
               "ablation_run": str(ablation_run)},
    )

    # ---- Console summary ----
    print()
    print(f"=== Error Analysis: {args.variant} (threshold {threshold:.4f}) ===")
    print()
    o = taxonomy["overall"]
    print(f"Overall: {o['n']} rows, {o['tp']} TP, {o['fp']} FP, "
          f"{o['fn']} FN, {o['tn']} TN")
    print(f"Precision: {o['precision']:.4f}, Recall: {o['recall']:.4f}")
    print()
    for partition_name, partition_data in taxonomy["partitions"].items():
        if "error" in partition_data:
            continue
        print(f"--- By {partition_name} ---")
        print(f"{'bucket':<15} {'n':>8} {'precision':>10} {'recall':>10} "
              f"{'fp_share':>10} {'fn_share':>10}")
        for bucket, stats in sorted(partition_data.items()):
            print(f"{bucket:<15} {stats['n']:>8} "
                  f"{stats['precision']:>10.4f} {stats['recall']:>10.4f} "
                  f"{stats['fp_share']:>10.4f} {stats['fn_share']:>10.4f}")
        print()
    print(f"Wrote error analysis to {run_dir}")


if __name__ == "__main__":
    main()