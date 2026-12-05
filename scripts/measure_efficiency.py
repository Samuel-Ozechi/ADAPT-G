"""Measure efficiency of all models on the W3 test set.

Reports training time, inference latency, throughput, model size, memory,
and hardware for:
  - Attention fusion (preferred unified)
  - Full unified (AG-010 frozen)
  - No-graph (temporal-only)
  - No-temporal (graph-only)
  - LightGBM compact
  - LightGBM full
  - Diffusion generator (training-time only, not inference)

Usage:
  python scripts/measure_efficiency.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --unified-run runs/unified-2026-11-28-153756-3fbb8b \
    --ablation-run runs/ablations-2026-12-02-133035-ddbf72
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from torch.utils.data import DataLoader

from adapt_g.analysis.efficiency import (
    get_hardware_info, measure_inference, measure_model_size,
    measure_peak_gpu_memory, reset_gpu_peak, lightgbm_inference_latency,
)
from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.data.splits import four_window_split
from adapt_g.generative import GEN_NUM_COLS, GEN_CAT_COLS
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.ablations import build_ablation_variant
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed


def _count_tree_nodes(node: dict) -> int:
    """Recursively count internal + leaf nodes in a LightGBM tree structure."""
    if "leaf_value" in node or ("split_feature" not in node):
        return 1
    return 1 + _count_tree_nodes(node["left_child"]) + _count_tree_nodes(node["right_child"])


def _lgbm_n_params(model) -> int:
    """Approximate parameter count: total split+leaf nodes across all trees."""
    tree_info = model.booster_.dump_model()["tree_info"]
    return sum(_count_tree_nodes(t["tree_structure"]) for t in tree_info)


def _build_unified_model(variant: str, device: str) -> torch.nn.Module:
    if variant == "full":
        model = UnifiedAdaptG(UnifiedConfig())
    else:
        model = build_ablation_variant(variant, UnifiedConfig())
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis_4win")
    ap.add_argument("--unified-run", required=True,
                    help="Frozen full model run (AG-010)")
    ap.add_argument("--ablation-run", required=True,
                    help="Ablation run with attention_fusion, no_graph, no_temporal")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    set_seed(int(cfg["project"]["seed"]))
    run_id = new_run_id("efficiency")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.efficiency", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    hw = get_hardware_info()
    device = hw.device
    logger.info(f"hardware: device={device}, gpu={hw.gpu_name}, "
                f"cpu={hw.cpu_model}",
                extra={"run_id": run_id, "ticket": "AG-018"})

    # ---- Data ----
    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])
    W0, W1, W2, W3, _ = four_window_split(
        df, time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
    )

    # ---- Cache loaders ----
    cache_dir = Path(args.cache_dir)
    collate = collate_fn_factory(2)
    # Support both cache layouts: 3-fold (train/val/test) and four-window
    # (W0/W1/W2/W3), where W3 is the test window.
    test_fold = "test" if (cache_dir / "test").exists() else "W3"
    test_ds = UnifiedDataset(cache_dir, test_fold)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate)

    results = {}

    # ---- Unified variants ----
    ablation_run = Path(args.ablation_run)
    unified_run = Path(args.unified_run)
    unified_variants = [
        ("attention_fusion", ablation_run / "attention_fusion.pt"),
        ("no_graph", ablation_run / "no_graph.pt"),
        ("no_temporal", ablation_run / "no_temporal.pt"),
        ("full", unified_run / "unified_model.pt"),
    ]

    for variant, ckpt_path in unified_variants:
        logger.info(f"measuring {variant}...", extra={"run_id": run_id})
        try:
            model = _build_unified_model(variant, device)
        except Exception as e:
            logger.warning(f"could not build {variant}: {e}")
            continue

        if ckpt_path.exists():
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            except Exception as e:
                logger.warning(f"could not load {ckpt_path}: {e}")

        reset_gpu_peak(device)
        inf = measure_inference(model, test_loader, device)
        peak = measure_peak_gpu_memory(device)

        results[variant] = {
            "params": model.n_parameters(),
            "inference": inf,
            "peak_memory_gb": peak,
            "model_size": measure_model_size(ckpt_path) if ckpt_path.exists() else None,
        }

    # ---- LightGBM baselines ----
    logger.info("measuring LightGBM models...", extra={"run_id": run_id})
    compact_cols = [c for c in GEN_NUM_COLS + GEN_CAT_COLS if c in W0.columns]
    pos_weight = float((W0["isFraud"] == 0).sum() / max(int(W0["isFraud"].sum()), 1))

    X = W0[compact_cols].copy()
    y = W0["isFraud"].values
    lgbm_cat = [
        c for c in compact_cols
        if X[c].dtype == object or X[c].dtype == "string"
    ]
    for c in lgbm_cat:
        X[c] = X[c].astype("category")
    lgbm_compact = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=pos_weight, random_state=0, n_jobs=-1, verbose=-1,
    )
    lgbm_compact.fit(X, y)

    results["lightgbm_compact"] = {
        "params": _lgbm_n_params(lgbm_compact),
        "inference": lightgbm_inference_latency(
            lgbm_compact, lgbm_cat, W3, compact_cols,
        ),
        "peak_memory_gb": None,
        "model_size": None,
    }

    # Full LightGBM.
    full_cols = [c for c in W0.columns
                 if c not in (dcfg["id_column"], dcfg["target_column"])
                 and (W0[c].dtype == object or W0[c].dtype == "string"
                      or np.issubdtype(W0[c].dtype, np.number))]
    Xf = W0[full_cols].copy()
    lgbm_full_cat = [
        c for c in full_cols
        if Xf[c].dtype == object or Xf[c].dtype == "string"
    ]
    for c in lgbm_full_cat:
        Xf[c] = Xf[c].astype("category")
    lgbm_full = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=pos_weight, random_state=0, n_jobs=-1, verbose=-1,
    )
    lgbm_full.fit(Xf, y)

    results["lightgbm_full"] = {
        "params": _lgbm_n_params(lgbm_full),
        "inference": lightgbm_inference_latency(
            lgbm_full, lgbm_full_cat, W3, full_cols,
        ),
        "peak_memory_gb": None,
        "model_size": None,
    }

    # ---- Diffusion generator overhead (offline) ----
    # Report from AG-012-B Phase 3: training time, sampling time.
    # Not on the inference path.
    gen_overhead = {
        "training_time_note": "diffusion generator trained in AG-012-B Phase 3 "
                              "(~25 min on CPU for 100 epochs, ~12K fraud rows)",
        "sampling_time_note": "N=10,000 samples in ~10 sec on CPU",
        "on_inference_path": False,
        "note": "Diffusion generator is training-time only. Inference "
                "uses the unified model without the generator.",
    }

    # ---- Assemble report ----
    report = {
        "hardware": {
            "device": hw.device,
            "gpu_name": hw.gpu_name,
            "gpu_memory_gb": hw.gpu_memory_gb,
            "cpu_model": hw.cpu_model,
            "cpu_count": hw.cpu_count,
            "ram_gb": hw.ram_gb,
            "torch_version": hw.torch_version,
            "cuda_version": hw.cuda_version,
            "cudnn_version": hw.cudnn_version,
        },
        "protocol": {
            "batch_size": args.batch_size,
            "n_warmup": 3,
            "n_measure": 5,
            "dataset": "W3 test (88,581 rows)",
        },
        "models": results,
        "diffusion_generator": gen_overhead,
    }
    (run_dir / "efficiency_report.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-018", "device": hw.device},
    )

    # ---- Console summary ----
    print()
    print("=== Efficiency Report ===")
    print(f"Hardware: {hw.device}")
    if hw.gpu_name:
        print(f"  GPU: {hw.gpu_name} ({hw.gpu_memory_gb:.1f} GB)")
    print(f"  CPU: {hw.cpu_model} ({hw.cpu_count} cores)")
    print(f"  RAM: {hw.ram_gb:.1f} GB" if hw.ram_gb else "  RAM: unknown")
    print()
    print(f"{'Model':<24} {'Params':>8} {'Throughput':>14} {'Latency':>12} {'Size':>10}")
    print(f"{'':24} {'':>8} {'(rows/s)':>14} {'(ms/row)':>12} {'(MB)':>10}")
    for name, r in results.items():
        inf = r["inference"]
        size = r["model_size"]["size_mb"] if r["model_size"] else None
        size_str = f"{size:.1f}" if size else "n/a"
        print(f"{name:<24} {r['params']:>8} "
              f"{inf['throughput_rows_per_s']:>14.0f} "
              f"{inf['per_row_ms']:>12.4f} {size_str:>10}")
    print()
    print("Diffusion generator: offline (training-time only), not on inference path")
    print(f"Wrote efficiency report to {run_dir}")


if __name__ == "__main__":
    main()