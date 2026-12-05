"""Measure variance of the attention fusion variant across seeds.

Trains the attention fusion variant from scratch across N seeds, records
test metrics, and reports mean ± std. This is the reproducibility evidence
required by the brief.

Usage:
  python scripts/measure_seed_variance.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from adapt_g.analysis.reproducibility import compute_seed_variance
from adapt_g.config import load_config
from adapt_g.evaluation.report import build_report
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.ablations import build_ablation_variant
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed


def _train_and_evaluate(seed: int, cfg, args, logger) -> dict:
    import copy
    import torch.nn as nn

    set_seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cache_dir = Path(args.cache_dir)
    collate = collate_fn_factory(2)

    # Support both cache layouts: 3-fold (train/val/test) and four-window
    # (W0/W1/W2/W3) where W2 is detector-validation and W3 is test.
    if (cache_dir / "train").exists():
        train_fold, val_fold, test_fold = "train", "val", "test"
    else:
        train_fold, val_fold, test_fold = "W0", "W2", "W3"

    train_ds = UnifiedDataset(cache_dir, train_fold)
    val_ds = UnifiedDataset(cache_dir, val_fold)
    test_ds = UnifiedDataset(cache_dir, test_fold)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = build_ablation_variant("attention_fusion", UnifiedConfig()).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = OneCycleLR(optimiser, max_lr=args.lr,
                           total_steps=len(train_loader) * args.epochs,
                           pct_start=0.1, anneal_strategy="cos")

    def _loss(logits, y):
        y_smooth = y * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([3.0], device=y.device),
        )(logits, y_smooth)

    def _predict(loader):
        model.eval()
        s, ys = [], []
        with torch.no_grad():
            for b in loader:
                logits = model(
                    b["seq"].to(device), b["mask"].to(device), b["cur"].to(device),
                    b["gnn_X"].to(device), b["gnn_adj"].to(device), b["gnn_root"].to(device),
                )
                s.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(b["y"].cpu().numpy())
        return np.concatenate(s), np.concatenate(ys)

    from sklearn.metrics import average_precision_score
    best_val, best_state, patience = -float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        for b in train_loader:
            logits = model(
                b["seq"].to(device), b["mask"].to(device), b["cur"].to(device),
                b["gnn_X"].to(device), b["gnn_adj"].to(device), b["gnn_root"].to(device),
            )
            loss = _loss(logits, b["y"].to(device))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
        s_va, y_va = _predict(val_loader)
        val_pr = average_precision_score(y_va, s_va) if len(np.unique(y_va)) > 1 else 0.0
        if val_pr > best_val + 1e-4:
            best_val, best_state, patience = val_pr, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= args.patience:
                break
    if best_state:
        model.load_state_dict(best_state)

    s_te, y_te = _predict(test_loader)
    report = build_report(*_predict(train_loader), y_va, s_va, y_te, s_te,
                         model_name=f"attention_fusion_seed{seed}",
                         threshold_rule="max_f1")
    t = report["test"]
    return {
        "seed": seed,
        "pr_auc": t["ranking"]["pr_auc"],
        "roc_auc": t["ranking"]["roc_auc"],
        "precision": t["operational"]["precision"],
        "recall": t["operational"]["recall"],
        "f1": t["operational"]["f1"],
        "best_val_pr_auc": best_val,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis_4win")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    run_id = new_run_id("seed-variance")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.seed_variance", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    results = {}
    for seed in seeds:
        logger.info(f"training attention_fusion with seed={seed}",
                    extra={"run_id": run_id, "seed": seed})
        results[seed] = _train_and_evaluate(seed, cfg, args, logger)
        logger.info(f"seed {seed}: PR-AUC {results[seed]['pr_auc']:.4f}",
                    extra={"run_id": run_id, "seed": seed})

    variance = compute_seed_variance(results)
    report = {"per_seed": results, "variance": variance}
    (run_dir / "seed_variance.json").write_text(json.dumps(report, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-017", "seeds": seeds},
    )

    print()
    print("=== Seed Variance ===")
    print(f"{'metric':<12} {'mean':>10} {'std':>10} {'min':>10} {'max':>10}")
    for k, v in variance.items():
        if v is None:
            continue
        print(f"{k:<12} {v['mean']:>10.4f} {v['std']:>10.4f} "
              f"{v['min']:>10.4f} {v['max']:>10.4f}")
    print()
    print(f"Wrote seed variance to {run_dir}")


if __name__ == "__main__":
    main()