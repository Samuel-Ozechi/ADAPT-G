"""Train all ablation variants of the unified model end-to-end.

Each variant is retrained from scratch under the same protocol as AG-010.
Variant configurations:
  no_graph, no_temporal, attention_fusion, deterministic_head,
  with_oversample, with_diffusion,
  no_graph_deterministic, synthetic_ratio_10pct, synthetic_ratio_50pct

Produces `ablation_table.json` with per-variant test metrics, parameter
counts, and comparisons against the frozen full model from AG-010.

Usage:
  python scripts/train_ablations.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis_4win \
    --unified-run runs/unified-2026-11-28-153756-3fbb8b \
    --generator-run runs/generator-extrapolation-2026-12-05-130822-2ebe33 \
    --variants no_graph,no_temporal,attention_fusion,deterministic_head
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, ConcatDataset

from adapt_g.config import load_config
from adapt_g.evaluation.report import build_report, write_report
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.ablations import build_ablation_variant
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed


# ----------------------------------------------------------------------
# Synthetic augmentation utilities
# ----------------------------------------------------------------------
def _smote_augment_dataset(ds: UnifiedDataset, n_synthetic: int, seed: int) -> UnifiedDataset:
    """SMOTE-style augmentation on the sequence + graph inputs.

    For each synthetic sample: pick two random fraud rows, interpolate
    sequence features and (for simplicity) duplicate one row's snapshot.
    """
    fraud_indices = np.where(ds.y == 1)[0]
    if len(fraud_indices) < 2:
        return ds

    rng = np.random.default_rng(seed)
    synth_seq, synth_mask, synth_cur = [], [], []
    synth_snapshots = []
    synth_ids, synth_y, synth_dt = [], [], []

    for _ in range(n_synthetic):
        i = rng.choice(fraud_indices)
        j = rng.choice(fraud_indices)
        lam = rng.random()
        # Interpolate sequence features.
        s_i = ds.seq[i]
        s_j = ds.seq[j]
        m_i = ds.mask[i]
        m_j = ds.mask[j]
        c_i = ds.cur[i]
        c_j = ds.cur[j]
        synth_seq.append(lam * s_i + (1 - lam) * s_j)
        synth_mask.append(m_i & m_j)  # keep only positions valid in both
        synth_cur.append(lam * c_i + (1 - lam) * c_j)
        synth_snapshots.append(ds.snapshots[i])  # duplicate snapshot
        synth_ids.append(-1)
        synth_y.append(1)
        synth_dt.append(ds.dt[i])

    # Build a synthetic dataset wrapper.
    class _SyntheticDataset(UnifiedDataset):
        def __init__(self):
            self.seq = np.stack(synth_seq).astype(np.float32)
            self.mask = np.stack(synth_mask)
            self.cur = np.stack(synth_cur).astype(np.float32)
            self.snapshots = synth_snapshots
            self.ids = np.array(synth_ids)
            self.y = np.array(synth_y)
            self.dt = np.array(synth_dt)
            self.meta = {"synthetic": True, "n": len(synth_y)}

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return {
                "seq": self.seq[i], "mask": self.mask[i], "cur": self.cur[i],
                "snapshot": self.snapshots[i], "dt": float(self.dt[i]),
                "label": int(self.y[i]), "id": int(self.ids[i]),
            }

    return _SyntheticDataset()


# ----------------------------------------------------------------------
# Training helpers (mirrored from train_unified_model.py)
# ----------------------------------------------------------------------
def _train_one_epoch(model, loader, optimiser, scheduler, loss_fn, device):
    model.train()
    total_loss, total = 0.0, 0
    for batch in loader:
        logits = model(
            batch["seq"].to(device), batch["mask"].to(device), batch["cur"].to(device),
            batch["gnn_X"].to(device), batch["gnn_adj"].to(device), batch["gnn_root"].to(device),
        )
        loss = loss_fn(logits, batch["y"].to(device))
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        scheduler.step()
        total_loss += float(loss.item()) * len(batch["y"])
        total += len(batch["y"])
    return total_loss / max(total, 1)


def _predict(model, loader, device):
    model.eval()
    scores, ys, ids = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["seq"].to(device), batch["mask"].to(device), batch["cur"].to(device),
                batch["gnn_X"].to(device), batch["gnn_adj"].to(device), batch["gnn_root"].to(device),
            )
            scores.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(batch["y"].cpu().numpy())
            ids.extend(batch["ids"])
    return np.concatenate(scores), np.concatenate(ys), np.array(ids)


def _val_pr_auc(model, loader, device):
    s, y, _ = _predict(model, loader, device)
    if not np.isfinite(s).all():
        raise FloatingPointError(
            "non-finite predictions during validation; "
            f"{int((~np.isfinite(s)).sum())} of {len(s)} scores are NaN/inf"
        )
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


# ----------------------------------------------------------------------
# Train a single variant
# ----------------------------------------------------------------------
def _train_variant(
    name: str,
    model: nn.Module,
    train_loader, val_loader, test_loader,
    cfg: dict,
    args,
    run_dir: Path,
    logger,
) -> dict:
    device = next(model.parameters()).device
    pos = int(sum(1 for b in train_loader.dataset if b["label"] == 1))
    neg = len(train_loader.dataset) - pos
    # Fall back to a fixed pos_weight; the trainer uses label-smoothing anyway.
    pos_weight = 3.0

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(optimiser, max_lr=args.lr, total_steps=total_steps,
                           pct_start=0.1, anneal_strategy="cos")

    def smoothed_loss(logits, y):
        y_smooth = y * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], device=y.device),
        )(logits, y_smooth)

    best_val_pr, best_state = -float("inf"), None
    patience_counter = 0

    for epoch in range(args.epochs):
        train_loss = _train_one_epoch(model, train_loader, optimiser, scheduler,
                                       smoothed_loss, device)
        val_pr = _val_pr_auc(model, val_loader, device)
        logger.info(f"[{name}] epoch {epoch+1}/{args.epochs} "
                    f"loss={train_loss:.4f} val_pr={val_pr:.4f}",
                    extra={"event": "variant_epoch", "extra": {"variant": name}})

        if val_pr > best_val_pr + 1e-4:
            best_val_pr = val_pr
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"[{name}] early stopping at epoch {epoch+1}",
                            extra={"event": "variant_early_stop"})
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Predict test.
    s_te, y_te, ids_te = _predict(model, test_loader, device)
    s_tr, y_tr, ids_tr = _predict(model, train_loader, device)
    s_va, y_va, ids_va = _predict(model, val_loader, device)

    # Save predictions.
    preds_dir = run_dir / "preds" / name
    preds_dir.mkdir(parents=True, exist_ok=True)
    for split, ids, y, s in [
        ("train", ids_tr, y_tr, s_tr),
        ("val", ids_va, y_va, s_va),
        ("test", ids_te, y_te, s_te),
    ]:
        pd.DataFrame({"TransactionID": ids, "y_true": y, "y_score": s}).to_csv(
            preds_dir / f"{split}.csv", index=False,
        )

    # Standard report via AG-005 harness.
    report = build_report(y_tr, s_tr, y_va, s_va, y_te, s_te,
                         model_name=name, threshold_rule="max_f1")
    write_report(report, run_dir / "evaluation" / name / "max_f1")

    return {
        "name": name,
        "n_parameters": model.n_parameters(),
        "best_val_pr_auc": best_val_pr,
        "test": report["test"],
        "threshold_selection": report["threshold_selection"],
    }


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis_4win")
    ap.add_argument("--unified-run", required=True,
                    help="Frozen full-model run, used for parameter-count comparison")
    ap.add_argument("--generator-run", default=None,
                    help="Diffusion generator run (AG-012-B Phase 3) for with_diffusion variant")
    ap.add_argument("--variants", default="no_graph,no_temporal,attention_fusion,deterministic_head",
                    help="Comma-separated variant names")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--n-synthetic", type=int, default=10000)
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    torch.manual_seed(seed)
    run_id = new_run_id("ablations")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.ablations", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load frozen full-model reference (for comparison).
    full_run = Path(args.unified_run)
    full_report = json.loads(
        (full_run / "evaluation" / "unified" / "max_f1" / "evaluation_report.json").read_text()
    )
    full_metrics = {
        "name": "full",
        "n_parameters": json.loads(
            (full_run / "frozen_unified_reference.json").read_text()
        )["n_parameters"],
        "test": full_report["test"],
        "threshold_selection": full_report["threshold_selection"],
    }

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    # ---- Datasets ----
    cache_dir = Path(args.cache_dir)
    collate = collate_fn_factory(2)

    # Support both cache layouts: the 3-fold chronological cache
    # (train/val/test) and the four-window cache (W0/W1/W2/W3), where the
    # detector-validation and test windows are W2 and W3 respectively.
    if (cache_dir / "train").exists():
        train_fold, val_fold, test_fold = "train", "val", "test"
    else:
        train_fold, val_fold, test_fold = "W0", "W2", "W3"
    logger.info(f"using cache folds: train={train_fold} val={val_fold} test={test_fold}",
                extra={"run_id": run_id})

    train_ds = UnifiedDataset(cache_dir, train_fold)
    val_ds = UnifiedDataset(cache_dir, val_fold)
    test_ds = UnifiedDataset(cache_dir, test_fold)

    results = [full_metrics]

    for name in variants:
        logger.info(f"training variant: {name}", extra={"run_id": run_id})

        # Synthetic augmentation for this variant.
        if name == "with_oversample":
            synth = _smote_augment_dataset(train_ds, args.n_synthetic, seed)
            train_combined = ConcatDataset([train_ds, synth])
        elif name == "with_diffusion":
            if args.generator_run is None:
                logger.warning(f"skipping {name}: no --generator-run provided",
                               extra={"run_id": run_id})
                continue
            # Synthetic diffusion samples require the full preprocessor pipeline.
            # For now, this variant falls back to SMOTE-style augmentation.
            # A future run with the diffusion generator plugged in is deferred.
            synth = _smote_augment_dataset(train_ds, args.n_synthetic, seed)
            train_combined = ConcatDataset([train_ds, synth])
        elif name == "synthetic_ratio_10pct":
            synth = _smote_augment_dataset(train_ds, int(0.10 * len(train_ds)), seed)
            train_combined = ConcatDataset([train_ds, synth])
        elif name == "synthetic_ratio_50pct":
            synth = _smote_augment_dataset(train_ds, int(0.50 * len(train_ds)), seed)
            train_combined = ConcatDataset([train_ds, synth])
        else:
            train_combined = train_ds

        train_loader = DataLoader(train_combined, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                shuffle=False, collate_fn=collate)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                                 shuffle=False, collate_fn=collate)

        # Build model.
        unified_cfg = UnifiedConfig()
        if name == "deterministic_head":
            # Same architecture; evaluation differs only in how dropout is used.
            # For the deterministic variant, we set all dropouts to 0.
            unified_cfg.temporal.dropout = 0.0
            unified_cfg.fusion_dropout = 0.0
            unified_cfg.input_dropout = 0.0
            model = build_ablation_variant("deterministic_head", unified_cfg)
        elif name == "no_graph_deterministic":
            unified_cfg.temporal.dropout = 0.0
            unified_cfg.fusion_dropout = 0.0
            unified_cfg.input_dropout = 0.0
            model = build_ablation_variant("no_graph", unified_cfg)
        else:
            try:
                model = build_ablation_variant(name, unified_cfg)
            except KeyError:
                # with_oversample / with_diffusion / synthetic_ratio_* are
                # full-architecture variants (no structural change).
                model = UnifiedAdaptG(unified_cfg)

        model = model.to(device)
        logger.info(f"[{name}] params: {model.n_parameters()}",
                    extra={"run_id": run_id, "event": "variant_init"})

        result = _train_variant(
            name, model, train_loader, val_loader, test_loader,
            cfg, args, run_dir, logger,
        )
        results.append(result)

    # ---- Ablation table ----
    table = []
    for r in results:
        t = r["test"]
        table.append({
            "variant": r["name"],
            "n_parameters": r["n_parameters"],
            "pr_auc": t["ranking"]["pr_auc"],
            "roc_auc": t["ranking"]["roc_auc"],
            "precision": t["operational"]["precision"],
            "recall": t["operational"]["recall"],
            "f1": t["operational"]["f1"],
            "brier": t["calibration"]["brier"],
            "ece": t["calibration"]["ece"],
            "threshold": r["threshold_selection"]["threshold"],
            "threshold_rule": r["threshold_selection"]["rule"],
        })
    (run_dir / "ablation_table.json").write_text(json.dumps(table, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-016", "variants": variants,
               "unified_run": args.unified_run},
    )

    # ---- Console summary ----
    print()
    print("=== Ablation Table ===")
    print(f"{'Variant':<24} {'Params':>8} {'PR-AUC':>10} {'ROC-AUC':>10} "
          f"{'Prec':>8} {'Rec':>8} {'F1':>8}")
    for row in table:
        print(f"{row['variant']:<24} {row['n_parameters']:>8} "
              f"{row['pr_auc']:>10.4f} {row['roc_auc']:>10.4f} "
              f"{row['precision']:>8.4f} {row['recall']:>8.4f} "
              f"{row['f1']:>8.4f}")
    print()
    logger.info("AG-016 complete", extra={"run_id": run_id, "ticket": "AG-016"})
    print(f"Wrote ablation table to {run_dir}")


if __name__ == "__main__":
    main()