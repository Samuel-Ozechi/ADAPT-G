"""AG-010: train the unified Adapt-G model end-to-end.

Two declared variants:
- `unified` (headline): encoders randomly initialised, all params trained from scratch.
- `unified-warmstart`: encoders initialised from AG-007 / AG-009 weights, then ALL
  parameters unfrozen and trained jointly.

Both are reported next to the end-to-end result per brief Section 5.

Regularization (post-AG-010-diagnosis):
- pos_weight=3.0 (was neg/pos≈27) to avoid score inflation.
- weight_decay=1e-4.
- label_smoothing=0.05.
- OneCycleLR with max_lr=3e-4.
- Early stopping on val PR-AUC (patience=3, restore best checkpoint).

Usage:
  python scripts/train_unified.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis \
    --variant end_to_end          # or warmstart
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from adapt_g.config import load_config
from adapt_g.evaluation.report import build_report, write_report
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed


# ----------------------------------------------------------------------
# Frozen-reference loader (unchanged)
# ----------------------------------------------------------------------
def _load_frozen_refs(path: str = "configs/frozen_references.json") -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"frozen references not found at {path}. "
            "Run freeze_reference.py for baseline, transformer, gnn first."
        )
    refs = json.loads(p.read_text())
    for name in ("baseline", "transformer", "gnn"):
        if name not in refs:
            raise RuntimeError(
                f"frozen reference missing for '{name}'. "
                "All three Tier-2 components must be frozen before AG-010."
            )
        if not Path(refs[name]["preds_dir"]).exists():
            raise FileNotFoundError(
                f"preds for '{name}' missing: {refs[name]['preds_dir']}"
            )
    return refs


# ----------------------------------------------------------------------
# Training / evaluation helpers
# ----------------------------------------------------------------------
def _train_one_epoch(model, loader, optimiser, scheduler, loss_fn, device):
    model.train()
    total_loss = 0.0
    total = 0
    branch_grad_norms = {"temporal": [], "graph": [], "fusion": [], "head": []}
    batch_losses = []

    for batch in loader:
        seq = batch["seq"].to(device)
        mask = batch["mask"].to(device)
        cur = batch["cur"].to(device)
        y = batch["y"].to(device)
        gnn_X = batch["gnn_X"].to(device)
        gnn_adj = batch["gnn_adj"].to(device)
        gnn_root = batch["gnn_root"].to(device)

        logits = model(seq, mask, cur, gnn_X, gnn_adj, gnn_root)
        loss = loss_fn(logits, y)

        optimiser.zero_grad()
        loss.backward()

        for name, module in (
            ("temporal", model.temporal_encoder),
            ("graph", model.graph_encoder),
            ("fusion", model.fusion),
            ("head", model.head),
        ):
            sq = sum(p.grad.detach().norm() ** 2 for p in module.parameters()
                     if p.grad is not None)
            branch_grad_norms[name].append(float(sq.sqrt()))

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        scheduler.step()

        total_loss += float(loss.item()) * len(y)
        total += len(y)
        batch_losses.append(float(loss.item()))

    return {
        "mean_loss": total_loss / max(total, 1),
        "batch_losses": batch_losses,
        "grad_norms": {k: float(np.mean(v)) if v else 0.0
                       for k, v in branch_grad_norms.items()},
    }


def _predict(model, loader, device):
    model.eval()
    scores = []
    ids = []
    ys = []
    with torch.no_grad():
        for batch in loader:
            seq = batch["seq"].to(device)
            mask = batch["mask"].to(device)
            cur = batch["cur"].to(device)
            gnn_X = batch["gnn_X"].to(device)
            gnn_adj = batch["gnn_adj"].to(device)
            gnn_root = batch["gnn_root"].to(device)
            logits = model(seq, mask, cur, gnn_X, gnn_adj, gnn_root)
            scores.append(torch.sigmoid(logits).cpu().numpy())
            ids.extend(batch["ids"])
            ys.extend(batch["y"].cpu().numpy())
    return np.concatenate(scores), np.array(ids), np.array(ys)


def _val_pr_auc(model, val_loader, device) -> float:
    s, _, y = _predict(model, val_loader, device)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def _warmstart_encoders(model: UnifiedAdaptG, refs: dict, logger) -> None:
    temporal_path = Path(refs["transformer"]["preds_dir"]).parent / "temporal_model.pt"
    gnn_path = Path(refs["gnn"]["preds_dir"]).parent / "gnn_model.pt"
    if not temporal_path.exists():
        raise FileNotFoundError(f"missing temporal checkpoint: {temporal_path}")
    if not gnn_path.exists():
        raise FileNotFoundError(f"missing gnn checkpoint: {gnn_path}")

    t_state = torch.load(temporal_path, map_location="cpu")
    g_state = torch.load(gnn_path, map_location="cpu")

    temporal_mapping = {f"temporal_encoder.{k}": v for k, v in t_state.items()}
    missing, unexpected = model.load_state_dict(temporal_mapping, strict=False)
    logger.info(f"warmstart temporal: missing={len(missing)} unexpected={len(unexpected)}")

    gnn_mapping = {f"graph_encoder.{k}": v for k, v in g_state.items()}
    missing, unexpected = model.load_state_dict(gnn_mapping, strict=False)
    logger.info(f"warmstart gnn: missing={len(missing)} unexpected={len(unexpected)}")

    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    if frozen:
        raise RuntimeError(f"warmstart left params frozen: {frozen}")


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
    ap.add_argument("--cache-dir", default="cache/ieee_cis")
    ap.add_argument("--variant", choices=["end_to_end", "warmstart"], default="end_to_end")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--pos-weight", type=float, default=3.0)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    cfg = load_config(*config_paths)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    torch.manual_seed(seed)

    tag = "unified" if args.variant == "end_to_end" else "unified-warmstart"
    run_id = new_run_id(tag)
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger(f"adapt_g.{tag}", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    refs = _load_frozen_refs()
    logger.info(f"frozen refs: baseline={refs['baseline']['run_id']}, "
                f"transformer={refs['transformer']['run_id']}, gnn={refs['gnn']['run_id']}",
                extra={"run_id": run_id, "tag": tag})

    cache_dir = Path(args.cache_dir)
    k_hops = 2
    collate = collate_fn_factory(k_hops)
    train_ds = UnifiedDataset(cache_dir, "train")
    val_ds = UnifiedDataset(cache_dir, "val")
    test_ds = UnifiedDataset(cache_dir, "test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=0)

    logger.info(f"datasets: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
                extra={"run_id": run_id, "tag": tag})

    model = UnifiedAdaptG(UnifiedConfig()).to(device)
    logger.info(f"params: {model.n_parameters()}", extra={"run_id": run_id, "tag": tag})
    if args.variant == "warmstart":
        _warmstart_encoders(model, refs, logger)
        logger.info(f"params after warmstart: {model.n_parameters()}")

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=total_steps,
        pct_start=0.1, anneal_strategy="cos",
    )
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([args.pos_weight], dtype=torch.float, device=device),
    )
    # Manual label smoothing for BCEWithLogitsLoss.
    def smoothed_loss(logits, y):
        y_smooth = y * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
        return loss_fn(logits, y_smooth)

    # ---- Training loop with early stopping ----
    balance_log = []
    best_val_pr = -float("inf")
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        train_stats = _train_one_epoch(
            model, train_loader, optimiser, scheduler, smoothed_loss, device,
        )
        val_pr = _val_pr_auc(model, val_loader, device)
        balance_log.append({
            "epoch": epoch + 1,
            "mean_loss": train_stats["mean_loss"],
            "val_pr_auc": val_pr,
            "grad_norms": train_stats["grad_norms"],
        })
        logger.info(
            f"epoch {epoch+1}/{args.epochs} loss={train_stats['mean_loss']:.4f} "
            f"val_pr={val_pr:.4f} grads={train_stats['grad_norms']}",
            extra={"run_id": run_id, "event": "epoch_end"},
        )

        if val_pr > best_val_pr + 1e-4:
            best_val_pr = val_pr
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            logger.info(f"  new best val PR-AUC {val_pr:.4f}",
                        extra={"run_id": run_id, "event": "new_best"})
        else:
            epochs_no_improve += 1
            logger.info(f"  no improvement ({epochs_no_improve}/{args.patience})",
                        extra={"run_id": run_id, "event": "no_improve"})
            if epochs_no_improve >= args.patience:
                logger.info(f"early stopping at epoch {epoch+1}",
                            extra={"run_id": run_id, "event": "early_stop"})
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(f"restored best state from epoch {best_epoch} (val_pr={best_val_pr:.4f})",
                    extra={"run_id": run_id, "event": "restore_best"})

    # ---- Predictions ----
    s_tr, ids_tr, y_tr = _predict(model, train_loader, device)
    s_va, ids_va, y_va = _predict(model, val_loader, device)
    s_te, ids_te, y_te = _predict(model, test_loader, device)

    preds_dir = run_dir / "preds" / tag
    preds_dir.mkdir(parents=True, exist_ok=True)
    for name, ids, y, s in (
        ("train", ids_tr, y_tr, s_tr),
        ("val", ids_va, y_va, s_va),
        ("test", ids_te, y_te, s_te),
    ):
        pd.DataFrame({"TransactionID": ids, "y_true": y, "y_score": s}).to_csv(
            preds_dir / f"{name}.csv", index=False
        )

    # ---- Reports (both threshold rules) ----
    report_max_f1 = build_report(y_tr, s_tr, y_va, s_va, y_te, s_te,
                                model_name=tag, threshold_rule="max_f1")
    write_report(report_max_f1, run_dir / "evaluation" / tag / "max_f1")

    report_top_k = build_report(y_tr, s_tr, y_va, s_va, y_te, s_te,
                               model_name=f"{tag}-top5pct",
                               threshold_rule="top_k_alert_rate",
                               alert_rate=0.05)
    write_report(report_top_k, run_dir / "evaluation" / tag / "top5pct")

    # ---- Cost report ----
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(3):
            t0 = time.perf_counter()
            _predict(model, test_loader, device)
            times.append(time.perf_counter() - t0)
    cost = {
        "n_test": len(test_ds),
        "forward_mean_s": float(np.mean(times)),
        "forward_std_s": float(np.std(times)),
        "batch_size": args.batch_size,
        "device": device,
        "n_parameters": model.n_parameters(),
        "sampler_is_offline": True,
        "pos_weight": args.pos_weight,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "lr": args.lr,
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_pr,
    }
    (run_dir / "unified_cost_report.json").write_text(json.dumps(cost, indent=2))
    (run_dir / "loss_balance_report.json").write_text(json.dumps(balance_log, indent=2))

    # ---- Frozen reference + checkpoint ----
    frozen = {
        "tag": tag,
        "variant": args.variant,
        "warmstart_from": (
            {"transformer": refs["transformer"]["run_id"],
             "gnn": refs["gnn"]["run_id"]}
            if args.variant == "warmstart" else None
        ),
        "epochs_trained": len(balance_log),
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_pr,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "pos_weight": args.pos_weight,
        "n_parameters": model.n_parameters(),
        "device": device,
        "cache_dir": str(cache_dir),
    }
    (run_dir / "frozen_unified_reference.json").write_text(json.dumps(frozen, indent=2))
    torch.save(model.state_dict(), run_dir / "unified_model.pt")

    write_manifest(
        run_dir=run_dir, cfg=cfg,
        dataset_version="ieee_cis",
        split_boundaries=None,
        extra={"ticket": "AG-010", "tag": tag, "variant": args.variant},
    )
    logger.info(f"AG-010 {tag} complete", extra={"run_id": run_id, "tag": tag})
    print(f"Wrote unified reference to {run_dir}")


if __name__ == "__main__":
    main()