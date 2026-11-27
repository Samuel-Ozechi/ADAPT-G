"""Train the unified Adapt-G model end-to-end.

Two declared variants:
- `unified` (headline): encoders randomly initialised, all params trained from scratch.
- `unified-warmstart`: encoders initialised from AG-007 (transformer) and
  AG-009 (gnn) weights, then ALL parameters unfrozen and trained jointly.

Both are reported next to the end-to-end result per brief Section 5.

Usage:
  python scripts/train_unified.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --cache-dir cache/ieee_cis \
    --variant end_to_end          # or warmstart
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from adapt_g.config import load_config
from adapt_g.evaluation.report import build_report, write_report
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.dataset import collate_fn_factory
from adapt_g.seeding import set_seed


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
    return refs


def _train_one_epoch(model, loader, optimiser, loss_fn, device, k_hops):
    model.train()
    total_loss = 0.0
    total = 0
    branch_grad_norms = {"temporal": [], "graph": [], "fusion": [], "head": []}
    batch_losses = []

    for batch_idx, batch in enumerate(loader):
        seq = batch["seq"].to(device)
        mask = batch["mask"].to(device)
        cur = batch["cur"].to(device)
        y = batch["y"].to(device)
        gnn_X = batch["gnn_X"].to(device)
        gnn_adj = batch["gnn_adj"].to(device)
        gnn_root = batch["gnn_root"].to(device)

        checked_inputs = (("seq", seq), ("cur", cur), ("gnn_X", gnn_X), ("labels", y))
        input_finiteness = torch.stack([
            torch.isfinite(tensor).all() for _, tensor in checked_inputs
        ])
        if not input_finiteness.all():
            for name, tensor in checked_inputs:
                if not torch.isfinite(tensor).all():
                    bad_rows = torch.where(
                        ~torch.isfinite(tensor).reshape(len(y), -1).all(dim=1)
                    )[0]
                    bad_ids = [batch["ids"][i] for i in bad_rows[:10].tolist()]
                    raise FloatingPointError(
                        f"non-finite {name} input in batch {batch_idx}; "
                        f"affected transaction IDs (up to 10): {bad_ids}"
                    )

        logits = model(seq, mask, cur, gnn_X, gnn_adj, gnn_root)
        if not torch.isfinite(logits).all():
            with torch.no_grad():
                temporal = model._encode_temporal(seq, mask, cur)
                graph = model._encode_graph(gnn_X, gnn_adj, gnn_root)
                fused = model._fuse(temporal, graph)
                hidden = model.fusion(fused)
            bad_rows = torch.where(~torch.isfinite(logits))[0]
            bad_ids = [batch["ids"][i] for i in bad_rows[:10].tolist()]
            raise FloatingPointError(
                f"non-finite logits in batch {batch_idx}; "
                f"temporal_finite={bool(torch.isfinite(temporal).all())}, "
                f"graph_finite={bool(torch.isfinite(graph).all())}, "
                f"fusion_finite={bool(torch.isfinite(hidden).all())}; "
                f"affected transaction IDs (up to 10): {bad_ids}"
            )
        loss = loss_fn(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss in batch {batch_idx}")

        optimiser.zero_grad()
        loss.backward()
        
        # Gradient clipping to mitigate instability from warmstart
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        parameters_with_grad = [
            (name, parameter) for name, parameter in model.named_parameters()
            if parameter.grad is not None
        ]
        finite_gradients = torch.stack([
            torch.isfinite(parameter.grad).all()
            for _, parameter in parameters_with_grad
        ])
        if not finite_gradients.all():
            bad_gradients = [
                name for name, parameter in parameters_with_grad
                if not torch.isfinite(parameter.grad).all()
            ]
            raise FloatingPointError(
                f"non-finite gradients in batch {batch_idx}: {bad_gradients}"
            )

        # Capture per-branch gradient norms before optimiser step.
        for name, module in (
            ("temporal", model.temporal_encoder),
            ("graph", model.graph_encoder),
            ("fusion", model.fusion),
            ("head", model.head),
        ):
            sq = sum(p.grad.detach().norm() ** 2 for p in module.parameters()
                     if p.grad is not None)
            branch_grad_norms[name].append(float(sq.sqrt()))

        optimiser.step()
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


def _warmstart_encoders(model: UnifiedAdaptG, refs: dict, logger) -> None:
    """Load AG-007 and AG-009 weights into the unified encoders. Leaves all params unfrozen."""
    temporal_path = Path(refs["transformer"]["preds_dir"]) / "temporal_model.pt"
    gnn_path = Path(refs["gnn"]["preds_dir"]) / "gnn_model.pt"

    if not temporal_path.exists():
        raise FileNotFoundError(f"missing temporal checkpoint: {temporal_path}")
    if not gnn_path.exists():
        raise FileNotFoundError(f"missing gnn checkpoint: {gnn_path}")

    t_state = torch.load(temporal_path, map_location="cpu")
    g_state = torch.load(gnn_path, map_location="cpu")

    # Remap keys: transformer checkpoint's "step_proj.*", "encoder.*", "cur_mlp.*", "head.*"
    # -> unified's "temporal_encoder.step_proj.*", etc.
    temporal_mapping = {}
    for k, v in t_state.items():
        temporal_mapping[f"temporal_encoder.{k}"] = v
    missing, unexpected = model.load_state_dict(temporal_mapping, strict=False)
    logger.info(f"warmstart temporal: missing={len(missing)} unexpected={len(unexpected)}",
                extra={"event": "warmstart_temporal"})

    # Remap gnn keys -> "graph_encoder.*"
    gnn_mapping = {}
    for k, v in g_state.items():
        gnn_mapping[f"graph_encoder.{k}"] = v
    missing, unexpected = model.load_state_dict(gnn_mapping, strict=False)
    logger.info(f"warmstart gnn: missing={len(missing)} unexpected={len(unexpected)}",
                extra={"event": "warmstart_gnn"})

    # Explicitly verify all parameters are trainable.
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    if frozen:
        raise RuntimeError(f"warmstart left params frozen: {frozen}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--cache-dir", default="cache/ieee_cis")
    ap.add_argument("--variant", choices=["end_to_end", "warmstart"], default="end_to_end")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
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
    logger.info(f"frozen refs loaded: baseline={refs['baseline']['run_id']}, "
                f"transformer={refs['transformer']['run_id']}, gnn={refs['gnn']['run_id']}",
                extra={"run_id": run_id, "tag": tag})

    cache_dir = Path(args.cache_dir)
    k_hops = 2  # matches sampler config used during caching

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

    # Pos weight from train fold.
    pos = int(train_ds.y.sum())
    neg = len(train_ds.y) - pos
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float, device=device)

    model = UnifiedAdaptG(UnifiedConfig()).to(device)
    logger.info(f"params before warmstart: {model.n_parameters()}",
                extra={"run_id": run_id, "tag": tag})

    if args.variant == "warmstart":
        _warmstart_encoders(model, refs, logger)
        logger.info(f"params after warmstart: {model.n_parameters()}",
                    extra={"run_id": run_id, "tag": tag})

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Training loop.
    balance_log = []
    with torch.autograd.detect_anomaly():
        for epoch in range(args.epochs):
            train_stats = _train_one_epoch(model, train_loader, optimiser, loss_fn, device, k_hops)
            balance_log.append({"epoch": epoch + 1, **train_stats})
            logger.info(
                f"epoch {epoch+1}/{args.epochs} loss={train_stats['mean_loss']:.4f} "
                f"grad_norms={train_stats['grad_norms']}",
                extra={"run_id": run_id, "event": "epoch_end"},
            )

    # Predict all folds.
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

    # Evaluate with both threshold rules.
    report_max_f1 = build_report(y_tr, s_tr, y_va, s_va, y_te, s_te,
                                model_name=tag, threshold_rule="max_f1")
    write_report(report_max_f1, run_dir / "evaluation" / tag / "max_f1")

    report_top_k = build_report(y_tr, s_tr, y_va, s_va, y_te, s_te,
                               model_name=f"{tag}-top5pct",
                               threshold_rule="top_k_alert_rate",
                               alert_rate=0.05)
    write_report(report_top_k, run_dir / "evaluation" / tag / "top5pct")

    # Cost report (forward pass only; sampler is offline via cache).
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
        "sampler_overhead_note": "Snapshots pre-computed via scripts/cache_inputs.py; not on inference path.",
    }
    (run_dir / "unified_cost_report.json").write_text(json.dumps(cost, indent=2))

    # Loss balance report.
    (run_dir / "loss_balance_report.json").write_text(json.dumps(balance_log, indent=2))

    # Frozen reference.
    frozen = {
        "tag": tag,
        "variant": args.variant,
        "warmstart_from": (
            {"transformer": refs["transformer"]["run_id"],
             "gnn": refs["gnn"]["run_id"]}
            if args.variant == "warmstart" else None
        ),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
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