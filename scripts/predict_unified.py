"""Regenerate unified-model fold predictions from a saved checkpoint.

Usage:
  python scripts/predict_unified.py --run-id unified-YYYY-MM-DD-HHMMSS-xxxxxx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from adapt_g.models.unified import UnifiedAdaptG, UnifiedConfig, UnifiedDataset
from adapt_g.models.unified.dataset import collate_fn_factory


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS can terminate this long, graph-heavy inference process with a native
    # segmentation fault on some PyTorch/macOS combinations. Keep it opt-in.
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/ieee_cis"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--device", default=None,
        help="cuda, mps, or cpu; defaults to CUDA when available, otherwise CPU",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    run_dir = Path("runs") / args.run_id
    checkpoint_path = run_dir / "unified_model.pt"
    reference_path = run_dir / "frozen_unified_reference.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"unified checkpoint not found: {checkpoint_path}")
    if not reference_path.is_file():
        raise FileNotFoundError(f"unified run reference not found: {reference_path}")

    reference = json.loads(reference_path.read_text())
    if reference.get("tag") != "unified":
        raise ValueError(f"run {args.run_id} is not a unified run")

    device = torch.device(args.device) if args.device else _default_device()
    model = UnifiedAdaptG(UnifiedConfig()).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    output_dir = run_dir / "preds" / "unified"
    output_dir.mkdir(parents=True, exist_ok=True)
    collate = collate_fn_factory(k_hops=2)

    for fold in ("train", "val", "test"):
        print(f"Scoring {fold} fold on {device}...", flush=True)
        dataset = UnifiedDataset(args.cache_dir, fold)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=0,
        )
        ids: list[int] = []
        labels: list[float] = []
        scores: list[float] = []
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, start=1):
                logits = model(
                    batch["seq"].to(device),
                    batch["mask"].to(device),
                    batch["cur"].to(device),
                    batch["gnn_X"].to(device),
                    batch["gnn_adj"].to(device),
                    batch["gnn_root"].to(device),
                )
                probabilities = torch.sigmoid(logits).cpu().numpy()
                if not np.isfinite(probabilities).all():
                    bad = np.flatnonzero(~np.isfinite(probabilities))[:10]
                    bad_ids = [batch["ids"][i] for i in bad]
                    raise FloatingPointError(
                        f"non-finite scores for {fold} transactions: {bad_ids}"
                    )
                ids.extend(batch["ids"])
                labels.extend(batch["y"].cpu().numpy().tolist())
                scores.extend(probabilities.tolist())
                if batch_index % 100 == 0:
                    print(
                        f"  {fold}: processed {len(scores):,}/{len(dataset):,}",
                        flush=True,
                    )

        output_path = output_dir / f"{fold}.csv"
        pd.DataFrame({
            "TransactionID": ids,
            "y_true": labels,
            "y_score": scores,
        }).to_csv(output_path, index=False)
        print(f"Wrote {output_path} ({len(ids)} rows)")


if __name__ == "__main__":
    main()
