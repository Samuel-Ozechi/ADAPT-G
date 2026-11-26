"""Dataset over cached (sequence, snapshot) inputs.

Reads from cache/ieee_cis/{fold}/. Uses the same collator as AG-009 to
batch graph snapshots, plus the sequence tensors as-is.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from adapt_g.graph.sampler import SampledSubgraph
from adapt_g.models.gnn import collate_snapshots


class UnifiedDataset(Dataset):
    """Yields one example: (seq, mask, cur, sg, dt_t, label, transaction_id).

    The graph snapshot is collated at batch level (not per-item), so __getitem__
    returns a single SampledSubgraph. collate_fn() wraps the batch collator.
    """

    def __init__(self, cache_dir: Path, fold: str):
        fold_dir = cache_dir / fold
        if not fold_dir.exists():
            raise FileNotFoundError(f"cached fold not found: {fold_dir}")

        with open(fold_dir / "snapshots.pkl", "rb") as f:
            self.snapshots: list[SampledSubgraph] = pickle.load(f)
        npz = np.load(fold_dir / "sequences.npz")
        self.seq = npz["seq"]                # (n, L, F)
        self.mask = npz["mask"]              # (n, L)
        self.cur = npz["cur"]                # (n, F_cur)
        self.ids = np.load(fold_dir / "ids.npy")
        self.y = np.load(fold_dir / "y.npy")
        self.dt = np.load(fold_dir / "dt.npy")
        meta = json.loads((fold_dir / "meta.json").read_text())
        self.meta = meta

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, i: int):
        return {
            "seq": self.seq[i],
            "mask": self.mask[i],
            "cur": self.cur[i],
            "snapshot": self.snapshots[i],
            "dt": float(self.dt[i]),
            "label": int(self.y[i]),
            "id": int(self.ids[i]),
        }


def _collate_unified(items: list[dict], k_hops: int = 2) -> dict:
    """Batch collator: stack sequence tensors, collate graph snapshots."""
    seq = torch.from_numpy(np.stack([it["seq"] for it in items])).float()
    mask = torch.from_numpy(np.stack([it["mask"] for it in items])).bool()
    cur = torch.from_numpy(np.stack([it["cur"] for it in items])).float()
    y = torch.tensor([it["label"] for it in items], dtype=torch.float)
    ids = [it["id"] for it in items]

    # Graph snapshot collation: reuse AG-009's collator.
    snapshot_tuples = [(it["snapshot"], it["dt"], it["label"]) for it in items]
    gnn_batch = collate_snapshots(snapshot_tuples, k_hops=k_hops)

    return {
        "seq": seq, "mask": mask, "cur": cur, "y": y, "ids": ids,
        "gnn_X": gnn_batch.X,
        "gnn_adj": gnn_batch.adj_index,
        "gnn_root": gnn_batch.root_index,
    }


def collate_fn_factory(k_hops: int):
    def collate(items):
        return _collate_unified(items, k_hops=k_hops)
    return collate