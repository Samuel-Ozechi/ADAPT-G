"""Monte Carlo Dropout inference for the unified model.

Keeps dropout active during forward passes, collects N samples, returns
the mean score and std as the uncertainty estimate.

Usage:
    mean, std = mc_predict_batch(model, batch, device, n_samples=20)
"""
from __future__ import annotations

import torch

from adapt_g.models.unified import UnifiedAdaptG


def _unpack_batch(batch: dict, device: str) -> dict:
    return {
        "seq": batch["seq"].to(device),
        "mask": batch["mask"].to(device),
        "cur": batch["cur"].to(device),
        "gnn_X": batch["gnn_X"].to(device),
        "gnn_adj": batch["gnn_adj"].to(device),
        "gnn_root": batch["gnn_root"].to(device),
    }


@torch.no_grad()
def mc_predict_batch(
    model: UnifiedAdaptG,
    batch: dict,
    device: str,
    n_samples: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run N stochastic forward passes. Returns (mean, std) as probabilities."""
    model.train()  # keep dropout active
    args = _unpack_batch(batch, device)
    samples = []
    for _ in range(n_samples):
        logits = model(args["seq"], args["mask"], args["cur"],
                       args["gnn_X"], args["gnn_adj"], args["gnn_root"])
        samples.append(torch.sigmoid(logits))
    stacked = torch.stack(samples, dim=0)  # (N, B)
    return stacked.mean(dim=0), stacked.std(dim=0)


@torch.no_grad()
def deterministic_predict_batch(
    model: UnifiedAdaptG,
    batch: dict,
    device: str,
) -> torch.Tensor:
    """Standard eval-mode forward pass (dropout disabled)."""
    model.eval()
    args = _unpack_batch(batch, device)
    logits = model(args["seq"], args["mask"], args["cur"],
                   args["gnn_X"], args["gnn_adj"], args["gnn_root"])
    return torch.sigmoid(logits)