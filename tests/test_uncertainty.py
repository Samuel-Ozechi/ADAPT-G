"""Tests for MC Dropout and selective prediction."""
import numpy as np
import torch

from adapt_g.uncertainty.mc_dropout import (
    mc_predict_batch, deterministic_predict_batch,
)
from adapt_g.uncertainty.selective import selective_report


class _TinyModel(torch.nn.Module):
    """Minimal stand-in for the unified model with dropout layers."""
    def __init__(self):
        super().__init__()
        self.drop = torch.nn.Dropout(0.5)
        self.head = torch.nn.Linear(4, 1)

    def forward(self, seq, mask, cur, gnn_X, gnn_adj, gnn_root):
        x = self.drop(cur)  # use cur as the single input
        return self.head(x).squeeze(-1)


def _batch(b=8):
    return {
        "seq": torch.zeros(b, 4, 4),
        "mask": torch.ones(b, 4, dtype=torch.bool),
        "cur": torch.randn(b, 4),
        "gnn_X": torch.zeros(b, 3, 7),
        "gnn_adj": torch.full((b, 3, 2), -1, dtype=torch.long),
        "gnn_root": torch.zeros(b, dtype=torch.long),
        "y": torch.randint(0, 2, (b,)).float(),
        "ids": list(range(b)),
    }


def test_mc_predict_shapes_and_finite():
    m = _TinyModel()
    batch = _batch()
    mean, std = mc_predict_batch(m, batch, "cpu", n_samples=10)
    assert mean.shape == (8,)
    assert std.shape == (8,)
    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert (std >= 0).all()


def test_mc_predict_std_positive_with_dropout():
    m = _TinyModel()
    batch = _batch(b=32)
    _, std = mc_predict_batch(m, batch, "cpu", n_samples=20)
    # With dropout=0.5 and 20 samples, std should be meaningfully positive.
    assert (std > 0.01).all()


def test_deterministic_predict_is_stable():
    m = _TinyModel()
    batch = _batch()
    a = deterministic_predict_batch(m, batch, "cpu")
    b = deterministic_predict_batch(m, batch, "cpu")
    assert torch.allclose(a, b)


def test_selective_report_structures():
    rng = np.random.default_rng(0)
    n = 1000
    y = rng.integers(0, 2, n)
    s = rng.uniform(0, 1, n)
    u = rng.uniform(0, 1, n)
    r = selective_report(y, s, u, threshold=0.5)
    assert "full_set" in r
    assert len(r["coverage_rows"]) == 5
    for row in r["coverage_rows"]:
        assert 0 <= row["precision"] <= 1
        assert 0 <= row["recall"] <= 1
        assert 0 < row["coverage"] <= 1


def test_selective_retains_most_confident():
    y = np.array([0, 0, 0, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    u = np.array([0.01, 0.05, 0.9, 0.02, 0.04, 0.8])
    # At coverage 0.5, keep the 3 lowest-uncertainty rows (indices 0,1,3).
    r = selective_report(y, s, u, threshold=0.5, coverages=(0.5,))
    assert r["coverage_rows"][0]["retained"] == 3