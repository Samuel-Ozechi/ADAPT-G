import torch
import pytest

from adapt_g.models.gnn.model import GNNConfig
from adapt_g.models.temporal.transformer import TemporalConfig
from adapt_g.models.unified.model import UnifiedAdaptG, UnifiedConfig
from scripts.train_unified import _smooth_binary_targets, _train_one_epoch


def test_binary_label_smoothing_moves_targets_toward_neutral():
    targets = torch.tensor([0.0, 1.0])
    smoothed = _smooth_binary_targets(targets, 0.05)
    assert torch.allclose(smoothed, torch.tensor([0.025, 0.975]))


def test_input_dropout_is_disabled_in_eval_mode():
    cfg = UnifiedConfig(
        temporal=TemporalConfig(
            d_model=16, n_heads=2, n_layers=1, d_ff=32, max_len=4, dropout=0.0
        ),
        graph=GNNConfig(hidden_dim=8, n_layers=1, dropout=0.0),
        input_dropout=0.5,
        fusion_dropout=0.0,
    )
    model = UnifiedAdaptG(cfg).eval()
    seq = torch.ones(2, 4, 4)
    mask = torch.ones(2, 4, dtype=torch.bool)
    cur = torch.ones(2, 4)
    gnn_X = torch.ones(2, 1, 7)
    gnn_adj = torch.full((2, 1, 1), -1, dtype=torch.long)
    gnn_root = torch.zeros(2, dtype=torch.long)

    with torch.inference_mode():
        first = model(seq, mask, cur, gnn_X, gnn_adj, gnn_root)
        second = model(seq, mask, cur, gnn_X, gnn_adj, gnn_root)
    assert torch.equal(first, second)


def test_fully_padded_history_produces_finite_logits_and_gradients():
    cfg = UnifiedConfig(
        temporal=TemporalConfig(d_model=16, n_heads=2, n_layers=1, d_ff=32, max_len=4),
        graph=GNNConfig(hidden_dim=8, n_layers=1),
    )
    model = UnifiedAdaptG(cfg)
    batch_size = 3
    seq = torch.zeros(batch_size, 4, 4)
    mask = torch.tensor([
        [False, False, False, False],
        [True, False, False, False],
        [True, True, True, True],
    ])
    cur = torch.zeros(batch_size, 4)
    gnn_X = torch.zeros(batch_size, 1, 7)
    gnn_adj = torch.full((batch_size, 1, 1), -1, dtype=torch.long)
    gnn_root = torch.zeros(batch_size, dtype=torch.long)

    logits = model(seq, mask, cur, gnn_X, gnn_adj, gnn_root)
    assert torch.isfinite(logits).all()

    logits.sum().backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)


def test_training_fails_fast_with_ids_for_nonfinite_input():
    cfg = UnifiedConfig(
        temporal=TemporalConfig(d_model=16, n_heads=2, n_layers=1, d_ff=32, max_len=4),
        graph=GNNConfig(hidden_dim=8, n_layers=1),
    )
    model = UnifiedAdaptG(cfg)
    optimiser = torch.optim.AdamW(model.parameters())
    batch = {
        "seq": torch.zeros(2, 4, 4),
        "mask": torch.ones(2, 4, dtype=torch.bool),
        "cur": torch.zeros(2, 4),
        "y": torch.tensor([0.0, 1.0]),
        "gnn_X": torch.zeros(2, 1, 7),
        "gnn_adj": torch.full((2, 1, 1), -1, dtype=torch.long),
        "gnn_root": torch.zeros(2, dtype=torch.long),
        "ids": [101, 202],
    }
    batch["gnn_X"][1, 0, 0] = float("nan")

    with pytest.raises(FloatingPointError, match=r"gnn_X input in batch 0.*202"):
        _train_one_epoch(
            model, [batch], optimiser,
            torch.nn.BCEWithLogitsLoss(), "cpu", k_hops=2,
        )
