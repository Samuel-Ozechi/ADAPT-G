import torch

from adapt_g.models.gnn.model import GNNConfig
from adapt_g.models.temporal.transformer import TemporalConfig
from adapt_g.models.unified.model import UnifiedAdaptG, UnifiedConfig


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
