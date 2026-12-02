import torch

from adapt_g.models.unified import UnifiedConfig
from adapt_g.models.unified.ablations import (
    AttentionFusionUnifiedAdaptG,
    NoGraphUnifiedAdaptG,
    NoTemporalUnifiedAdaptG,
    build_ablation_variant,
)


def _dummy_batch(b=4, L=8):
    return {
        "seq": torch.randn(b, L, 4),
        "mask": torch.ones(b, L, dtype=torch.bool),
        "cur": torch.randn(b, 4),
        "gnn_X": torch.randn(b, 5, 7),
        "gnn_adj": torch.full((b, 5, 4), -1, dtype=torch.long),
        "gnn_root": torch.zeros(b, dtype=torch.long),
    }


def test_no_graph_forward():
    model = NoGraphUnifiedAdaptG(UnifiedConfig())
    out = model(**_dummy_batch())
    assert out.shape == (4,)


def test_no_temporal_forward():
    model = NoTemporalUnifiedAdaptG(UnifiedConfig())
    out = model(**_dummy_batch())
    assert out.shape == (4,)


def test_attention_fusion_forward():
    model = AttentionFusionUnifiedAdaptG(UnifiedConfig())
    out = model(**_dummy_batch())
    assert out.shape == (4,)


def test_gradients_reach_all_branches():
    model = NoGraphUnifiedAdaptG(UnifiedConfig())
    out = model(**_dummy_batch()).sum()
    out.backward()
    for prefix in ("temporal_encoder", "fusion", "head"):
        names = [n for n, p in model.named_parameters()
                 if n.startswith(prefix) and p.grad is not None and p.grad.abs().sum() > 0]
        assert names, f"no gradients for {prefix}"


def test_unknown_variant_raises():
    try:
        build_ablation_variant("does_not_exist", UnifiedConfig())
        assert False, "should have raised"
    except KeyError:
        pass