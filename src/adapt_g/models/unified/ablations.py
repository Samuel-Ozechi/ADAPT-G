"""Ablation variants of the unified Adapt-G model.

Each variant is a standalone nn.Module, trained end-to-end as its own model.
No post-hoc disabling of trained components — each is instantiated from
scratch with a specific configuration.

Variants:
- NoGraphUnifiedAdaptG: temporal encoder + head (no GNN)
- NoTemporalUnifiedAdaptG: GNN encoder + head (no Transformer)
- AttentionFusionUnifiedAdaptG: temporal + graph with attention fusion
- DeterministicUnifiedAdaptG: full architecture, no MC Dropout
  (the MC Dropout variant is the default UnifiedAdaptG from AG-010)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from adapt_g.models.gnn.model import GNNConfig, GraphSAGE
from adapt_g.models.temporal.transformer import TemporalConfig, TemporalTransformer
from adapt_g.models.unified.model import UnifiedConfig


# ----------------------------------------------------------------------
# No-graph: temporal encoder only
# ----------------------------------------------------------------------
class NoGraphUnifiedAdaptG(nn.Module):
    """Temporal Transformer + head. No graph branch."""

    def __init__(self, cfg: UnifiedConfig):
        super().__init__()
        self.cfg = cfg
        self.temporal_encoder = TemporalTransformer(cfg.temporal)
        self.temporal_encoder.head = nn.Identity()
        d_model = cfg.temporal.d_model
        self.temporal_norm = nn.LayerNorm(2 * d_model)
        self.input_dropout = nn.Dropout(cfg.input_dropout)

        self.fusion = nn.Sequential(
            nn.Linear(d_model, cfg.fusion_dim),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def _encode_temporal(self, seq, mask, cur):
        x = self.temporal_encoder.step_proj(seq)
        x = self.temporal_encoder.pos(x)
        pad_mask = ~mask
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        # Transformer attention over a fully masked row produces NaNs. Make one
        # placeholder position safe; the original mask still excludes these
        # outputs from masked pooling below.
        safe_pad_mask = pad_mask.clone()
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            safe_pad_mask[empty_rows, 0] = False
        with sdpa_kernel([SDPBackend.MATH]):
            enc = self.temporal_encoder.encoder(x, src_key_padding_mask=safe_pad_mask)
        m = mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = (enc * m).sum(dim=1) / denom
        cur_emb = self.temporal_encoder.cur_mlp(cur)
        return torch.cat([pooled, cur_emb], dim=-1)

    def forward(self, seq, mask, cur, gnn_X, gnn_adj, gnn_root):
        seq = self.input_dropout(seq)
        t = self.temporal_norm(self._encode_temporal(seq, mask, cur))
        d_model = self.cfg.temporal.d_model
        pooled = t[:, :d_model]
        cur_part = t[:, d_model:]
        compact = pooled + cur_part
        z = self.fusion(compact)
        return self.head(z).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ----------------------------------------------------------------------
# No-temporal: GNN encoder only
# ----------------------------------------------------------------------
class NoTemporalUnifiedAdaptG(nn.Module):
    """GraphSAGE + head. No temporal branch."""

    def __init__(self, cfg: UnifiedConfig):
        super().__init__()
        self.cfg = cfg
        self.graph_encoder = GraphSAGE(cfg.graph)
        self.graph_encoder.head = nn.Identity()
        gnn_hidden = cfg.graph.hidden_dim
        self.graph_norm = nn.LayerNorm(gnn_hidden)
        self.input_dropout = nn.Dropout(cfg.input_dropout)

        self.fusion = nn.Sequential(
            nn.Linear(gnn_hidden, cfg.fusion_dim),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def _encode_graph(self, X, adj_index, root_index):
        h = self.graph_encoder.input_proj(X)
        for layer in self.graph_encoder.layers:
            safe = adj_index.clamp(min=0)
            neigh = torch.gather(
                h.unsqueeze(2).expand(-1, -1, safe.size(-1), -1),
                1,
                safe.unsqueeze(-1).expand(-1, -1, -1, h.size(-1)),
            )
            valid = (adj_index >= 0).unsqueeze(-1).float()
            denom = valid.sum(dim=2).clamp(min=1.0)
            adj_mean = (neigh * valid).sum(dim=2) / denom
            h = layer(h, adj_mean)
        root_h = torch.gather(
            h, 1,
            root_index.unsqueeze(1).unsqueeze(2).expand(-1, 1, h.size(-1)),
        ).squeeze(1)
        return root_h

    def forward(self, seq, mask, cur, gnn_X, gnn_adj, gnn_root):
        gnn_X = self.input_dropout(gnn_X)
        g = self.graph_norm(self._encode_graph(gnn_X, gnn_adj, gnn_root))
        z = self.fusion(g)
        return self.head(z).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ----------------------------------------------------------------------
# Attention fusion: learnable gate between temporal and graph
# ----------------------------------------------------------------------
class AttentionFusionUnifiedAdaptG(nn.Module):
    """Temporal + graph branches, attention-weighted fusion.

    Instead of concatenation, learn a scalar attention weight per row:
      alpha = sigmoid(W_a [t; g] + b)
      fused = alpha * t + (1 - alpha) * g
    then project to fusion_dim.
    """

    def __init__(self, cfg: UnifiedConfig):
        super().__init__()
        self.cfg = cfg
        self.temporal_encoder = TemporalTransformer(cfg.temporal)
        self.temporal_encoder.head = nn.Identity()
        self.graph_encoder = GraphSAGE(cfg.graph)
        self.graph_encoder.head = nn.Identity()

        d_model = cfg.temporal.d_model
        gnn_hidden = cfg.graph.hidden_dim
        self.temporal_norm = nn.LayerNorm(2 * d_model)
        self.graph_norm = nn.LayerNorm(gnn_hidden)
        self.input_dropout = nn.Dropout(cfg.input_dropout)

        # Project both to a common hidden dim for fusion.
        self.temporal_proj = nn.Linear(d_model, cfg.fusion_dim)
        self.graph_proj = nn.Linear(gnn_hidden, cfg.fusion_dim)
        self.attention = nn.Linear(2 * cfg.fusion_dim, 1)

        self.head = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def _encode_temporal(self, seq, mask, cur):
        x = self.temporal_encoder.step_proj(seq)
        x = self.temporal_encoder.pos(x)
        pad_mask = ~mask
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        # Transformer attention over a fully masked row produces NaNs. Make one
        # placeholder position safe; the original mask still excludes these
        # outputs from masked pooling below.
        safe_pad_mask = pad_mask.clone()
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            safe_pad_mask[empty_rows, 0] = False
        with sdpa_kernel([SDPBackend.MATH]):
            enc = self.temporal_encoder.encoder(x, src_key_padding_mask=safe_pad_mask)
        m = mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = (enc * m).sum(dim=1) / denom
        cur_emb = self.temporal_encoder.cur_mlp(cur)
        return torch.cat([pooled, cur_emb], dim=-1)

    def _encode_graph(self, X, adj_index, root_index):
        h = self.graph_encoder.input_proj(X)
        for layer in self.graph_encoder.layers:
            safe = adj_index.clamp(min=0)
            neigh = torch.gather(
                h.unsqueeze(2).expand(-1, -1, safe.size(-1), -1),
                1,
                safe.unsqueeze(-1).expand(-1, -1, -1, h.size(-1)),
            )
            valid = (adj_index >= 0).unsqueeze(-1).float()
            denom = valid.sum(dim=2).clamp(min=1.0)
            adj_mean = (neigh * valid).sum(dim=2) / denom
            h = layer(h, adj_mean)
        root_h = torch.gather(
            h, 1,
            root_index.unsqueeze(1).unsqueeze(2).expand(-1, 1, h.size(-1)),
        ).squeeze(1)
        return root_h

    def forward(self, seq, mask, cur, gnn_X, gnn_adj, gnn_root):
        seq = self.input_dropout(seq)
        gnn_X = self.input_dropout(gnn_X)
        t = self.temporal_norm(self._encode_temporal(seq, mask, cur))
        g = self.graph_norm(self._encode_graph(gnn_X, gnn_adj, gnn_root))

        d_model = self.cfg.temporal.d_model
        t_compact = t[:, :d_model] + t[:, d_model:]  # (B, d_model)

        t_proj = self.temporal_proj(t_compact)
        g_proj = self.graph_proj(g)

        alpha = torch.sigmoid(self.attention(torch.cat([t_proj, g_proj], dim=-1)))
        fused = alpha * t_proj + (1 - alpha) * g_proj
        return self.head(fused).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ----------------------------------------------------------------------
# Deterministic head: no MC Dropout at inference (dropout=0)
# ----------------------------------------------------------------------
class DeterministicUnifiedAdaptG(nn.Module):
    """Full architecture but with dropout disabled at inference.

    This variant is structurally identical to the full model; the difference
    is only how it's evaluated (no MC sampling). We implement it as a
    subclass of the full model for simplicity.
    """

    def __init__(self, cfg: UnifiedConfig):
        from adapt_g.models.unified.model import UnifiedAdaptG
        super().__init__()
        self.inner = UnifiedAdaptG(cfg)

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)

    def n_parameters(self) -> int:
        return self.inner.n_parameters()


# ----------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------
VARIANT_FACTORIES = {
    "no_graph": NoGraphUnifiedAdaptG,
    "no_temporal": NoTemporalUnifiedAdaptG,
    "attention_fusion": AttentionFusionUnifiedAdaptG,
    "deterministic_head": DeterministicUnifiedAdaptG,
}


def build_ablation_variant(name: str, cfg: UnifiedConfig) -> nn.Module:
    if name not in VARIANT_FACTORIES:
        raise KeyError(f"unknown ablation variant: {name}")
    return VARIANT_FACTORIES[name](cfg)