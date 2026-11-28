"""Adapt-G: single end-to-end model combining temporal + graph + probabilistic head.

Design (matching brief Section 5 and the acceptance criteria):

- One forward pass: (seq, mask, cur, snapshot_batch) -> logit.
- One training objective: BCE with label smoothing, moderate pos_weight.
- All parameters trainable; gradients reach every component.
- One checkpoint; no dependence on separately trained components at inference.

Regularization (post-AG-010-diagnosis):
- Smaller model: d_model=32, gnn_hidden=32, fusion_dim=64 (~55K params).
- Input dropout on seq and gnn_X (0.2).
- Higher fusion dropout (0.3).
- These were added after the first run overfit on train-period patterns
  (val PR-AUC 0.111 -> test 0.047); see docs/unified_report.md for the
  post-mortem.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from adapt_g.models.gnn.model import GNNConfig, GraphSAGE
from adapt_g.models.temporal.transformer import TemporalConfig, TemporalTransformer


@dataclass
class UnifiedConfig:
    temporal: TemporalConfig = None
    graph: GNNConfig = None
    fusion_dim: int = 64
    fusion_dropout: float = 0.3
    head_hidden: int = 32
    input_dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.temporal is None:
            # Smaller temporal encoder (was d_model=64, n_layers=2, d_ff=128)
            self.temporal = TemporalConfig(
                d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.2,
            )
        if self.graph is None:
            # Smaller graph encoder (was hidden_dim=64, n_layers=2)
            self.graph = GNNConfig(hidden_dim=32, n_layers=2, dropout=0.2)


class UnifiedAdaptG(nn.Module):
    def __init__(self, cfg: UnifiedConfig):
        super().__init__()
        self.cfg = cfg

        # ---- Temporal encoder ----
        self.temporal_encoder = TemporalTransformer(cfg.temporal)
        self.temporal_encoder.head = nn.Identity()
        d_model = cfg.temporal.d_model
        self.temporal_norm = nn.LayerNorm(2 * d_model)

        # ---- Graph encoder ----
        self.graph_encoder = GraphSAGE(cfg.graph)
        self.graph_encoder.head = nn.Identity()
        gnn_hidden = cfg.graph.hidden_dim
        self.graph_norm = nn.LayerNorm(gnn_hidden)

        # ---- Input dropout (applied to raw inputs) ----
        self.input_dropout = nn.Dropout(cfg.input_dropout)

        # ---- Fusion ----
        fusion_in = d_model + gnn_hidden
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, cfg.fusion_dim),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
        )

        # ---- Probabilistic head ----
        self.head = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def _encode_temporal(self, seq, mask, cur):
        x = self.temporal_encoder.step_proj(seq)
        x = self.temporal_encoder.pos(x)
        x = self.temporal_encoder.norm(x)
        pad_mask = ~mask
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # Transformer attention over a fully masked row has no valid keys and
        # can produce NaNs. Unmask one zero placeholder for attention only;
        # the original mask still excludes it from sequence pooling.
        safe_pad_mask = pad_mask.clone()
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            safe_pad_mask[empty_rows, 0] = False
        enc = self.temporal_encoder.encoder(
            x, src_key_padding_mask=safe_pad_mask
        )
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

    def _fuse(self, temporal_vec, graph_vec):
        d_model = self.cfg.temporal.d_model
        pooled = temporal_vec[:, :d_model]
        cur = temporal_vec[:, d_model:]
        temporal_compact = pooled + cur
        return torch.cat([temporal_compact, graph_vec], dim=-1)

    def forward(self, seq, mask, cur, gnn_X, gnn_adj, gnn_root):
        # Input dropout on raw features only.
        seq = self.input_dropout(seq)
        gnn_X = self.input_dropout(gnn_X)
        t = self.temporal_norm(self._encode_temporal(seq, mask, cur))
        g = self.graph_norm(self._encode_graph(gnn_X, gnn_adj, gnn_root))
        fused = self._fuse(t, g)
        z = self.fusion(fused)
        return self.head(z).squeeze(-1)

    def predict_mc(self, *args, n_samples: int = 10, **kwargs):
        self.train()
        outs = []
        with torch.no_grad():
            for _ in range(n_samples):
                outs.append(torch.sigmoid(self.forward(*args, **kwargs)))
        self.eval()
        stacked = torch.stack(outs, dim=0)
        return stacked.mean(dim=0), stacked.std(dim=0)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)