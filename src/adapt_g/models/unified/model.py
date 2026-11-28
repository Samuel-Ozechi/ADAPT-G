"""Adapt-G: single end-to-end model combining temporal + graph + probabilistic head.

Design (matching brief Section 5 and the acceptance criteria):

- One forward pass: (seq, mask, cur, snapshot_batch) -> logit.
- One training objective: BCE with pos_weight.
- All parameters trainable; gradients reach every component.
- One checkpoint; no dependence on separately trained components at inference.

The model is intentionally a single module. There is no `temporal_model`
or `gnn_model` inside it in a way that can be loaded independently —
the temporal and graph encoders are built here and trained jointly.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from adapt_g.models.gnn.model import GNNConfig, GraphSAGE
from adapt_g.models.temporal.transformer import TemporalConfig, TemporalTransformer


@dataclass
class UnifiedConfig:
    # Temporal branch
    temporal: TemporalConfig = None
    # Graph branch
    graph: GNNConfig = None
    # Fusion
    fusion_dim: int = 128
    fusion_dropout: float = 0.1
    # Head
    head_hidden: int = 64

    def __post_init__(self) -> None:
        if self.temporal is None:
            self.temporal = TemporalConfig()
        if self.graph is None:
            self.graph = GNNConfig()


class UnifiedAdaptG(nn.Module):
    def __init__(self, cfg: UnifiedConfig):
        super().__init__()
        self.cfg = cfg

        # ---- Temporal encoder ----
        self.temporal_encoder = TemporalTransformer(cfg.temporal)
        # TemporalTransformer's head is unused here; we extract its pooled
        # representation instead. To do that cleanly, reimplement forward
        # in terms of an internal `encode` that returns the pooled vector.
        d_model = cfg.temporal.d_model
        # Replace the temporal head with identity (pooled vector is the feature).
        self.temporal_encoder.head = nn.Identity()

        # ---- Graph encoder ----
        self.graph_encoder = GraphSAGE(cfg.graph)
        # GraphSAGE's head is unused; extract root_hidden via internal method.
        # Replace head with identity to get hidden_dim.
        gnn_hidden = cfg.graph.hidden_dim
        self.graph_encoder.head = nn.Identity()

        # ---- Fusion ----
        self.fusion = nn.Sequential(
            nn.Linear(d_model + gnn_hidden, cfg.fusion_dim),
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

    # ---- temporal encode ----
    def _encode_temporal(self, seq, mask, cur) -> torch.Tensor:
        # Replicates TemporalTransformer.forward up to pooled+cur embedding,
        # but returns just the pooled+cur vector (no head).
        x = self.temporal_encoder.step_proj(seq)
        x = self.temporal_encoder.pos(x)
        pad_mask = ~mask
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        # Transformer attention over a fully masked row produces NaNs. Make
        # one placeholder position safe for attention; the original mask still
        # excludes every position from masked pooling below.
        safe_pad_mask = pad_mask.clone()
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            safe_pad_mask[empty_rows, 0] = False
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            enc = self.temporal_encoder.encoder(x, src_key_padding_mask=safe_pad_mask)
        m = mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = (enc * m).sum(dim=1) / denom
        cur_emb = self.temporal_encoder.cur_mlp(cur)
        return torch.cat([pooled, cur_emb], dim=-1)  # (B, 2*d_model)

    # ---- graph encode ----
    def _encode_graph(self, X, adj_index, root_index) -> torch.Tensor:
        # Replicates GraphSAGE.forward up to root_hidden (no head).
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
        return root_h  # (B, gnn_hidden)

    # ---- fusion: temporal + graph concatenation ----
    def _fuse(self, temporal_vec, graph_vec) -> torch.Tensor:
        # The temporal vector has width 2*d_model because TemporalTransformer
        # concatenates pooled sequence output with current-transaction features.
        # Project it to d_model before fusing so the fusion layer dimensions
        # match the declared config.
        d_model = self.cfg.temporal.d_model
        # Slice pooled half vs cur half, average to keep it simple and trainable.
        pooled = temporal_vec[:, :d_model]
        cur = temporal_vec[:, d_model:]
        temporal_compact = pooled + cur  # (B, d_model); a learnable head can
                                         # recover separate weighting if needed
        return torch.cat([temporal_compact, graph_vec], dim=-1)

    def forward(self, seq, mask, cur, gnn_X, gnn_adj, gnn_root) -> torch.Tensor:
        t = self._encode_temporal(seq, mask, cur)      # (B, 2*d_model)
        g = self._encode_graph(gnn_X, gnn_adj, gnn_root)  # (B, gnn_hidden)
        fused = self._fuse(t, g)                       # (B, d_model + gnn_hidden)
        z = self.fusion(fused)                         # (B, fusion_dim)
        return self.head(z).squeeze(-1)                # (B,)

    # ---- inference with MC Dropout (for AG-011 integration later) ----
    def predict_mc(self, *args, n_samples: int = 10, **kwargs):
        """Multiple stochastic forward passes; returns mean and std.

        Used by AG-011; AG-010 reports deterministic mean only.
        """
        self.train()  # keep dropout active
        outs = []
        with torch.no_grad():
            for _ in range(n_samples):
                outs.append(torch.sigmoid(self.forward(*args, **kwargs)))
        self.eval()
        stacked = torch.stack(outs, dim=0)
        return stacked.mean(dim=0), stacked.std(dim=0)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)