"""Small conditional tabular diffusion generator (MLP backbone).

Feasibility-grade: 50 diffusion steps, cosine schedule, 4-layer MLP denoiser.
Not intended for production use; intended to test whether any plausible
generative model improves downstream utility enough to justify AG-013/AG-014.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def _cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float32)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return ab.clamp(1e-5, 1.0)


class _MLPDenoiser(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, depth: int = 4, cond_dim: int = 1):
        super().__init__()
        layers = [nn.Linear(dim + 1 + cond_dim, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x_t, t_norm, cond):
        # x_t: (B, D); t_norm: (B,1) in [0,1]; cond: (B, cond_dim) one-hot
        return self.net(torch.cat([x_t, t_norm, cond], dim=-1))


@dataclass
class DiffusionGenerator:
    dim: int
    n_steps: int = 50
    hidden: int = 256
    depth: int = 4
    lr: float = 1e-3
    epochs: int = 30
    batch_size: int = 256
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.model: _MLPDenoiser | None = None
        self.alpha_bar: torch.Tensor | None = None

    def _build(self) -> None:
        self.model = _MLPDenoiser(self.dim, self.hidden, self.depth).to(self.device)
        self.alpha_bar = _cosine_alpha_bar(self.n_steps).to(self.device)

    def fit(self, X: np.ndarray, cond_label: int = 1, seed: int = 0) -> "DiffusionGenerator":
        torch.manual_seed(seed)
        np.random.seed(seed)
        self._build()
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        X_t = torch.from_numpy(X).float().to(self.device)
        n = X_t.shape[0]
        cond = torch.full((n, 1), float(cond_label), device=self.device)
        ab = self.alpha_bar

        self.model.train()
        for ep in range(self.epochs):
            idx = torch.randperm(n, device=self.device)
            for i in range(0, n, self.batch_size):
                b = idx[i:i + self.batch_size]
                x0 = X_t[b]
                t = torch.randint(0, self.n_steps, (len(b),), device=self.device)
                noise = torch.randn_like(x0)
                a = ab[t].unsqueeze(-1)
                x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
                t_norm = (t.float() / self.n_steps).unsqueeze(-1)
                pred = self.model(x_t, t_norm, cond[b])
                loss = loss_fn(pred, noise)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def sample(self, n: int, cond_label: int = 1, seed: int = 0) -> np.ndarray:
        torch.manual_seed(seed)
        assert self.model is not None and self.alpha_bar is not None
        self.model.eval()
        ab = self.alpha_bar
        x = torch.randn(n, self.dim, device=self.device)
        cond = torch.full((n, 1), float(cond_label), device=self.device)
        for t in reversed(range(self.n_steps)):
            tt = torch.full((n,), t, device=self.device, dtype=torch.long)
            t_norm = (tt.float() / self.n_steps).unsqueeze(-1)
            eps = self.model(x, t_norm, cond)
            a = ab[t]
            a_prev = ab[t - 1] if t > 0 else torch.tensor(1.0, device=self.device)
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = x0.clamp(-5.0, 5.0)  # prevent numerical blow-up
            if t > 0:
                noise = torch.randn_like(x)
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * noise
            else:
                x = x0
        return x.cpu().numpy().astype(np.float32)