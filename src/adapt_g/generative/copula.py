"""Gaussian copula baseline generator (fit on standardized fraud)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CopulaGenerator:
    mean: np.ndarray | None = None
    cov: np.ndarray | None = None
    reg: float = 1e-3

    def fit(self, X: np.ndarray) -> "CopulaGenerator":
        self.mean = X.mean(axis=0)
        self.cov = np.cov(X, rowvar=False) + self.reg * np.eye(X.shape[1])
        return self

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.mean, self.cov, size=n).astype(np.float32)