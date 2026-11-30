"""Memorization / privacy check via nearest-neighbor distance."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def check_memorization(
    generated: np.ndarray,
    real_train: np.ndarray,
    k: int = 1,
    eps_quantile: float = 0.01,
) -> dict:
    """Compare nearest-neighbor distances of generated vs. random real.

    A generated row is a "near-duplicate" if its distance to the nearest
    real training row is smaller than the eps_quantile of the distribution
    of real-to-real NN distances. That threshold is calibrated on real data,
    so memorization is relative to natural similarity in the training set.
    """
    if len(generated) == 0 or len(real_train) < 2:
        return {"n_gen": len(generated), "n_real": len(real_train),
                "memorization_rate": 0.0, "threshold": None}

    nn_real = NearestNeighbors(n_neighbors=2).fit(real_train)
    # Distance of each real row to its nearest *other* real row.
    real_dists, _ = nn_real.kneighbors(real_train)
    real_nn_dists = real_dists[:, 1]
    eps = float(np.quantile(real_nn_dists, eps_quantile))

    nn_gen = NearestNeighbors(n_neighbors=1).fit(real_train)
    gen_dists, _ = nn_gen.kneighbors(generated)
    gen_nn_dists = gen_dists[:, 0]

    n_near_dup = int((gen_nn_dists < eps).sum())
    return {
        "n_gen": int(len(generated)),
        "n_real": int(len(real_train)),
        "eps_quantile": float(eps_quantile),
        "distance_threshold": eps,
        "mean_gen_nn_distance": float(gen_nn_dists.mean()),
        "min_gen_nn_distance": float(gen_nn_dists.min()),
        "mean_real_nn_distance": float(real_nn_dists.mean()),
        "memorization_count": n_near_dup,
        "memorization_rate": n_near_dup / len(generated),
        "diversity_ratio": float(gen_nn_dists.mean() / real_nn_dists.mean())
                           if real_nn_dists.mean() > 0 else None,
    }