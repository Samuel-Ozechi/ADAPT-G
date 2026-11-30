import numpy as np

from adapt_g.generative.memorization import check_memorization


def test_random_generated_not_memorized():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(200, 5))
    # Generated is drawn from a slightly wider distribution.
    gen = rng.normal(size=(100, 5)) * 1.5
    r = check_memorization(gen, real)
    assert r["memorization_rate"] < 0.05
    assert r["diversity_ratio"] > 0.5


def test_near_duplicates_detected():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(200, 5))
    # Generated is real + tiny noise: memorization.
    gen = real[:20] + rng.normal(scale=1e-4, size=(20, 5))
    r = check_memorization(gen, real)
    assert r["memorization_rate"] > 0.5