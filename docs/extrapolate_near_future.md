from adapt_g.generative.decay import extrapolation_decay


def test_strong_generalization():
    d = extrapolation_decay(gap_w1=0.020, gap_w3=0.018)
    assert d["survival_ratio"] == 0.9
    assert d["interpretation"] == "strong generalization: augmentation holds at W3"


def test_partial_decay():
    d = extrapolation_decay(gap_w1=0.020, gap_w3=0.010)
    assert d["survival_ratio"] == 0.5
    assert "temporal horizon" in d["interpretation"]


def test_rapid_decay():
    d = extrapolation_decay(gap_w1=0.020, gap_w3=0.002)
    assert d["survival_ratio"] == 0.1
    assert "rapid decay" in d["interpretation"]


def test_regression():
    d = extrapolation_decay(gap_w1=0.020, gap_w3=-0.005)
    assert d["survival_ratio"] < 0
    assert "regression" in d["interpretation"]


def test_zero_w1_gap():
    d = extrapolation_decay(gap_w1=0.0, gap_w3=0.005)
    assert d["survival_ratio"] is None
    assert d["decay_relative"] is None
    assert "undefined" in d["interpretation"]


def test_negative_w1_gap():
    d = extrapolation_decay(gap_w1=-0.005, gap_w3=0.010)
    assert d["survival_ratio"] is None
    assert "undefined" in d["interpretation"]