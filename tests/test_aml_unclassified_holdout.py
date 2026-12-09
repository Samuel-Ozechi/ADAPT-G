import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "experiments" / "13_aml_unseen_typology_test.py"
SPEC = importlib.util.spec_from_file_location("aml_unseen_typology_test", SCRIPT)
AML_TEST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AML_TEST)


def _sample_labels():
    classified = ["bipartite", "cycle", "fan-in", "fan-out", "gather-scatter", "random", "scatter-gather", "stack"]
    typ = np.array([name for name in classified for _ in range(2)] + ["unclassified"] * 3, dtype=object)
    att = np.array([attempt for _ in classified for attempt in (0, 1)] + [10, 11, 12])
    laundering = np.ones(len(typ), dtype=bool)
    return classified, typ, att, laundering


def test_unclassified_holdout_is_evaluation_only_by_default():
    classified, typ, att, laundering = _sample_labels()

    pos, training, holdouts = AML_TEST.select_typologies(
        typ, att, laundering, min_attempts=2, unclassified_mode="holdout", holdout_arg=""
    )

    assert len(pos) == len(typ)
    assert training == classified
    assert holdouts == ["unclassified"]


def test_unclassified_drop_and_keep_modes_preserve_prior_behavior():
    classified, typ, att, laundering = _sample_labels()

    dropped, drop_training, drop_holdouts = AML_TEST.select_typologies(
        typ, att, laundering, 2, "drop", ""
    )
    kept, keep_training, keep_holdouts = AML_TEST.select_typologies(
        typ, att, laundering, 2, "keep", ""
    )

    assert len(dropped) == len(typ) - 3
    assert drop_training == classified
    assert drop_holdouts == classified
    assert len(kept) == len(typ)
    assert keep_training == classified + ["unclassified"]
    assert keep_holdouts == classified


def test_explicit_holdout_can_select_unclassified_with_other_typologies():
    _, typ, att, laundering = _sample_labels()

    _, training, holdouts = AML_TEST.select_typologies(
        typ, att, laundering, 2, "holdout", "cycle,unclassified"
    )

    assert "unclassified" not in training
    assert holdouts == ["cycle", "unclassified"]
