import importlib.util
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).parents[1] / "experiments" / "legit_only_temporal_experiment.py"
SPEC = importlib.util.spec_from_file_location("legit_only_temporal_experiment", SCRIPT)
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)


def test_categorical_preprocessor_handles_pandas_nullable_missing_values():
    frame = pd.DataFrame({"cat_DeviceInfo": pd.Series(["device-a"] * 30 + [pd.NA], dtype="string")})
    preprocessor = EXPERIMENT.make_preprocessor(frame, list(frame.columns))

    transformed = preprocessor.fit_transform(frame)

    assert transformed.shape[0] == len(frame)
    assert transformed.shape[1] > 0
