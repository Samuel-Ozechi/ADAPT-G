"""Config argument tests for the generative feasibility driver."""
from scripts.generative_feasibility import _load_cli_config


def test_repeated_config_arguments_are_deep_merged(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("project: {name: adapt-g, seed: 42}\npaths: {runs: runs}\n")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("project: {seed: 0}\n")

    cfg, args = _load_cli_config([
        "--config", str(base), "--config", str(overlay),
        "--n-synthetic", "25", "--epochs", "2",
    ])

    assert cfg == {
        "project": {"name": "adapt-g", "seed": 0},
        "paths": {"runs": "runs"},
    }
    assert args.n_synthetic == 25
    assert args.epochs == 2