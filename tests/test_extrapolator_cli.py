"""Config argument tests for the extrapolation driver."""
from scripts.extrapolator import _load_cli_config


def test_repeated_config_arguments_are_deep_merged(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("project: {name: adapt-g, seed: 42}\npaths: {runs: runs}\n")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("project: {seed: 0}\n")

    cfg, args = _load_cli_config([
        "--config", str(base), "--config", str(overlay),
        "--cache-dir", str(tmp_path / "cache"),
        "--n-synthetic", "15", "--diffusion-epochs", "2",
    ])

    assert cfg == {
        "project": {"name": "adapt-g", "seed": 0},
        "paths": {"runs": "runs"},
    }
    assert args.cache_dir == str(tmp_path / "cache")
    assert args.n_synthetic == 15
    assert args.diffusion_epochs == 2