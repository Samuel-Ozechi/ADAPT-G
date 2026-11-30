"""Config argument tests for the temporal drift driver."""
from scripts.drift_check import _load_cli_config


def test_repeated_config_arguments_are_deep_merged(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("project: {name: adapt-g, seed: 42}\npaths: {runs: runs}\n")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("project: {seed: 0}\n")

    cfg, args = _load_cli_config([
        "--config", str(base), "--config", str(overlay),
        "--w0-frac", "0.5", "--w1-frac", "0.2",
        "--w2-frac", "0.2", "--w3-frac", "0.1",
    ])

    assert cfg == {
        "project": {"name": "adapt-g", "seed": 0},
        "paths": {"runs": "runs"},
    }
    assert (args.w0_frac, args.w1_frac, args.w2_frac, args.w3_frac) == (
        0.5, 0.2, 0.2, 0.1,
    )