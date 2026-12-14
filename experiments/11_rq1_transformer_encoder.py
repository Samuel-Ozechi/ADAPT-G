#!/usr/bin/env python3
"""Compatibility entry point for the transformer RQ1 experiment."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "results" / "11_rq1_transformer_encoder.py"
    runpy.run_path(str(target), run_name="__main__")
