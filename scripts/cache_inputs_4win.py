"""Cache inputs for four-window temporal split.

Writes W0/W1/W2/W3 subdirectories (each with sequences.npz, snapshots.pkl,
ids.npy, y.npy, dt.npy, meta.json) under --out.

Graph construction for each target window: edges come from W0 ∪ any window
strictly earlier than the target window. This enforces temporal cutoff —
W3 snapshots can use W0/W1/W2 edges, W1 snapshots can use W0 edges only.

The sampler is deterministic; caching is safe (same transaction -> same snapshot
given the same graph build). Cache once, train many times.

Usage:
  python scripts/cache_inputs_4win.py \
    --config configs/base.yaml \
    --config configs/data/ieee_cis.yaml \
    --out cache/ieee_cis_4win
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adapt_g.config import load_config
from adapt_g.data.loader import join_identity, load_identity, load_transactions
from adapt_g.data.splits import four_window_split
from adapt_g.features.cache import _build_snapshots_for_fold
from adapt_g.features.sequences import (
    SequenceConfig, _build_product_vocab, _build_sequences_for_fold,
)
from adapt_g.graph.builder import GraphConfig, build_temporal_graph
from adapt_g.graph.sampler import SamplerConfig
from adapt_g.logging_utils import get_logger
from adapt_g.manifest import new_run_id, write_manifest
from adapt_g.seeding import set_seed


def _cache_one_window(
    window_df: pd.DataFrame,
    edges_source_df: pd.DataFrame,
    out_dir: Path,
    product_vocab: dict[str, int],
    amount_median: float,
    amount_std: float,
    seq_cfg: SequenceConfig,
    sampler_cfg: SamplerConfig,
    graph_cfg: GraphConfig,
    id_col: str,
    time_col: str,
    target_col: str,
    window_name: str,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build graph from edges_source_df (strictly earlier windows only).
    build = build_temporal_graph(edges_source_df, graph_cfg)

    seq, mask, cur = _build_sequences_for_fold(
        window_df, seq_cfg, product_vocab, amount_median, amount_std,
    )
    snapshots = _build_snapshots_for_fold(
        window_df, build, sampler_cfg, id_col, time_col,
    )

    ids = window_df[id_col].to_numpy()
    y = window_df[target_col].astype(int).to_numpy()
    dt = window_df[time_col].to_numpy()

    np.savez_compressed(out_dir / "sequences.npz", seq=seq, mask=mask, cur=cur)
    np.save(out_dir / "ids.npy", ids)
    np.save(out_dir / "y.npy", y)
    np.save(out_dir / "dt.npy", dt)

    import pickle
    with open(out_dir / "snapshots.pkl", "wb") as f:
        pickle.dump(snapshots, f, protocol=pickle.HIGHEST_PROTOCOL)

    meta = {
        "window": window_name,
        "n_rows": int(len(window_df)),
        "n_fraud": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "n_edges_source_rows": int(len(edges_source_df)),
        "n_edges_source_fraud": int(edges_source_df[target_col].sum()),
        "n_snapshots": len(snapshots),
        "n_isolated": int(sum(1 for s in snapshots if s.is_isolated)),
        "n_snapshots_with_nodes": int(sum(1 for s in snapshots if not s.is_isolated)),
        "sampler_config": {"k_hops": sampler_cfg.k_hops, "fan_out": sampler_cfg.fan_out},
        "sequence_config": {
            "max_len": seq_cfg.max_len,
            "entity_col": seq_cfg.entity_col,
            "amount_median": amount_median,
            "amount_std": amount_std,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _load_cli_config(argv: list[str] | None = None) -> tuple[dict, argparse.Namespace]:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", action="append", default=None,
        help="YAML config to load; repeat to deep-merge configs in order",
    )
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--out", default="cache/ieee_cis_4win")
    ap.add_argument("--w0-frac", type=float, default=0.60)
    ap.add_argument("--w1-frac", type=float, default=0.10)
    ap.add_argument("--w2-frac", type=float, default=0.15)
    ap.add_argument("--w3-frac", type=float, default=0.15)
    args = ap.parse_args(argv)

    config_paths = args.config or ["configs/base.yaml"]
    config_paths.extend(args.extra_config)
    return load_config(*config_paths), args


def main() -> None:
    cfg, args = _load_cli_config()
    set_seed(int(cfg["project"]["seed"]))
    run_id = new_run_id("cache4win")
    run_dir = Path(cfg["paths"]["runs"]) / run_id
    logger = get_logger("adapt_g.cache4win", run_dir / "run.log",
                        cfg["logging"]["level"], cfg["logging"]["json"])

    dcfg = cfg["data"]
    txn = load_transactions(Path(cfg["paths"]["data_raw"]), dcfg["transaction_file"])
    ident = load_identity(Path(cfg["paths"]["data_raw"]), dcfg["identity_file"])
    df = join_identity(txn, ident, dcfg["id_column"])

    W0, W1, W2, W3, bounds = four_window_split(
        df,
        time_col=dcfg["time_column"],
        id_col=dcfg["id_column"],
        target_col=dcfg["target_column"],
        w0_frac=args.w0_frac, w1_frac=args.w1_frac,
        w2_frac=args.w2_frac, w3_frac=args.w3_frac,
    )
    logger.info(f"split: W0={len(W0)} W1={len(W1)} W2={len(W2)} W3={len(W3)}",
                extra={"run_id": run_id, "ticket": "AG-012-B"})

    seq_cfg = SequenceConfig(
        time_col=dcfg["time_column"], id_col=dcfg["id_column"],
        amount_col="TransactionAmt", product_col="ProductCD", max_len=32,
    )
    sampler_cfg = SamplerConfig(k_hops=2, fan_out=10)
    graph_cfg = GraphConfig(id_col=dcfg["id_column"], time_col=dcfg["time_column"])

    product_vocab = _build_product_vocab(W0, seq_cfg.product_col)
    amt_W0 = W0["TransactionAmt"].astype(float)
    amount_median = float(amt_W0.median())
    amount_std = float(amt_W0.std(ddof=0)) or 1.0

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # W0: no prior window for edges. Build graph from W0 alone (used by no
    # earlier window; W0 snapshots have no history — they are the training
    # ground truth themselves).
    logger.info("caching W0...", extra={"run_id": run_id})
    meta_W0 = _cache_one_window(
        W0, W0, out_root / "W0", product_vocab, amount_median, amount_std,
        seq_cfg, sampler_cfg, graph_cfg,
        dcfg["id_column"], dcfg["time_column"], dcfg["target_column"], "W0",
    )

    # W1: edges from W0 only.
    logger.info("caching W1...", extra={"run_id": run_id})
    meta_W1 = _cache_one_window(
        W1, W0, out_root / "W1", product_vocab, amount_median, amount_std,
        seq_cfg, sampler_cfg, graph_cfg,
        dcfg["id_column"], dcfg["time_column"], dcfg["target_column"], "W1",
    )

    # W2: edges from W0 ∪ W1.
    logger.info("caching W2...", extra={"run_id": run_id})
    meta_W2 = _cache_one_window(
        W2, pd.concat([W0, W1], ignore_index=True),
        out_root / "W2", product_vocab, amount_median, amount_std,
        seq_cfg, sampler_cfg, graph_cfg,
        dcfg["id_column"], dcfg["time_column"], dcfg["target_column"], "W2",
    )

    # W3: edges from W0 ∪ W1 ∪ W2.
    logger.info("caching W3...", extra={"run_id": run_id})
    meta_W3 = _cache_one_window(
        W3, pd.concat([W0, W1, W2], ignore_index=True),
        out_root / "W3", product_vocab, amount_median, amount_std,
        seq_cfg, sampler_cfg, graph_cfg,
        dcfg["id_column"], dcfg["time_column"], dcfg["target_column"], "W3",
    )

    (out_root / "cache_meta.json").write_text(json.dumps({
        "bounds": bounds.__dict__,
        "product_vocab_size": len(product_vocab),
        "amount_median": amount_median,
        "amount_std": amount_std,
        "sampler": {"k_hops": sampler_cfg.k_hops, "fan_out": sampler_cfg.fan_out},
        "sequence": {"max_len": seq_cfg.max_len},
        "window_meta": {"W0": meta_W0, "W1": meta_W1, "W2": meta_W2, "W3": meta_W3},
    }, indent=2))

    write_manifest(
        run_dir=run_dir, cfg=cfg, dataset_version="ieee_cis",
        split_boundaries=bounds.__dict__,
        extra={"ticket": "AG-012-B", "phase": "cache_4win"},
    )

    print()
    print("=== Four-window cache complete ===")
    for name, m in [("W0", meta_W0), ("W1", meta_W1), ("W2", meta_W2), ("W3", meta_W3)]:
        print(f"{name}: n={m['n_rows']}, fraud={m['n_fraud']}, "
              f"rate={m['fraud_rate']:.4f}, isolated={m['n_isolated']}")
    print(f"Cache written to {out_root}")


if __name__ == "__main__":
    main()