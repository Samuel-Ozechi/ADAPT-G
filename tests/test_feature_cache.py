import numpy as np
import pandas as pd
import pytest

from adapt_g.features.cache import cache_fold, load_cached_fold
from adapt_g.features.sequences import SequenceConfig, _build_product_vocab
from adapt_g.graph.builder import GraphBuild
from adapt_g.graph.sampler import SamplerConfig
from adapt_g.models.unified.dataset import UnifiedDataset


def test_unified_dataset_rejects_lfs_pointer_cache(tmp_path):
    fold_dir = tmp_path / "train"
    fold_dir.mkdir()
    (fold_dir / "snapshots.pkl").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:0000\nsize 100\n"
    )

    with pytest.raises(RuntimeError, match="Git LFS pointer stubs"):
        UnifiedDataset(tmp_path, "train")


def test_cache_fold_uses_current_sequence_builder_signature(tmp_path):
    fold = pd.DataFrame({
        "TransactionID": [1, 2, 3],
        "isFraud": [0, 1, 0],
        "TransactionDT": [10, 20, 30],
        "TransactionAmt": [10.0, 20.0, 30.0],
        "ProductCD": ["W", "W", "C"],
        "card1": [7, 7, 7],
    })
    seq_cfg = SequenceConfig(max_len=2)
    vocab = _build_product_vocab(fold, seq_cfg.product_col)

    cached = cache_fold(
        df=fold,
        build=GraphBuild(edges=[], node_last_active={}),
        out_dir=tmp_path / "train",
        product_vocab=vocab,
        seq_cfg=seq_cfg,
        sampler_cfg=SamplerConfig(k_hops=2, fan_out=2),
        id_col="TransactionID",
        time_col="TransactionDT",
        target_col="isFraud",
        fold_name="train",
    )

    assert cached.seq.shape == (3, 2, 4)
    assert cached.mask.shape == (3, 2)
    assert cached.cur.shape == (3, 4)
    assert np.array_equal(cached.ids, fold["TransactionID"].to_numpy())
    assert np.array_equal(cached.y, fold["isFraud"].to_numpy())
    assert np.array_equal(cached.dt, fold["TransactionDT"].to_numpy())
    assert np.array_equal(cached.mask.sum(axis=1), np.array([0, 1, 2]))
    fold_dir = tmp_path / "train"
    assert np.array_equal(np.load(fold_dir / "ids.npy"), cached.ids)
    assert np.array_equal(np.load(fold_dir / "y.npy"), cached.y)
    assert np.array_equal(np.load(fold_dir / "dt.npy"), cached.dt)

    reloaded = load_cached_fold(tmp_path, "train")
    assert reloaded.seq.shape == cached.seq.shape
    assert np.array_equal(reloaded.ids, cached.ids)
    assert np.array_equal(reloaded.y, cached.y)
    assert np.array_equal(reloaded.dt, cached.dt)
    assert reloaded.meta["sequence_config"]["max_len"] == 2

    dataset = UnifiedDataset(tmp_path, "train")
    assert dataset[1]["id"] == 2
    assert dataset[1]["label"] == 1
    assert dataset[1]["dt"] == 20.0
