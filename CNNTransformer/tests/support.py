"""Synthetic score manifests for integration fixtures."""

import json

from stock.core.path import Data
from stock.data.store import KINDS, _hash


def score_info(path, frame, data, model="transformer", window=60, horizon=20):
    mapping = {
        Data.PRICE: data / "price.parquet",
        Data.FEATURES: data / "features/features_price.parquet",
        Data.UNIVERSE: data / "universe_k200.parquet",
        Data.RAW_CLOSE: data / "raw_close.csv",
    }
    report = {
        "schema": 2,
        "model": model,
        "window": window,
        "horizon": horizon,
        "test_start": f"{frame.index.min().year}-01-01",
        "training_label_policy": "observed_outcomes",
        "checkpoint_hash": "a" * 64,
        "data_hashes": {
            kind.name: _hash(mapping[kind]) for kind in KINDS if mapping[kind].exists()
        },
    }
    path.with_name("info.json").write_text(json.dumps(report))
