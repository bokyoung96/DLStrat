import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stock.core.conf import Config
from stock.data.cache import Cache
from stock.run import main
from stock.train.run import Run
from stock.transformer.groups import FEATURE_ORDER


class RunTest(unittest.TestCase):
    def fixture(self, root):
        source = root / "input"
        (source / "features").mkdir(parents=True)
        dates = pd.date_range("2019-01-01", "2026-09-01", freq="MS")
        assets = [f"A{i:06}" for i in range(6)]
        prices, features = {}, {}
        for i, asset in enumerate(assets):
            close = (
                100
                + np.arange(len(dates)) * (0.2 + i * 0.01)
                + np.sin(np.arange(len(dates)))
            )
            for key, value in {
                "close": close,
                "open": close - 0.1,
                "high": close + 1,
                "low": close - 1,
                "vol": np.full(len(dates), 100.0),
                "mcap": close * 10000,
            }.items():
                prices[key, asset] = value
            for j, feature in enumerate(FEATURE_ORDER):
                if feature not in {"ret1_cs_rank", "m1_cs_z", "vol20_cs_z"}:
                    features[feature, asset] = (
                        0.1
                        + i * 0.02
                        + j * 0.01
                        + np.sin(np.arange(len(dates)) / 3) * 0.03
                    )
        pd.DataFrame(prices, index=dates).to_parquet(source / "price.parquet")
        pd.DataFrame(features, index=dates).to_parquet(
            source / "features/features_price.parquet"
        )
        pd.DataFrame(True, index=dates, columns=assets).to_parquet(
            source / "universe_k200.parquet"
        )
        pd.DataFrame({a: prices["close", a] for a in assets}, index=dates).to_csv(
            source / "raw_close.csv"
        )
        cfg = Config(
            data=str(source),
            out=str(root / "out"),
            lookback=5,
            horizon=2,
            cnn_window=5,
            epochs=1,
            layers=1,
            years=(2025,),
            batch=128,
            device="cpu",
        )
        path = root / "config.json"
        path.write_text(json.dumps(cfg.state()))
        (root / "backtest.json").write_text(
            json.dumps(
                {
                    "data": str(source),
                    "out": str(root / "out"),
                    "step": 2,
                    "rebalance": "trading_days",
                }
            )
        )
        return cfg, path

    def test_three_routes_and_relocation(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(tmp)
            cfg, config = self.fixture(root)
            transformer = Run(cfg)
            self.assertTrue(transformer.train()[0].exists())
            full = transformer.score(2025)
            with self.assertRaises(FileExistsError):
                transformer.score(2025)
            mfd = Run(replace(cfg, model="mfd")).score(2025)
            other = Run(replace(cfg, model="mfd", keep=1.0)).score(2025)
            self.assertNotEqual(mfd, other)
            latest = transformer.score(2025, latest=True)
            self.assertEqual(
                pd.read_parquet(latest).index.max(), pd.Timestamp("2026-09-01")
            )
            self.assertTrue(pd.read_parquet(mfd).notna().any().any())
            cnn_cfg = replace(cfg, model="cnn")
            Cache(cnn_cfg).build()
            cnn = Run(cnn_cfg)
            cnn.train()
            cnn_scores = cnn.score(2025)
            self.assertEqual(
                pd.read_parquet(cnn_scores).shape, pd.read_parquet(full).shape
            )
            for model, path in [
                ("cnn", cnn_scores),
                ("transformer", full),
                ("mfd", other),
            ]:
                self.assertEqual(
                    main(
                        [
                            "backtest",
                            "--config",
                            str(root / "backtest.json"),
                            "--model",
                            model,
                            "--scores",
                            str(path),
                        ]
                    ),
                    0,
                )
            with self.assertRaises(FileExistsError):
                main(
                    [
                        "backtest",
                        "--config",
                        str(root / "backtest.json"),
                        "--scores",
                        str(full),
                    ]
                )
            # Relocated source runs without the original repositories on sys.path.
            package = Path(__file__).resolve().parents[1]
            copy = root / "relocated" / "stock"
            shutil.copytree(
                package,
                copy,
                ignore=shutil.ignore_patterns(
                    "input", "out", "__pycache__", "*.egg-info", "build"
                ),
            )
            process = subprocess.run(
                [
                    sys.executable,
                    str(copy / "run.py"),
                    "inspect",
                    "--config",
                    str(config),
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn("2026-09-01", process.stdout)


if __name__ == "__main__":
    unittest.main()
