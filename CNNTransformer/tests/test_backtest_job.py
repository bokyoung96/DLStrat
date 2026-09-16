import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock.backtest.conf import BacktestConfig
from stock.backtest.job import Job
from stock.tests.support import score_info


class BacktestJobTests(unittest.TestCase):
    def fixture(self, root):
        data = root / "input"
        data.mkdir()
        dates = pd.bdate_range("2025-01-01", periods=30)
        assets = [f"A{i}" for i in range(5)]
        close = pd.DataFrame(
            np.arange(30)[:, None] + np.arange(5) + 100.0, index=dates, columns=assets
        )
        price = pd.concat({"close": close, "vol": close * 0 + 100}, axis=1)
        price.columns = price.columns.map(str)
        price.to_parquet(data / "price.parquet")
        close.astype(bool).to_parquet(data / "universe_k200.parquet")
        scores = close * 0 + np.arange(5) / 5
        scores.to_parquet(root / "scores.parquet")
        score_info(root / "scores.parquet", scores, data)
        return dates

    def test_date_bounds_apply_to_signals_and_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = self.fixture(root)
            cfg = BacktestConfig(
                data="input",
                out="out",
                scores="scores.parquet",
                start=str(dates[3].date()),
                end=str(dates[14].date()),
                rebalance="trading_days",
                step=4,
                lag=1,
                buy_bps=10,
                sell_bps=20,
                _base=root,
            )
            path = Job(cfg).run()
            result = pd.read_csv(path / "returns.csv", index_col=0, parse_dates=True)
            self.assertEqual(result.index.tolist(), [dates[3], dates[7]])
            self.assertTrue((pd.to_datetime(result.exit_date) <= dates[14]).all())
            self.assertAlmostEqual(result.Q1.iloc[0], 108 / 104 * 0.998 / 1.001 - 1)
            info = json.loads((path / "info.json").read_text())
            self.assertEqual(info["start"], str(dates[3].date()))
            with self.assertRaises(FileExistsError):
                Job(cfg).run()

    def test_no_complete_period_fails_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = self.fixture(root)
            cfg = BacktestConfig(
                data="input",
                scores="scores.parquet",
                start=str(dates[-2].date()),
                rebalance="trading_days",
                step=20,
                _base=root,
            )
            with self.assertRaisesRegex(ValueError, "complete|period|eligible"):
                Job(cfg).run()
            self.assertFalse((root / "out").exists())
