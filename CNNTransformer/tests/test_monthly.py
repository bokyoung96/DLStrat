import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock.backtest.conf import BacktestConfig
from stock.backtest.job import Job
from stock.backtest.run import Backtest
from stock.tests.support import score_info


class MonthlyTests(unittest.TestCase):
    def test_month_end_config_default_and_invalid_mode(self):
        self.assertEqual(BacktestConfig().rebalance, "month_end")
        for value in ("weekly", None, [], 20):
            with self.assertRaisesRegex(ValueError, "rebalance"):
                BacktestConfig(rebalance=value)

    def frames(self):
        dates = pd.bdate_range("2021-01-01", "2021-04-15")
        close = pd.DataFrame(
            np.arange(len(dates))[:, None] + np.arange(5) + 100.0,
            index=dates,
            columns=list("ABCDE"),
        )
        scores = close * 0 + np.arange(5) / 5
        return scores, close

    def test_default_monthly_signal_and_legacy_exit_with_lag(self):
        scores, close = self.frames()
        result = Backtest().run(scores, close, step=1, lag=1)
        self.assertEqual(
            result.index.tolist(),
            list(pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31"])),
        )
        self.assertEqual(
            result.entry_date.tolist(),
            list(pd.to_datetime(["2021-02-01", "2021-03-01", "2021-04-01"])),
        )
        self.assertEqual(
            result.exit_date.tolist(),
            list(pd.to_datetime(["2021-02-26", "2021-03-31", "2021-04-15"])),
        )
        self.assertAlmostEqual(
            result.Q1.iloc[0],
            close.loc["2021-02-26", "A"] / close.loc["2021-02-01", "A"] - 1,
        )
        pd.testing.assert_frame_equal(
            result, Backtest().run(scores, close, step=20, lag=1)
        )

    def test_lag_zero_and_sparse_scores(self):
        scores, close = self.frames()
        monthly = scores.loc[pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31"])]
        result = Backtest().run(monthly, close, lag=0)
        self.assertEqual(result.entry_date.tolist(), result.index.tolist())
        with self.assertRaisesRegex(ValueError, "score|signal"):
            Backtest().run(scores.drop(index="2021-02-26"), close)

    def test_job_uses_only_month_end_metadata_and_bounds(self):
        scores, close = self.frames()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "input"
            data.mkdir()
            price = pd.concat({"close": close, "vol": close * 0 + 100}, axis=1)
            price.columns = price.columns.map(str)
            price.to_parquet(data / "price.parquet")
            scores.to_parquet(root / "scores.parquet")
            # Metadata deliberately exists only on actual evaluation signal dates.
            pd.DataFrame(
                True,
                index=pd.to_datetime(["2021-02-26", "2021-03-31"]),
                columns=close.columns,
            ).to_parquet(data / "universe_k200.parquet")
            score_info(root / "scores.parquet", scores, data)
            cfg = BacktestConfig(
                data="input",
                scores="scores.parquet",
                start="2021-02-01",
                end="2021-04-10",
                _base=root,
            )
            result = pd.read_csv(
                Job(cfg).run() / "returns.csv", index_col=0, parse_dates=True
            )
            self.assertEqual(
                result.index.tolist(),
                list(pd.to_datetime(["2021-02-26", "2021-03-31"])),
            )
            self.assertEqual(result.exit_date.iloc[-1], "2021-04-09")
