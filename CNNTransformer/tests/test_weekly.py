import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock.backtest.calendar import Calendar
from stock.backtest.conf import BacktestConfig
from stock.backtest.job import Job
from stock.backtest.run import Backtest
from stock.tests.support import score_info


class WeeklyTests(unittest.TestCase):
    def frames(self):
        dates = pd.bdate_range("2025-01-06", "2025-01-29").drop("2025-01-17")
        close = pd.DataFrame(
            {
                name: [100.0 + i + j for i in range(len(dates))]
                for j, name in enumerate("ABCDE")
            },
            index=dates,
        )
        return (close * 0 + list(range(5))) / 5, close

    def test_holiday_lag_and_terminal_partial_week(self):
        scores, close = self.frames()
        self.assertEqual(BacktestConfig(rebalance="week_end").rebalance, "week_end")
        result = Backtest().run(scores, close, rebalance="week_end", lag=1)
        self.assertEqual(
            list(result.index),
            list(pd.to_datetime(["2025-01-10", "2025-01-16", "2025-01-24"])),
        )
        self.assertEqual(
            list(result.entry_date),
            list(pd.to_datetime(["2025-01-13", "2025-01-20", "2025-01-27"])),
        )
        self.assertEqual(
            list(result.exit_date),
            list(pd.to_datetime(["2025-01-16", "2025-01-24", "2025-01-29"])),
        )
        self.assertAlmostEqual(
            result.Q1.iloc[0],
            close.loc["2025-01-16", "A"] / close.loc["2025-01-13", "A"] - 1,
        )

    def test_sparse_scores_and_missing_week_end(self):
        scores, close = self.frames()
        signals = pd.to_datetime(["2025-01-10", "2025-01-16", "2025-01-24"])
        result = Backtest().run(scores.loc[signals], close, rebalance="week_end", lag=0)
        self.assertEqual(list(result.entry_date), list(signals))
        with self.assertRaisesRegex(ValueError, "Missing week-end score"):
            Backtest().run(scores.drop("2025-01-16"), close, rebalance="week_end")

    def test_long_lag_replanning(self):
        _, close = self.frames()
        windows = Calendar.period_end(close.index, close.index, 4, "week_end")
        signals = pd.DatetimeIndex([s for s, _, _ in windows])
        self.assertEqual(
            Calendar.period_end(close.index, signals, 4, "week_end"), windows
        )

    def test_job_uses_only_week_end_metadata_and_bounds(self):
        scores, close = self.frames()
        signals = pd.to_datetime(["2025-01-16", "2025-01-24"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "input"
            data.mkdir()
            price = pd.concat({"close": close, "vol": close * 0 + 100}, axis=1)
            price.columns = price.columns.map(str)
            price.to_parquet(data / "price.parquet")
            scores.to_parquet(root / "scores.parquet")
            # Every metadata table deliberately omits ordinary trading dates.
            for filename, value in (
                ("universe_k200.parquet", True),
                ("market.parquet", "KS"),
                ("status.parquet", "정상"),
            ):
                pd.DataFrame(value, index=signals, columns=close.columns).to_parquet(
                    data / filename
                )
            score_info(root / "scores.parquet", scores, data)
            cfg = BacktestConfig(
                data="input",
                scores="scores.parquet",
                rebalance="week_end",
                start="2025-01-14",
                end="2025-01-28",
                lag=1,
                _base=root,
            )
            result = pd.read_csv(
                Job(cfg).run() / "returns.csv", index_col=0, parse_dates=True
            )
            self.assertEqual(result.index.tolist(), list(signals))
            self.assertEqual(result.entry_date.tolist(), ["2025-01-20", "2025-01-27"])
            self.assertEqual(result.exit_date.tolist(), ["2025-01-24", "2025-01-28"])
            self.assertAlmostEqual(
                result.Q1.iloc[-1],
                close.loc["2025-01-28", "A"] / close.loc["2025-01-27", "A"] - 1,
            )


if __name__ == "__main__":
    unittest.main()
