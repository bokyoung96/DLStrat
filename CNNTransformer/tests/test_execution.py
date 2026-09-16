import unittest

import numpy as np
import pandas as pd

from stock.backtest.execution import Execution
from stock.backtest.ledger import Ledger
from stock.backtest.run import Backtest


class ExecutionTests(unittest.TestCase):
    def fixture(self, periods=8, count=10):
        dates = pd.bdate_range("2026-01-01", periods=periods)
        columns = [f"A{i}" for i in range(count)]
        close = pd.DataFrame(
            100.0 + np.arange(periods)[:, None] + np.arange(count)[None, :],
            index=dates,
            columns=columns,
        )
        volume = pd.DataFrame(100.0, index=dates, columns=columns)
        scores = pd.DataFrame(
            np.tile(np.arange(count), (periods, 1)) / count,
            index=dates,
            columns=columns,
        )
        return dates, close, volume, scores

    def run_actual(self, scores, close, volume, **kwargs):
        return Execution().run(
            scores,
            close,
            volume,
            rebalance="trading_days",
            step=kwargs.pop("step", 2),
            lag=kwargs.pop("lag", 1),
            **kwargs,
        )

    def test_normal_case_matches_strict_periods_and_ledger(self):
        dates, close, volume, scores = self.fixture()
        kwargs = dict(buy_bps=10, sell_bps=20)
        periods = Backtest().run(
            scores,
            close,
            rebalance="trading_days",
            step=2,
            lag=1,
            volume=volume,
            **kwargs,
        )
        strict = Ledger.build(periods, scores, close, **kwargs)
        actual = self.run_actual(scores, close, volume, **kwargs)
        pd.testing.assert_frame_equal(actual["returns"], periods)
        pd.testing.assert_frame_equal(actual["daily"], strict["daily"])
        self.assertTrue(actual["open_positions"].empty)

    def test_exit_suspension_sells_when_tradable_again(self):
        dates, close, volume, scores = self.fixture(periods=7, count=5)
        volume.loc[dates[3], "A0"] = 0
        close.loc[dates[4], "A0"] = 120
        result = self.run_actual(scores, close, volume, step=2, lag=1)
        sells = result["trades"].query("asset == 'A0' and side == 'sell'")
        self.assertEqual(sells.date.tolist(), [dates[4]])
        self.assertIn("exit_deferred", result["events"].event.tolist())
        self.assertTrue(result["open_positions"].empty)
        self.assertGreater(result["daily"].loc[dates[3], "Q1"], 0)

    def test_locked_holding_cash_is_not_reused_for_new_entries(self):
        dates, close, volume, scores = self.fixture(periods=8, count=10)
        volume.loc[dates[3]:, "A0"] = 0
        result = self.run_actual(scores, close, volume, step=2, lag=1)
        a1_buys = result["trades"].query("date == @dates[3] and asset == 'A1' and side == 'buy'")
        self.assertEqual(a1_buys.shape[0], 1)
        expected = (500_000 / close.loc[dates[1], "A1"]) * close.loc[dates[3], "A1"] / 2
        self.assertAlmostEqual(a1_buys.notional.iloc[0], expected)
        self.assertIn("A0", result["open_positions"].asset.tolist())
        self.assertIn("entry_already_held", result["events"].event.tolist())

    def test_untradable_entry_keeps_slot_as_cash(self):
        dates, close, volume, scores = self.fixture(periods=7, count=10)
        volume.loc[dates[1], "A0"] = 0
        result = self.run_actual(scores, close, volume, step=2, lag=1)
        q1_buys = result["trades"].query("date == @dates[1] and quintile == 'Q1' and side == 'buy'")
        self.assertEqual(q1_buys.asset.tolist(), ["A1"])
        self.assertAlmostEqual(q1_buys.notional.iloc[0], 500_000.0)
        self.assertIn("entry_skipped", result["events"].event.tolist())

    def test_missing_held_price_carries_last_mark_and_flags_stale(self):
        dates, close, volume, scores = self.fixture(periods=7, count=5)
        close.loc[dates[2], "A0"] = np.nan
        result = self.run_actual(scores, close, volume, step=4, lag=1)
        events = result["events"].query("event == 'valuation_stale' and asset == 'A0'")
        self.assertFalse(events.empty)
        self.assertAlmostEqual(result["daily"].loc[dates[2], "Q1"], 1_000_000.0)

    def test_no_terminal_liquidation_of_untradable_open_position(self):
        dates, close, volume, scores = self.fixture(periods=5, count=5)
        volume.loc[dates[3]:, "A0"] = 0
        result = self.run_actual(scores, close, volume, step=2, lag=1)
        self.assertIn("A0", result["open_positions"].asset.tolist())
        self.assertIn("terminal_unresolved", result["events"].event.tolist())
        sells = result["trades"].query("asset == 'A0' and side == 'sell'")
        self.assertTrue(sells.empty)


if __name__ == "__main__":
    unittest.main()
