import unittest

import numpy as np
import pandas as pd

from stock.backtest.ledger import Ledger
from stock.backtest.run import Backtest


class LedgerTests(unittest.TestCase):
    def fixture(self, lag=1, buy=10, sell=20):
        dates = pd.bdate_range("2026-01-01", periods=10)
        close = pd.DataFrame(
            np.array([100, 100, 50, 120, 125, 130, 140, 150, 160, 170])[:, None]
            * np.ones((1, 10)),
            index=dates,
            columns=list("ABCDEFGHIJ"),
        )
        scores = close * 0 + np.arange(10) / 10
        periods = Backtest().run(
            scores,
            close,
            rebalance="trading_days",
            step=3,
            lag=lag,
            buy_bps=buy,
            sell_bps=sell,
        )
        return dates, close, scores, periods

    def test_quantities_fees_and_daily_reconcile(self):
        dates, close, scores, periods = self.fixture()
        result = Ledger.build(periods, scores, close, buy_bps=10, sell_bps=20)
        daily, trades, holdings = (
            result[key] for key in ("daily", "trades", "holdings")
        )
        self.assertEqual(daily.index[0], dates[0])
        self.assertEqual(daily.Q1.iloc[0], 1_000_000)
        self.assertAlmostEqual(daily.Q1.loc[dates[2]], 500_000 / 1.001)
        self.assertAlmostEqual(holdings.quantity.iloc[0], 500_000 / 1.001 / 100)
        expected = 1_000_000 * (1 + periods.Q1).prod()
        self.assertAlmostEqual(daily.Q1.iloc[-1], expected)
        self.assertTrue(np.allclose(trades.notional, trades.price * trades.quantity))
        self.assertTrue(
            np.allclose(holdings.entry_value, holdings.quantity * holdings.entry_price)
        )
        self.assertTrue((trades.fee >= 0).all())

    def test_same_day_exit_before_entry(self):
        dates, close, scores, periods = self.fixture(lag=0)
        result = Ledger.build(periods, scores, close, buy_bps=10, sell_bps=20)
        events = result["trades"].query("date == @dates[3] and quintile == 'Q1'")
        self.assertEqual(events.side.tolist(), ["sell", "sell", "buy", "buy"])
        self.assertAlmostEqual(
            result["daily"].Q1.iloc[-1], 1_000_000 * (1 + periods.Q1).prod()
        )

    def test_cash_gap_and_missing_held_price(self):
        dates, close, scores, periods = self.fixture()
        periods = periods.iloc[[0, -1]].copy()
        periods.iloc[1, periods.columns.get_loc("entry_date")] = dates[6]
        for group in Ledger.groups:
            periods.iloc[1, periods.columns.get_loc(group)] = (
                150 / 140 * 0.998 / 1.001 - 1
            )
        result = Ledger.build(periods, scores, close, buy_bps=10, sell_bps=20)
        self.assertEqual(
            result["daily"].Q1.loc[dates[5]], result["daily"].Q1.loc[dates[4]]
        )
        close.loc[dates[2], "A"] = np.nan
        with self.assertRaisesRegex(ValueError, "held price"):
            Ledger.build(periods, scores, close)

    def test_overlap_and_return_mismatch_rejected(self):
        _, close, scores, periods = self.fixture()
        altered = periods.copy()
        altered.iloc[1, altered.columns.get_loc("entry_date")] = periods.exit_date.iloc[
            0
        ] - pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            Ledger.build(altered, scores, close)
        with self.assertRaisesRegex(ValueError, "reconcile"):
            Ledger.build(periods, scores, close)

    def test_zero_capital_stays_cash_without_zero_orders(self):
        _, close, scores, periods = self.fixture(buy=0, sell=0)
        close.loc[periods.exit_date.iloc[0], ["A", "B"]] = 0
        periods.iloc[0, periods.columns.get_loc("Q1")] = -1
        result = Ledger.build(periods, scores, close)
        self.assertEqual(result["daily"].Q1.iloc[-1], 0)
        self.assertTrue((result["trades"].quantity > 0).all())

    def test_shares_do_not_rebalance_inside_period(self):
        dates, close, scores, _ = self.fixture(buy=0, sell=0)
        close.loc[dates[2], "A"] = 200
        close.loc[dates[2], "B"] = 50
        close.loc[dates[3], "A"] = 200
        close.loc[dates[3], "B"] = 200
        periods = Backtest().run(scores, close, rebalance="trading_days", step=3, lag=1)
        result = Ledger.build(periods, scores, close)
        self.assertEqual(result["daily"].Q1.loc[dates[2]], 1_250_000)
        self.assertEqual(result["daily"].Q1.loc[dates[3]], 2_000_000)

    def test_july_score_can_liquidate_in_august_without_august_scores(self):
        dates = pd.bdate_range("2026-07-01", "2026-08-31")
        close = pd.DataFrame(100.0, index=dates, columns=list("ABCDE"))
        close.loc["2026-08-31"] = 110.0
        scores = pd.DataFrame(
            [[0.1, 0.2, 0.3, 0.4, 0.5]],
            index=pd.to_datetime(["2026-07-31"]),
            columns=close.columns,
        )
        periods = Backtest().run(scores, close)
        result = Ledger.build(periods, scores, close)
        self.assertEqual(result["daily"].index[-1], pd.Timestamp("2026-08-31"))
        self.assertEqual(result["daily"].Q5.iloc[-1], 1_100_000)
