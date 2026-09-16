"""Numeric regression coverage for MFD filtering and executable quintiles."""

import unittest

import numpy as np
import pandas as pd

from stock.backtest.run import Backtest
from stock.mfd.score import MFD


class MFDTests(unittest.TestCase):
    def test_legacy_formula_and_original_probability_filter(self):
        columns = list("abcde")
        arrays = [
            [0.1, 0.3, 0.7, 0.4, np.nan],
            [0.7, 0.1, 0.3, 0.4, np.nan],
            [0.4, 0.3, 0.1, 0.7, np.nan],
            [0.1, 0.7, 0.3, 0.4, np.nan],
        ]
        views = {
            key: pd.DataFrame([row], columns=columns)
            for key, row in zip(("full", "pm", "liq", "tech"), arrays)
        }
        result = MFD(keep=0.8).compute(views)
        ranks = np.array(
            [
                [0.25, 0.5, 1.0, 0.75],
                [1.0, 0.25, 0.5, 0.75],
                [0.75, 0.5, 0.25, 1.0],
                [0.25, 1.0, 0.5, 0.75],
            ],
            dtype=np.float32,
        )
        dispersion = ranks.std(axis=0, ddof=0)
        confidence = np.clip(1 - dispersion / 0.5, 0, 1)
        score = (ranks.mean(axis=0) - 0.5) * confidence + 0.5
        for key, expected in (
            ("dispersion", dispersion),
            ("confidence", confidence),
            ("score", score),
        ):
            np.testing.assert_allclose(result[key].iloc[0, :4], expected, atol=1e-7)
            self.assertTrue(np.isnan(result[key].iloc[0, 4]))
        np.testing.assert_allclose(
            result["final"].iloc[0].to_numpy(),
            [np.nan, 0.3, 0.7, 0.4, np.nan],
            equal_nan=True,
        )

    def test_ties_keep_legacy_average_ranks_independent_of_column_order(self):
        frame = pd.DataFrame([[0.1, 0.2, 0.3, np.nan]], columns=list("abcd"))
        views = {key: frame for key in ("full", "pm", "liq", "tech")}
        for keep, count in ((0, 0), (0.5, 0), (0.8, 3), (1, 3)):
            result = MFD(keep=keep).compute(views)["final"]
            self.assertEqual(int(result.notna().sum().sum()), count)
            reverse = MFD(keep=keep).compute(
                {key: value.iloc[:, ::-1] for key, value in views.items()}
            )
            pd.testing.assert_frame_equal(
                result, reverse["final"].reindex(columns=frame.columns)
            )

    def test_universe_masks_before_ranking_and_aligns_views(self):
        full = pd.DataFrame([[0.1, 0.5, 0.9]], columns=list("abc"))
        views = {key: full.iloc[:, ::-1] for key in ("pm", "liq", "tech")}
        views["full"] = full
        mask = pd.DataFrame([[1, 0]], columns=list("ab"))
        result = MFD(keep=1).compute(views, mask)
        self.assertEqual(result["score"].loc[0, "a"], 1)
        self.assertEqual(result["final"].loc[0, "a"], 0.1)
        self.assertTrue(result["final"].loc[0, ["b", "c"]].isna().all())

    def test_validation(self):
        for value in (-0.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                MFD(keep=value)
        with self.assertRaises(ValueError):
            MFD(metric="unknown")
        with self.assertRaises(ValueError):
            MFD().compute({})


class BacktestTests(unittest.TestCase):
    def prices(self, count=5, periods=7):
        dates = pd.bdate_range("2024-01-01", periods=periods)
        columns = [f"{i:06}" for i in range(count)]
        returns = (np.arange(count) + 1) / 100
        close = pd.DataFrame(
            100 * (1 + returns)[None, :] ** np.arange(periods)[:, None],
            index=dates,
            columns=columns,
        )
        scores = pd.DataFrame(1.0, index=dates, columns=columns)
        return scores, close, returns

    def test_legacy_quantiles_for_five_six_ten_stocks(self):
        for count, members in (
            (5, [[0], [1], [2], [3], [4]]),
            (6, [[0], [1], [2], [3], [4, 5]]),
            (10, [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
        ):
            scores, close, returns = self.prices(count)
            result = Backtest().run(
                scores.iloc[:, ::-1], close, rebalance="trading_days", step=1
            )
            expected = [returns[indices].mean() for indices in members]
            np.testing.assert_allclose(
                result.iloc[0][[f"Q{i}" for i in range(1, 6)]].astype(float), expected
            )

    def test_signal_lag_nonoverlap_and_costs(self):
        scores, close, returns = self.prices()
        close.iloc[0] = (
            1  # An unavailable signal-day entry would inflate returns enormously.
        )
        result = Backtest().run(
            scores,
            close,
            rebalance="trading_days",
            step=2,
            lag=1,
            buy_bps=10,
            sell_bps=20,
        )
        self.assertEqual(result.index.tolist(), [scores.index[0], scores.index[2]])
        self.assertEqual(
            result["entry_date"].tolist(), [scores.index[1], scores.index[3]]
        )
        self.assertEqual(
            result["exit_date"].tolist(), [scores.index[3], scores.index[5]]
        )
        expected = (1 + returns) ** 2 * 0.998 / 1.001 - 1
        np.testing.assert_allclose(
            result.iloc[0][[f"Q{i}" for i in range(1, 6)]].astype(float), expected
        )

    def test_missing_held_prices_fail_without_survivor_reweighting(self):
        scores, close, _ = self.prices()
        for position in (1, 2):
            broken = close.copy()
            broken.iloc[position, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "price"):
                Backtest().run(scores, broken, rebalance="trading_days", step=1)
        with self.assertRaisesRegex(ValueError, "price"):
            Backtest().run(
                scores,
                close.drop(columns=close.columns[0]),
                rebalance="trading_days",
                step=1,
            )

    def test_fewer_than_five_skips_and_nan_scores_are_ineligible(self):
        scores, close, _ = self.prices()
        scores.iloc[:, 0] = np.nan
        self.assertTrue(
            Backtest().run(scores, close, rebalance="trading_days", step=1).empty
        )

    def test_zero_exit_keeps_total_loss_in_the_portfolio(self):
        scores, close, _ = self.prices()
        close.iloc[2, 0] = 0
        result = Backtest().run(
            scores.iloc[:1], close, rebalance="trading_days", step=1
        )
        self.assertEqual(result.iloc[0]["Q1"], -1.0)

    def test_untradable_entry_or_exit_fails_without_removing_loser(self):
        scores, close, _ = self.prices(count=10)
        close.iloc[2, 0] = 0  # This Q1 holding loses all its value.
        volume = pd.DataFrame(100.0, index=close.index, columns=close.columns)
        valid = Backtest().run(
            scores.iloc[:1], close, rebalance="trading_days", step=1, volume=volume
        )
        self.assertAlmostEqual(valid.iloc[0]["Q1"], (-1 + 0.02) / 2)
        for position in (1, 2):
            for bad in (0, -1, np.nan, np.inf):
                broken = volume.copy()
                broken.iloc[position, 0] = bad
                with self.assertRaisesRegex(ValueError, "volume"):
                    Backtest().run(
                        scores.iloc[:1],
                        close,
                        rebalance="trading_days",
                        step=1,
                        volume=broken,
                    )
        with self.assertRaisesRegex(ValueError, "volume"):
            Backtest().run(
                scores.iloc[:1],
                close,
                rebalance="trading_days",
                step=1,
                volume=volume.drop(columns=close.columns[0]),
            )
        with self.assertRaisesRegex(ValueError, "volume"):
            Backtest().run(
                scores.iloc[:1],
                close,
                rebalance="trading_days",
                step=1,
                volume=volume.drop(index=close.index[2]),
            )

    def test_sparse_signals_use_market_days_for_nonoverlap(self):
        scores, close, _ = self.prices(periods=12)
        scores = scores.iloc[[0, 1, 4, 5, 8]]
        result = Backtest().run(scores, close, rebalance="trading_days", step=3, lag=1)
        self.assertEqual(result.index.tolist(), [scores.index[0], scores.index[2]])


if __name__ == "__main__":
    unittest.main()
