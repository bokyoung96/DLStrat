import ast
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from stock.backtest.calendar import Calendar


class CalendarTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2025-01-01", "2025-04-15")

    def dates_for(self, windows):
        return [(s, self.dates[a], self.dates[b]) for s, a, b in windows]

    def test_month_end_and_final_partial(self):
        actual = self.dates_for(Calendar.month_end(self.dates, self.dates, 1))
        expected = [
            ("2025-01-31", "2025-02-03", "2025-02-28"),
            ("2025-02-28", "2025-03-03", "2025-03-31"),
            ("2025-03-31", "2025-04-01", "2025-04-15"),
        ]
        self.assertEqual(actual, [tuple(map(pd.Timestamp, row)) for row in expected])

    def test_holiday_uses_last_available_trading_day(self):
        self.dates = self.dates.drop(pd.Timestamp("2025-01-31"))
        actual = self.dates_for(Calendar.month_end(self.dates, self.dates, 0))
        self.assertEqual(actual[0][0], pd.Timestamp("2025-01-30"))
        self.assertEqual(actual[0][0], actual[0][1])

    def test_score_cutoff_does_not_create_midmonth_signal(self):
        scores = self.dates[self.dates <= "2025-03-15"]
        actual = Calendar.month_end(self.dates, scores, 1)
        self.assertEqual(
            [s for s, _, _ in actual],
            list(pd.to_datetime(["2025-01-31", "2025-02-28"])),
        )
        self.assertEqual(self.dates[actual[-1][2]], pd.Timestamp("2025-03-31"))

    def test_start_excludes_prior_anchor(self):
        scores = self.dates[self.dates >= "2025-02-15"]
        self.assertEqual(
            Calendar.month_end(self.dates, scores, 1)[0][0], pd.Timestamp("2025-02-28")
        )

    def test_missing_anchor_score_raises(self):
        scores = self.dates.drop(pd.Timestamp("2025-02-28"))
        with self.assertRaisesRegex(ValueError, "score.*2025-02-28"):
            Calendar.month_end(self.dates, scores, 1)

    def test_missing_ordinary_score_day_is_fine(self):
        scores = self.dates.drop(pd.Timestamp("2025-02-14"))
        self.assertEqual(
            Calendar.month_end(self.dates, scores, 1),
            Calendar.month_end(self.dates, self.dates, 1),
        )

    def test_long_lag_skips_invalid_windows(self):
        self.assertEqual(Calendar.month_end(self.dates, self.dates, 100), [])

    def test_replanning_skips_untradable_interior_month(self):
        dates = pd.bdate_range("2025-01-01", "2025-08-29")
        windows = Calendar.month_end(dates, dates, 21)
        signals = pd.DatetimeIndex([signal for signal, _, _ in windows])
        self.assertEqual(
            list(signals),
            list(pd.to_datetime(["2025-03-31", "2025-04-30", "2025-06-30"])),
        )
        self.assertEqual(Calendar.month_end(dates, signals, 21), windows)

    def test_empty_and_single_month(self):
        self.assertEqual(Calendar.month_end(self.dates[:0], self.dates[:0], 1), [])
        self.assertEqual(Calendar.month_end(self.dates, self.dates[:0], 1), [])
        self.assertEqual(Calendar.month_end(self.dates[:10], self.dates[:10], 1), [])

    def test_date_and_lag_validation(self):
        for bad in (
            self.dates[::-1],
            self.dates.insert(1, self.dates[0]),
            pd.DatetimeIndex([pd.NaT]),
            pd.Index([1, 2]),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Calendar.month_end(bad, self.dates, 1)
                with self.assertRaises(ValueError):
                    Calendar.month_end(self.dates, bad, 1)
        for lag in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                Calendar.month_end(self.dates, self.dates, lag)

    def test_original_planner_parity(self):
        source = Path(__file__).resolve().parents[2] / "backtest" / "engine.py"
        if not source.is_file():
            self.skipTest("Optional legacy backtest/engine.py is not bundled")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        classes = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name in {"RebalanceWindow", "RebalancePlanner"}
        ]
        namespace = {"pd": pd, "dataclass": dataclass, "Sequence": Sequence}
        exec(
            compile(ast.Module(body=classes, type_ignores=[]), str(source), "exec"),
            namespace,
        )
        for lag in (0, 1, 3):
            original = namespace["RebalancePlanner"](self.dates, "M", lag).windows()
            expected = [(w.signal_date, w.entry_date, w.exit_date) for w in original]
            self.assertEqual(
                self.dates_for(Calendar.month_end(self.dates, self.dates, lag)),
                expected,
            )


if __name__ == "__main__":
    unittest.main()
