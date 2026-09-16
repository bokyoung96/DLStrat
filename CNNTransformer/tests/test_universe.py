import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock.backtest.universe import Selection
from stock.core.path import Paths


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = Paths(Path(self.temp.name))
        self.dates = pd.bdate_range("2024-01-01", periods=3)
        self.scores = pd.DataFrame(0.7, index=self.dates, columns=["005930", "000660"])
        self.universe = pd.DataFrame(
            [[1, 0], [1, 1], [0, 1]], index=self.dates, columns=self.scores.columns
        )
        self.save("universe_k200.parquet", self.universe)

    def save(self, name, frame):
        frame.to_parquet(self.paths.data / name)

    def test_universe_option_controls_membership_filter(self):
        market = pd.DataFrame("KS", index=self.dates, columns=self.scores.columns)
        market.iloc[1, 1] = "KQ"
        self.save("market.parquet", market)
        pd.testing.assert_frame_equal(
            Selection(self.paths, "kospi").apply(self.scores),
            self.scores.where(market.eq("KS")),
        )
        pd.testing.assert_frame_equal(
            Selection(self.paths, "all").apply(self.scores), self.scores,
        )
        pd.testing.assert_frame_equal(
            Selection(self.paths, "kospi200").apply(self.scores),
            self.scores.where(self.universe.eq(1) & market.eq("KS")),
        )

    def test_kospi_requires_market_metadata(self):
        with self.assertRaisesRegex(ValueError, "market.parquet"):
            Selection(self.paths, "kospi").apply(self.scores)

    def test_optional_metadata_absent_preserves_daily_k200_selection(self):
        result = Selection(self.paths).apply(self.scores)
        pd.testing.assert_frame_equal(
            result, self.scores.where(self.universe.astype(bool))
        )

    def test_market_and_status_use_only_signal_day(self):
        market = pd.DataFrame("KS", index=self.dates, columns=self.scores.columns)
        market.iloc[1, 1] = "KQ"
        status = pd.DataFrame("정상", index=self.dates, columns=self.scores.columns)
        status.iloc[1, 0] = "거래정지"
        status.iloc[2, 1] = "거래정지"
        status.iloc[0, 1] = "unrecognized but not in K200"
        self.save("market.parquet", market)
        self.save("status.parquet", status)
        result = Selection(self.paths).apply(self.scores)
        self.assertEqual(result.iloc[0, 0], 0.7)
        self.assertEqual(int(result.notna().sum().sum()), 1)
        pd.testing.assert_frame_equal(
            self.scores,
            pd.DataFrame(0.7, index=self.dates, columns=self.scores.columns),
        )

    def test_missing_status_never_forward_or_backward_fills(self):
        status = pd.DataFrame(
            "정상", index=self.dates[[0, 2]], columns=self.scores.columns
        )
        self.save("status.parquet", status)
        with self.assertRaisesRegex(ValueError, "status.*2024-01-02"):
            Selection(self.paths).apply(self.scores)

    def test_unknown_status_fails_closed_without_decoding_guesses(self):
        for value in ("공매도금지", "NORMAL", "���", None):
            status = pd.DataFrame("정상", index=self.dates, columns=self.scores.columns)
            status.iloc[0, 0] = value
            self.save("status.parquet", status)
            with self.assertRaisesRegex(ValueError, "status.*005930"):
                Selection(self.paths).apply(self.scores)

    def test_missing_selected_market_fails_closed(self):
        market = pd.DataFrame("KS", index=self.dates, columns=self.scores.columns)
        market.iloc[0, 0] = None
        self.save("market.parquet", market)
        with self.assertRaisesRegex(ValueError, "market.*005930"):
            Selection(self.paths).apply(self.scores)

    def test_missing_or_invalid_membership_fails_closed(self):
        for value in (np.nan, "False", 2):
            membership = self.universe.astype(object)
            membership.iloc[0, 0] = value
            if value == "False":
                membership = membership.astype(str)
            self.save("universe_k200.parquet", membership)
            with self.assertRaisesRegex(ValueError, "universe.*005930"):
                Selection(self.paths).apply(self.scores)


if __name__ == "__main__":
    unittest.main()
