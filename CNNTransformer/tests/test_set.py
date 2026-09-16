import unittest

import numpy as np
import pandas as pd


class WindowTest(unittest.TestCase):
    def test_unknown_labels_counted_but_zero_price_loss_retained(self):
        from stock.data.set import Index

        close, universe = self.data()
        close.iloc[7, 0] = np.nan
        close.iloc[8, 0] = 0
        idx = Index.make(close, universe, np.ones(close.shape, bool), 3, 2)
        self.assertEqual(idx.missing_labels, 1)
        row = list(idx.ends).index(6)
        self.assertEqual(idx.labels[row], 0)

    def data(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        close = pd.DataFrame(
            {"A": np.arange(10) + 10.0, "B": np.arange(10) + 20.0}, index=dates
        )
        universe = pd.DataFrame(False, index=dates, columns=close.columns)
        universe.loc[dates[4] :, "A"] = True
        return close, universe

    def test_universe_is_at_signal_end_and_label_uses_same_day(self):
        from stock.data.set import Index

        close, universe = self.data()
        idx = Index.make(close, universe, np.ones(close.shape, bool), 3, 2)
        self.assertEqual(idx.ends[0], 4)
        self.assertEqual(idx.cols[0], 0)
        self.assertEqual(idx.labels[0], 1)
        self.assertEqual(idx.ends[-1], 7)

    def test_inference_includes_latest_day_without_future_price(self):
        from stock.data.set import Index

        close, universe = self.data()
        close.iloc[-1, 1] = np.nan
        idx = Index.make(
            close, universe, np.ones(close.shape, bool), 3, 2, labeled=False
        )
        self.assertEqual(idx.ends[-1], 9)
        self.assertEqual(idx.labels[-1], -1)

    def test_missing_window_is_excluded_and_not_forward_filled(self):
        from stock.data.set import Index

        close, universe = self.data()
        valid = np.ones(close.shape, bool)
        valid[4, 0] = False
        idx = Index.make(close, universe, valid, 3, 2)
        self.assertEqual(idx.ends.tolist(), [7])


if __name__ == "__main__":
    unittest.main()
