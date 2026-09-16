import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock.data.raw import Raw


class RawTests(unittest.TestCase):
    def test_cp949_and_ticker_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "ban.csv").write_bytes(
                ",005930,A000660\n2024-01-01,정상,\n".encode("cp949")
            )
            frame = Raw(p).frame("ban.csv")
            self.assertEqual(frame.columns.tolist(), ["A005930", "A000660"])
            self.assertEqual(frame.iloc[0, 0], "정상")
            self.assertTrue(pd.isna(frame.iloc[0, 1]))

    def test_numeric_rejects_corruption_and_preserves_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            f = p / "x.csv"
            f.write_text(",005930\n2024-01-01,\n2024-01-02,1.5\n")
            frame = Raw(p).frame("x.csv", numeric=True)
            self.assertTrue(np.isnan(frame.iloc[0, 0]))
            self.assertEqual(frame.iloc[1, 0], 1.5)
            f.write_text(",005930\n2024-01-01,bad\n")
            with self.assertRaisesRegex(ValueError, "numeric"):
                Raw(p).frame("x.csv", numeric=True)

    def test_duplicate_dates_and_normalized_assets_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            f = p / "x.csv"
            f.write_text(",005930,A005930\n2024-01-01,1,2\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                Raw(p).frame("x.csv")
            f.write_text(",005930\n2024-01-01,1\n2024-01-01,2\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                Raw(p).frame("x.csv")

    def test_price_requires_exact_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            names = [
                "qw_adj_c",
                "qw_adj_o",
                "qw_adj_h",
                "qw_adj_l",
                "qw_v",
                "qw_mktcap",
                "qw_c",
            ]
            for name in names:
                (p / (name + ".csv")).write_text(
                    ",005930\n2024-01-01,1\n2024-01-02,2\n"
                )
            result = Raw(p).price()
            self.assertEqual(
                set(result), {"close", "open", "high", "low", "vol", "mcap"}
            )
            (p / "qw_c.csv").write_text(",005930\n2024-01-01,1\n")
            with self.assertRaisesRegex(ValueError, "align"):
                Raw(p).price()


if __name__ == "__main__":
    unittest.main()
