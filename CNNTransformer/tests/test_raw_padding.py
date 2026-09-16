import tempfile
import unittest
from pathlib import Path

from stock.data.raw import Raw


class PaddingTests(unittest.TestCase):
    def test_empty_trailing_columns_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prices.csv"
            path.write_text(",A000001,,\n2026-07-31,100,, \n2026-08-31,110,,\n")
            frame = Raw(temp).frame(path.name, numeric=True)
            self.assertEqual(list(frame.columns), ["A000001"])
            self.assertEqual(frame.iloc[-1, 0], 110)

    def test_unnamed_values_and_interior_columns_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prices.csv"
            for contents in (
                ",A000001,\n2026-07-31,100,7\n",
                ",,A000001\n2026-07-31,,100\n",
                ",A000001,A000001\n2026-07-31,100,100\n",
            ):
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    Raw(temp).frame(path.name, numeric=True)
