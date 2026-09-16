import tempfile
import unittest
from pathlib import Path

from stock.data.raw import Raw


class QuarantineTests(unittest.TestCase):
    def test_explicit_quarantine_keeps_named_values_and_original(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "x.csv"
            original = ",005930,,\n2026-07-31,100,999,\n2026-08-31,101,888,777\n"
            path.write_text(original)
            raw = Raw(temp, quarantine=True)
            frame = raw.frame(path.name, numeric=True)
            self.assertEqual(frame["A005930"].tolist(), [100, 101])
            self.assertEqual(raw.excluded["x.csv"]["columns"], 2)
            self.assertEqual(raw.excluded["x.csv"]["nonempty_cells"], 3)
            self.assertEqual(path.read_text(), original)
            with self.assertRaises(ValueError):
                Raw(temp).frame(path.name, numeric=True)

    def test_interior_missing_name_never_quarantined(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "x.csv"
            path.write_text(",,005930\n2026-07-31,777,100\n")
            with self.assertRaises(ValueError):
                Raw(temp, quarantine=True).frame(path.name, numeric=True)
