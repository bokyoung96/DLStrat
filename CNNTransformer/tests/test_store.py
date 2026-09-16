import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock.core.path import Paths
from stock.data.store import Snapshot
from stock.transformer.groups import FEATURE_ORDER


class StoreTests(unittest.TestCase):
    def source(self, root):
        root.mkdir()
        (root / "features").mkdir()
        dates = pd.date_range("2024-01-01", periods=2)
        pd.DataFrame(
            {
                (f, "A1"): [1.0, 2.0]
                for f in ["open", "high", "low", "close", "vol", "mcap"]
            },
            index=dates,
        ).to_parquet(root / "price.parquet")
        fields = set(FEATURE_ORDER) - {"ret1_cs_rank", "m1_cs_z", "vol20_cs_z"}
        pd.DataFrame({(f, "A1"): [1.0, 2.0] for f in fields}, index=dates).to_parquet(
            root / "features/features_price.parquet"
        )
        pd.DataFrame({"A1": [True, True]}, index=dates).to_parquet(
            root / "universe_k200.parquet"
        )
        pd.DataFrame({"A1": [50.0, 100.0]}, index=dates).to_csv(root / "raw_close.csv")
        return root

    def test_stage_manifest_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.source(root / "src")
            dest = root / "dest"
            store = Snapshot(Paths(dest))
            report = store.inspect(src)
            self.assertEqual(report["files"]["features"]["rows"], 2)
            self.assertEqual(store.stage(src), dest.resolve())
            first = (dest / "manifest.json").read_bytes()
            store.stage(src)
            self.assertEqual(first, (dest / "manifest.json").read_bytes())
            p = dest / "raw_close.csv"
            s = p.read_text()
            p.write_text(s.replace("50.0", "51.0"))
            with self.assertRaisesRegex(ValueError, "hash|differs"):
                store.stage(src)

    def test_existing_different_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.source(root / "src")
            dest = root / "dest"
            dest.mkdir()
            raw = dest / "raw_close.csv"
            raw.write_text("different")
            with self.assertRaisesRegex(ValueError, "differs"):
                Snapshot(Paths(dest)).stage(src)
            self.assertEqual(raw.read_text(), "different")
            self.assertFalse((dest / "price.parquet").exists())
            self.assertFalse((dest / "manifest.json").exists())

    def test_validation_precedes_writes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.source(root / "src")
            dest = root / "dest"
            uni = pd.read_parquet(src / "universe_k200.parquet").iloc[:1]
            uni.to_parquet(src / "universe_k200.parquet")
            with self.assertRaisesRegex(ValueError, "date"):
                Snapshot(Paths(dest)).stage(src)
            self.assertFalse(dest.exists())

    def test_grads_raw_resolution_and_missing_feature(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.source(root / "processed")
            (root / "raw").mkdir()
            (src / "raw_close.csv").rename(root / "raw/qw_c.csv")
            store = Snapshot(Paths(root / "dest"))
            self.assertEqual(store.inspect(src)["files"]["raw_close"]["rows"], 2)
            path = src / "features/features_price.parquet"
            df = pd.read_parquet(path)
            df.iloc[:, :-1].to_parquet(path)
            with self.assertRaisesRegex(ValueError, "features"):
                store.stage(src)


if __name__ == "__main__":
    unittest.main()
