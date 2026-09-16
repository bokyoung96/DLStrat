import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock.data.update import Refresh


class RefreshTests(unittest.TestCase):
    def source(self, root):
        root.mkdir()
        dates = pd.bdate_range("2023-01-02", periods=270)
        frame = pd.DataFrame({"A005930": range(10, 280)}, index=dates)
        for name in [
            "qw_adj_c",
            "qw_adj_o",
            "qw_adj_h",
            "qw_adj_l",
            "qw_c",
            "qw_v",
            "qw_mktcap",
        ]:
            frame.to_csv(root / (name + ".csv"))
        (frame * 0 + 1).to_csv(root / "qw_k200_yn.csv")
        pd.DataFrame("KS", index=dates, columns=frame.columns).to_csv(
            root / "qw_mkt_typ.csv"
        )
        pd.DataFrame("G45", index=dates[:-2], columns=frame.columns).to_csv(
            root / "qw_wics_sec_big.csv"
        )
        return root

    def test_refresh_reuse_and_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.source(root / "raw")
            job = Refresh(source)
            target = job.build(root / "input")
            self.assertEqual(target, job.build(root / "input"))
            report = json.loads((target / "manifest.json").read_text())
            self.assertTrue(report["warnings"])
            self.assertEqual(len(pd.read_parquet(target / "sector.parquet")), 268)
            features = pd.read_parquet(target / "features/features_price.parquet")
            self.assertEqual(features.shape, (270, 40))
            (target / "market.parquet").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "hash"):
                job.build(root / "input")

    def test_failure_does_not_publish(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.source(root / "raw")
            pd.DataFrame({"A005930": [2]}, index=["2023-01-02"]).to_csv(
                source / "qw_k200_yn.csv"
            )
            with self.assertRaises(ValueError):
                Refresh(source).build(root / "input")
            self.assertFalse(list((root / "input").glob("qw-*")))

    def test_manifest_cannot_omit_auxiliary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job = Refresh(self.source(root / "raw"))
            target = job.build(root / "input")
            path = target / "manifest.json"
            report = json.loads(path.read_text())
            del report["files"]["market"]
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "manifest"):
                job.build(root / "input")

    def test_source_quality_is_reported_without_fabricating_prices(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.source(root / "raw")
            cap = pd.read_csv(source / "qw_mktcap.csv", index_col=0)
            cap.iloc[-1, 0] = -1
            cap.to_csv(source / "qw_mktcap.csv")
            high = pd.read_csv(source / "qw_adj_h.csv", index_col=0)
            high.iloc[-1, 0] = 1
            high.to_csv(source / "qw_adj_h.csv")
            target = Refresh(source).build(root / "input")
            report = json.loads((target / "manifest.json").read_text())
            self.assertEqual(report["quality"]["inconsistent_ohlc"], 1)
            self.assertEqual(report["quality"]["negative_market_cap"], 1)
            features = pd.read_parquet(target / "features/features_price.parquet")
            self.assertTrue(pd.isna(features["('turnover', 'A005930')"].iloc[-1]))

    def test_active_data_reused_without_rebuilding_old(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job = Refresh(self.source(root / "raw"))
            first = job.build(root / "old")
            current = root / "data"
            first.rename(current)
            self.assertEqual(job.build(root / "old", current=current), current.resolve())
            self.assertFalse(list((root / "old").iterdir()))

    def test_benchmark_workbook_precedes_stale_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.source(root / "raw")
            (source / "qw_BM.xlsx").write_bytes(b"workbook identity")
            (source / "qw_BM.parquet").write_bytes(b"stale derived file")
            inputs = Refresh(source)._inputs()
            self.assertIn("qw_BM.xlsx", inputs)
            self.assertNotIn("qw_BM.parquet", inputs)
