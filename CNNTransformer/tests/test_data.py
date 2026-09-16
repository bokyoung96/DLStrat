import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock.core.path import Data
from stock.data.panel import Panel, Scaler
from stock.data.read import Market
from stock.transformer.groups import FEATURE_ORDER


class Root:
    def __init__(self, root):
        self.data = root

    def file(self, kind):
        return self.data / kind.value


class DataTests(unittest.TestCase):
    def snapshot(self, root):
        dates = pd.date_range("2024-01-01", periods=2)
        (root / "features").mkdir()
        fields = {
            f
            for f in FEATURE_ORDER
            if f not in {"ret1_cs_rank", "m1_cs_z", "vol20_cs_z"}
        }
        data = {(f, "A1"): [1.0, 2.0] for f in fields}
        data[("volshock", "A1")] = [-0.75, 0.5]
        pd.DataFrame(data, index=dates).to_parquet(
            root / "features/features_price.parquet"
        )
        pd.DataFrame(
            {
                ("close", "A1"): [10.0, 11.0],
                ("vol", "A1"): [2.0, 2.0],
                ("mcap", "A1"): [1000.0, 1000.0],
            },
            index=dates,
        ).to_parquet(root / "price.parquet")
        pd.DataFrame({"A1": [500.0, 550.0]}, index=dates).to_csv(root / "raw_close.csv")
        uni = pd.DataFrame({"A1": [True, True]}, index=dates)
        uni.to_parquet(root / "universe_k200.parquet")
        return uni

    def test_missing_values_are_not_imputed_before_fit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.snapshot(root)
            path = root / "features/features_price.parquet"
            frame = pd.read_parquet(path)
            frame[("ret1", "A1")] = [np.nan, 4.0]
            frame.to_parquet(path)
            panel = Market(Root(root)).panel()
            j = FEATURE_ORDER.index("ret1")
            self.assertTrue(np.isnan(panel.values[0, 0, j]))
            self.assertFalse(panel.valid[0, 0])
            scaler = Scaler.fit(panel, np.array([True, True]))
            self.assertEqual(scaler.mean[0, j], 4.0)
            self.assertTrue(np.isfinite(scaler.transform(panel).values).all())

    def test_traded_value_uses_unadjusted_close(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.snapshot(root)
            panel = Market(Root(root)).panel()
            turnover = np.expm1(panel.values[1, 0, FEATURE_ORDER.index("turnover")])
            impact = np.expm1(panel.values[1, 0, FEATURE_ORDER.index("amihud")])
            self.assertAlmostEqual(turnover, 1.1, places=6)
            self.assertAlmostEqual(turnover / (11 * 2 / 1000), 50, places=4)
            self.assertAlmostEqual(impact, (11 / 10 - 1) / (550 * 2), places=9)
            self.assertAlmostEqual(((11 / 10 - 1) / (11 * 2)) / impact, 50, places=4)
            np.testing.assert_array_equal(
                panel.values[:, :, FEATURE_ORDER.index("amihud")],
                panel.values[:, :, FEATURE_ORDER.index("pimpact")],
            )

    def test_raw_csv_selection_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "raw_close.csv"
            path.write_text(",A1,A2\n2024-01-02,20,200\n2024-01-01,10,100\n")
            got = Market(Root(root)).frame(Data.RAW_CLOSE, assets=["A2"])
            self.assertEqual(got.columns.tolist(), ["A2"])
            self.assertEqual(got["A2"].tolist(), [100, 200])
            path.write_text(",A1,A1\n2024-01-01,10,20\n")
            with self.assertRaisesRegex(ValueError, "duplicate assets"):
                Market(Root(root)).frame(Data.RAW_CLOSE)
            path.write_text(",A1\n2024-01-01,10\n2024-01-01,20\n")
            with self.assertRaisesRegex(ValueError, "duplicate dates"):
                Market(Root(root)).frame(Data.RAW_CLOSE)

    def test_raw_dates_and_assets_are_required(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.snapshot(root)
            raw = pd.read_csv(root / "raw_close.csv", index_col=0)
            raw.iloc[:1].to_csv(root / "raw_close.csv")
            with self.assertRaisesRegex(ValueError, "Raw close.*dates"):
                Market(Root(root)).panel()
            raw.rename(columns={"A1": "OTHER"}).to_csv(root / "raw_close.csv")
            with self.assertRaisesRegex(ValueError, "missing assets"):
                Market(Root(root)).panel()

    def test_signed_volume_shock_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.snapshot(root)
            panel = Market(Root(root)).panel()
            np.testing.assert_allclose(
                panel.values[:, 0, FEATURE_ORDER.index("volshock")], [-0.75, 0.5]
            )

    def test_universe_requires_each_feature_date_but_allows_future_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            uni = self.snapshot(root)
            uni.iloc[:1].to_parquet(root / "universe_k200.parquet")
            with self.assertRaisesRegex(ValueError, "Universe.*dates"):
                Market(Root(root)).panel()
            uni.loc[pd.Timestamp("2024-01-03")] = False
            uni.to_parquet(root / "universe_k200.parquet")
            panel = Market(Root(root)).panel()
            self.assertEqual(len(panel.dates), 2)
            self.assertTrue(panel.universe.all())

    def test_kospi_universe_comes_from_market_code(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.snapshot(root)
            dates = pd.date_range("2024-01-01", periods=2)
            pd.DataFrame({"A1": ["KS", "KQ"], "A2": ["EX", "KS"]}, index=dates).to_parquet(
                root / "market.parquet"
            )
            universe = Market(Root(root)).universe("kospi")
            expected = pd.DataFrame(
                {"A1": [True, False], "A2": [False, True]}, index=dates
            )
            expected.index.name = "date"
            pd.testing.assert_frame_equal(universe, expected, check_freq=False)
            pd.DataFrame({"A1": ["KQ", "KQ"]}, index=dates).to_parquet(
                root / "market.parquet"
            )
            with self.assertRaisesRegex(ValueError, "KS"):
                Market(Root(root)).universe("kospi")

    def test_tuple_columns_and_volume_alias(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            frame = pd.DataFrame(
                {"('vol', 'A2')": [2.0, 1.0], "('close', 'A2')": [4.0, 3.0]},
                index=pd.to_datetime(["2024-01-02", "2024-01-01"]),
            )
            frame.to_parquet(p / "price.parquet")
            got = Market(Root(p)).frame(Data.PRICE, "volume")
            self.assertEqual(got.columns.tolist(), ["A2"])
            self.assertEqual(got["A2"].tolist(), [1.0, 2.0])

    def test_train_only_scale_and_state(self):
        x = np.zeros((3, 1, len(FEATURE_ORDER)), dtype=np.float32)
        j = FEATURE_ORDER.index("ret1")
        k = FEATURE_ORDER.index("rsi14")
        x[:, 0, j] = [1, 3, 1000]
        x[:, 0, k] = [20, 40, 80]
        panel = Panel(
            pd.date_range("2024-01-01", periods=3),
            np.array(["A1"]),
            x,
            np.ones((3, 1), bool),
            np.ones((3, 1), bool),
        )
        scaler = Scaler.fit(panel, np.array([True, True, False]))
        got = scaler.transform(panel)
        np.testing.assert_allclose(got.values[:, 0, j], [-1, 1, 998])
        np.testing.assert_allclose(got.values[:, 0, k], [20, 40, 80])
        np.testing.assert_array_equal(
            Scaler.from_state(scaler.state()).transform(panel).values, got.values
        )
        np.testing.assert_array_equal(panel.values, x)

    def test_panel_derived_features_and_missing_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "features").mkdir()
            dates = pd.date_range("2024-01-01", periods=2)
            derived = {"ret1_cs_rank", "m1_cs_z", "vol20_cs_z"}
            data = {
                (f, a): [v, v]
                for f in FEATURE_ORDER
                if f not in derived
                for a, v in [("A1", 1.0), ("A2", 3.0), ("A3", 100.0)]
            }
            df = pd.DataFrame(data, index=dates)
            df.to_parquet(p / "features/features_price.parquet")
            price = {
                (f, a): [v, v]
                for f, v in [("close", 10.0), ("vol", 1.0), ("mcap", 10.0)]
                for a in ["A1", "A2", "A3"]
            }
            pd.DataFrame(price, index=dates).to_parquet(p / "price.parquet")
            pd.DataFrame(
                {
                    a: [v * 10, v * 10]
                    for a, v in [("A1", 1.0), ("A2", 3.0), ("A3", 100.0)]
                },
                index=dates,
            ).to_csv(p / "raw_close.csv")
            pd.DataFrame(
                {"A1": [True, True], "A2": [True, True], "A3": [False, True]},
                index=dates,
            ).to_parquet(p / "universe_k200.parquet")
            panel = Market(Root(p)).panel()
            np.testing.assert_allclose(
                panel.values[0, :, FEATURE_ORDER.index("ret1_cs_rank")],
                [0.5, 1, np.nan],
            )
            np.testing.assert_allclose(
                panel.values[0, :, FEATURE_ORDER.index("m1_cs_z")], [-1, 1, 0]
            )
            np.testing.assert_allclose(
                panel.values[0, :, FEATURE_ORDER.index("turnover")],
                np.log1p([1, 3, 100]),
                rtol=1e-6,
            )
            self.assertFalse(panel.universe[0, 2])
            uni = pd.read_parquet(p / "universe_k200.parquet")
            bad = uni.astype(int)
            bad.iloc[0, 0] = 2
            bad.to_parquet(p / "universe_k200.parquet")
            with self.assertRaisesRegex(ValueError, "Universe"):
                Market(Root(p)).panel()
            uni.to_parquet(p / "universe_k200.parquet")
            pd.DataFrame(
                {("close", "A1"): [10.0, 11.0]}, index=dates + pd.Timedelta(days=1)
            ).to_parquet(p / "price.parquet")
            with self.assertRaisesRegex(ValueError, "identical dates"):
                Market(Root(p)).panel()
            (p / "price.parquet").unlink()
            with self.assertRaises(FileNotFoundError):
                Market(Root(p)).frame(Data.PRICE, "close")


if __name__ == "__main__":
    unittest.main()
