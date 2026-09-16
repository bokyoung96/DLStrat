"""Causal feature construction and corporate-action unit regression tests."""

import ast
import unittest

import numpy as np
import pandas as pd

from stock.data.features import Features
from stock.transformer.groups import FEATURE_ORDER


def fixture(rows=300):
    dates = pd.bdate_range("2020-01-01", periods=rows)
    t = np.arange(rows, dtype=float)
    close = pd.DataFrame(
        {"A": 100 + 0.1 * t + np.sin(t / 3), "B": 80 + 0.2 * t + np.cos(t / 7)},
        index=dates,
    )
    volume = pd.DataFrame({"A": 1000 + 10 * t, "B": 2000 + 20 * t}, index=dates)
    return (
        dict(
            close=close,
            open=close - 0.2,
            high=close + 1,
            low=close - 1,
            vol=volume,
            mcap=close * 1000000,
        ),
        close.copy(),
    )


def feature(frame, name):
    cols = [c for c in frame.columns if ast.literal_eval(c)[0] == name]
    result = frame[cols].copy()
    result.columns = [ast.literal_eval(c)[1] for c in cols]
    return result


class FeaturesTest(unittest.TestCase):
    def test_schema_and_selected_legacy_formulas(self):
        price, raw = fixture()
        out = Features().build(price, raw)
        names = tuple(dict.fromkeys(ast.literal_eval(c)[0] for c in out.columns))
        self.assertEqual(
            names,
            tuple(f for f in FEATURE_ORDER if not f.endswith(("_cs_rank", "_cs_z"))),
        )
        self.assertEqual(len(names), 40)
        self.assertEqual(out.index.name, "date")
        expected = {
            "ret5": price["close"].pct_change(5, fill_method=None),
            "ma20": price["close"].rolling(20).mean(),
            "vol20": price["close"].pct_change(fill_method=None).rolling(20).std(),
            "boll_up": price["close"].rolling(20).mean()
            + 2 * price["close"].rolling(20).std(),
            "high52": price["close"] / price["close"].rolling(252).max(),
            "amihud": price["close"].pct_change(fill_method=None).abs()
            / (raw * price["vol"]),
        }
        for name, values in expected.items():
            values.index.name = "date"
            pd.testing.assert_frame_equal(feature(out, name), values)

    def test_prefix_invariance_and_asset_chunks(self):
        price, raw = fixture()
        full = Features().build(price, raw)
        prefix = Features().build(
            {k: v.iloc[:275] for k, v in price.items()}, raw.iloc[:275]
        )
        pd.testing.assert_frame_equal(full.iloc[:275], prefix)
        chunk = Features().build({k: v[["B"]] for k, v in price.items()}, raw[["B"]])
        pd.testing.assert_frame_equal(full[chunk.columns], chunk)

    def test_split_adjustment_uses_raw_trading_value(self):
        price, raw = fixture()
        raw = raw * 50
        price["mcap"] = raw * 1000000
        out = Features().build(price, raw)
        turnover = price["vol"] / 1000000
        turnover.index.name = "date"
        pd.testing.assert_frame_equal(feature(out, "turnover"), turnover)
        expected = price["close"].pct_change(fill_method=None).abs() / (
            raw * price["vol"]
        )
        expected.index.name = "date"
        pd.testing.assert_frame_equal(feature(out, "amihud"), expected)
        pd.testing.assert_frame_equal(feature(out, "pimpact"), expected)

    def test_missing_history_and_bad_denominators_stay_missing(self):
        price, raw = fixture()
        price["close"].iloc[280, 0] = np.nan
        price["mcap"].iloc[285, 0] = 0
        price["vol"].iloc[286, 0] = 0
        out = Features().build(price, raw)
        breakout = feature(out, "breakout")
        self.assertTrue(breakout.iloc[:20].isna().all().all())
        self.assertTrue(breakout.iloc[280:300, 0].isna().all())
        self.assertTrue(np.isnan(feature(out, "turnover").iloc[285, 0]))
        self.assertTrue(np.isnan(feature(out, "amihud").iloc[286, 0]))
        self.assertFalse(np.isinf(out.to_numpy()).any())

    def test_alignment_errors_fail(self):
        price, raw = fixture()
        with self.assertRaises(ValueError):
            Features().build(price, raw.iloc[:-1])
        price["high"] = price["high"][["B", "A"]]
        with self.assertRaises(ValueError):
            Features().build(price, raw)


if __name__ == "__main__":
    unittest.main()
