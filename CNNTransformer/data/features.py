"""Causal Grads price features, with consistent raw-price liquidity units."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..transformer.groups import FEATURE_ORDER


class Features:
    """Build forty base features for one asset chunk without file or global state.

    OHLC uses adjusted prices. Trading value uses unadjusted close times original
    volume; turnover divides that value by positive market capitalization.
    All windows include only the current and previous observations. Missing bars
    are never filled and breakout remains missing without its full prior window.
    """

    def build(
        self, price: Mapping[str, pd.DataFrame], raw_close: pd.DataFrame
    ) -> pd.DataFrame:
        required = ("close", "open", "high", "low", "vol", "mcap")
        absent = set(required) - price.keys()
        if absent:
            raise ValueError(f"Missing price fields: {sorted(absent)}")
        close = price["close"]
        if (
            not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans
            or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
        ):
            raise ValueError(
                "Price dates must be unique and chronological; assets must be unique."
            )
        if len(set(map(str, close.columns))) != len(close.columns):
            raise ValueError(
                "Asset names must remain unique when converted to strings."
            )
        for name, frame in [
            *((k, price[k]) for k in required),
            ("raw_close", raw_close),
        ]:
            if not frame.index.equals(close.index) or not frame.columns.equals(
                close.columns
            ):
                raise ValueError(
                    f"{name} must share the exact close dates and asset order."
                )

        # Infinities and invalid source units stay missing instead of influencing
        # a rolling statistic or becoming a seemingly valid zero-valued feature.
        c, o, h, low = (
            self._positive(price[k]) for k in ("close", "open", "high", "low")
        )
        vol = (
            price["vol"]
            .astype(float)
            .where(np.isfinite(price["vol"]) & (price["vol"] >= 0))
        )
        cap = self._positive(price["mcap"])
        raw = self._positive(raw_close)
        ret = c.pct_change(fill_method=None)
        ma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        volma = vol.rolling(20).mean()
        volstd = vol.rolling(20).std()
        ema12 = c.ewm(span=12, adjust=False).mean().where(c.notna())
        ema26 = c.ewm(span=26, adjust=False).mean().where(c.notna())
        macd = ema12 - ema26
        previous = c.shift(1)
        prior_high = c.rolling(20).max().shift(1)
        trading_value = raw * vol
        delta = c.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = gain / loss
        rsi = (100 - 100 / (1 + rs)).where(delta.notna())
        low14 = low.rolling(14).min()
        high14 = h.rolling(14).max()
        sto = self._divide(c - low14, high14 - low14)
        spread = self._divide(h - low, c)
        impact = self._divide(ret.abs(), trading_value)
        volume_z = self._divide(vol - volma, volstd)

        values = {
            "ret1": ret,
            "ret5": c.pct_change(5, fill_method=None),
            "ret10": c.pct_change(10, fill_method=None),
            "price_z": self._divide(c - c.rolling(252).mean(), c.rolling(252).std()),
            "dist_ma20": self._divide(c, ma20) - 1,
            "breakout": (c > prior_high)
            .astype(float)
            .where(c.notna() & prior_high.notna()),
            "m1": c.pct_change(21, fill_method=None),
            "m3": c.pct_change(63, fill_method=None),
            "m6": c.pct_change(126, fill_method=None),
            "m12": c.pct_change(252, fill_method=None),
            "ma5": c.rolling(5).mean(),
            "ma20": ma20,
            "ma60": c.rolling(60).mean(),
            "ma120": c.rolling(120).mean(),
            "macd": macd,
            "macds": macd.ewm(span=9, adjust=False).mean().where(macd.notna()),
            "vol5": ret.rolling(5).std(),
            "vol10": ret.rolling(10).std(),
            "vol20": ret.rolling(20).std(),
            "vol60": ret.rolling(60).std(),
            "vol120": ret.rolling(120).std(),
            "volz": volume_z,
            "volma20": volma,
            "volma_r": self._divide(vol, volma),
            "trange": np.maximum(
                h - low, np.maximum((h - previous).abs(), (low - previous).abs())
            ),
            "idv": self._divide(h - low, o),
            "volshock": volume_z,
            "turnover": self._divide(trading_value, cap),
            "amihud": impact,
            "sprd": spread,
            "pimpact": impact,
            "rsi14": rsi,
            "sto_k": sto,
            "sto_d": sto.rolling(3).mean(),
            "boll_up": ma20 + 2 * std20,
            "boll_low": ma20 - 2 * std20,
            "boll_w": self._divide((ma20 + 2 * std20) - (ma20 - 2 * std20), ma20),
            "high52": self._divide(c, c.rolling(252).max()),
            "low52": self._divide(c, c.rolling(252).min()),
            "hlr": spread,
        }
        # Physical tuple strings match the snapshot reader and avoid a pandas
        # MultiIndex metadata dependency in incrementally written parquet files.
        ordered = {name: values[name] for name in FEATURE_ORDER if name in values}
        result = pd.concat(ordered, axis=1).replace([np.inf, -np.inf], np.nan)
        result.columns = [
            str((str(name), str(asset))) for name, asset in result.columns
        ]
        result.index = result.index.rename("date")
        return result

    @staticmethod
    def _positive(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.astype(float).where(np.isfinite(frame) & (frame > 0))

    @staticmethod
    def _divide(numerator: pd.DataFrame, denominator: pd.DataFrame) -> pd.DataFrame:
        return numerator.divide(denominator).replace([np.inf, -np.inf], np.nan)
