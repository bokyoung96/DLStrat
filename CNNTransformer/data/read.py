"""Read the configured Grads snapshot without fallback or source mutation."""

import ast
import csv

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..core.path import Data
from ..transformer.groups import FEATURE_ORDER
from .panel import DERIVED, LOG, Panel


def _column(value):
    if isinstance(value, tuple):
        return value
    if isinstance(value, str) and value.startswith("("):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, tuple):
                return parsed
        except (SyntaxError, ValueError):
            pass
    return str(value)


class Market:
    def __init__(self, paths):
        self.paths = paths

    def universe(self, name="kospi200"):
        if name == "kospi200":
            universe = self.frame(Data.UNIVERSE)
            observed = universe.to_numpy().ravel()
            if not np.isin(observed[~pd.isna(observed)], [0, 1, False, True]).all():
                raise ValueError(
                    "Universe must contain only booleans, 0/1, or missing values."
                )
            return universe.fillna(False).astype(bool)
        if name == "kospi":
            market = self.frame(Data.MARKET)
            result = market.eq("KS").fillna(False).astype(bool)
            if not result.to_numpy(dtype=bool).any():
                raise ValueError("KOSPI training universe requires MARKET code KS")
            return result
        raise ValueError("universe must be kospi200 or kospi")

    def frame(self, kind: Data, field=None, assets=None):
        path = self.paths.file(kind)
        if kind is Data.RAW_CLOSE:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream))
            if len(header) != len(set(header)):
                raise ValueError(f"{path}: duplicate assets")
            if assets is not None:
                missing = set(assets) - set(header[1:])
                if missing:
                    raise ValueError(f"{path}: missing assets {sorted(missing)}")
            wanted = (
                None
                if assets is None
                else [0] + [i for i, c in enumerate(header) if i and c in assets]
            )
            df = pd.read_csv(path, index_col=0, usecols=wanted, encoding="utf-8-sig")
        else:
            # Select physical columns to avoid loading the whole wide snapshot.
            columns = pq.read_schema(path).names
            wanted = None
            if field is not None:
                name = {"volume": "vol", "marketcap": "mcap"}.get(field, field)
                wanted = [
                    c
                    for c in columns
                    if isinstance(_column(c), tuple)
                    and str(_column(c)[0]) == name
                    and (assets is None or str(_column(c)[1]) in assets)
                ]
                if not wanted:
                    raise KeyError(f"{path}: missing field {name!r}")
            df = pd.read_parquet(path, columns=wanted)
        if not isinstance(df.index, pd.DatetimeIndex):
            dc = next(
                (
                    c
                    for c in df.columns
                    if str(c).lower()
                    in {"date", "index", "unnamed: 0", "__index_level_0__"}
                ),
                None,
            )
            if dc is not None:
                df = df.set_index(dc)
            if isinstance(df.index, pd.RangeIndex):
                raise ValueError(f"{path}: no date index")
            df.index = pd.to_datetime(df.index, errors="raise")
        parsed = [_column(c) for c in df.columns]
        if parsed and all(isinstance(c, tuple) for c in parsed):
            fields = {str(c[0]) for c in parsed}
            if len(fields) > 1 and field is None:
                raise ValueError(f"{path}: specify one of {sorted(fields)}")
            df.columns = pd.Index([str(c[1]) for c in parsed])
        else:
            df.columns = pd.Index([str(c) for c in parsed])
        if df.index.has_duplicates or df.columns.has_duplicates:
            raise ValueError(f"{path}: duplicate dates or assets")
        if df.index.hasnans:
            raise ValueError(f"{path}: invalid date index")
        df = df.sort_index()
        df.index.name = "date"
        if assets is not None:
            df = df.reindex(columns=list(map(str, assets)))
        return df

    def panel(self, universe="kospi200"):
        path = self.paths.file(Data.FEATURES)
        physical = pq.read_schema(path).names
        groups: dict[str, set[str]] = {}
        for c in physical:
            key = _column(c)
            if isinstance(key, tuple):
                groups.setdefault(str(key[0]), set()).add(str(key[1]))
        base = [f for f in FEATURE_ORDER if f not in DERIVED]
        absent = [f for f in base if f not in groups]
        if absent:
            raise KeyError(f"{path}: missing features {absent}")
        universe = self.universe(universe)
        ever = set(universe.columns[universe.any(axis=0)])
        assets = sorted(set.intersection(*(groups[f] for f in base)) & ever)
        if not assets:
            raise ValueError("No assets shared by all required features.")
        first = self.frame(Data.FEATURES, base[0], assets)
        dates = first.index
        price_dates = self.frame(Data.PRICE, "close", assets[:1]).index
        if not dates.equals(price_dates):
            raise ValueError("Price and feature snapshots must have identical dates.")
        missing_dates = dates.difference(universe.index)
        if len(missing_dates):
            raise ValueError(
                f"Universe is missing {len(missing_dates)} feature dates; first: {missing_dates[0]}"
            )
        univ = universe.reindex(index=dates, columns=assets).fillna(False).astype(bool)
        raw = self.frame(Data.RAW_CLOSE, assets=assets)
        if len(dates.difference(raw.index)):
            raise ValueError("Raw close is missing feature dates.")
        raw = raw.reindex(dates)
        adjusted = self.frame(Data.PRICE, "close", assets)
        volume = self.frame(Data.PRICE, "volume", assets)
        cap = self.frame(Data.PRICE, "mcap", assets)
        # Vendor market-cap units are inherited; no implicit currency conversion.
        traded = (raw * volume).where((raw > 0) & (volume > 0))
        impact = adjusted.pct_change(fill_method=None).abs().div(traded)
        cache = {
            base[0]: first,
            "turnover": traded.div(cap.where(cap > 0)),
            "amihud": impact,
            "pimpact": impact,
        }
        del raw, adjusted, volume, cap, traded
        values = np.empty(
            (len(dates), len(assets), len(FEATURE_ORDER)), dtype=np.float32
        )
        for j, f in enumerate(FEATURE_ORDER):
            source = DERIVED.get(f, f)
            frame = cache.get(source)
            if frame is None:
                frame = self.frame(Data.FEATURES, source, assets).reindex(dates)
                if source in DERIVED.values():
                    cache[source] = frame
            if f in DERIVED:
                frame = frame.where(univ)
                if f == "ret1_cs_rank":
                    frame = frame.rank(axis=1, pct=True, method="average")
                else:
                    mu = frame.mean(axis=1)
                    std = frame.std(axis=1, ddof=0)
                    std = std.where(std >= 1e-8, 1)
                    frame = frame.sub(mu, axis=0).div(std, axis=0).fillna(0)
            arr = frame.to_numpy(dtype=np.float64)
            if f in LOG:
                arr = np.log1p(np.clip(arr, 0, None))
            values[:, :, j] = arr
        # Require a complete feature day; preserve missing values for finite-only fit.
        values[~np.isfinite(values)] = np.nan
        valid = np.isfinite(values).all(axis=2)
        return Panel(
            dates,
            np.asarray(assets, dtype=str),
            values,
            valid,
            univ.to_numpy(dtype=bool),
        )
