"""Equal-weight quintiles with explicit execution dates and missing-price errors."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from .calendar import Calendar


class Backtest:
    """Q1 holds low scores; Q5 holds high scores, with ticker-ordered ties.

    Period-end returns cover signal+lag entry through the next period-end close.
    Trading-day mode exits at entry+step. The last available price date is a
    terminal liquidation anchor, including a partial final week or month.
    Holdings are not rebalanced inside an interval. Signals with fewer than five
    finite scores are skipped. Subsequent trades cannot overlap prior holdings.
    Prices for every selected holding must exist at both execution dates; future
    availability never changes the signal-date allocation. Costs consume cash
    on entry and proceeds on exit, both expressed in basis points.
    If volume is supplied, every holding needs finite positive entry/exit
    volume. Untradable holdings, missing returns and unresolved delistings
    remain explicit data errors; they are never dropped or reweighted away.
    """

    columns = ["Q1", "Q2", "Q3", "Q4", "Q5", "entry_date", "exit_date"]

    def run(
        self,
        scores: pd.DataFrame,
        close: pd.DataFrame,
        *,
        rebalance: str = "month_end",
        step: int = 20,
        lag: int = 1,
        buy_bps: float = 0,
        sell_bps: float = 0,
        volume: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if not isinstance(rebalance, str) or rebalance not in {
            "month_end",
            "week_end",
            "trading_days",
        }:
            raise ValueError("rebalance must be month_end, week_end or trading_days")
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 1:
            raise ValueError("step must be a positive integer")
        if isinstance(lag, bool) or not isinstance(lag, Integral) or lag < 0:
            raise ValueError("lag must be a nonnegative integer")
        if any(
            not np.isfinite(value) or not 0 <= value < 10000
            for value in (buy_bps, sell_bps)
        ):
            raise ValueError("costs must be finite basis points in [0, 10000)")
        frames = {"scores": scores, "close": close}
        if volume is not None:
            frames["volume"] = volume
        for name, frame in frames.items():
            if not frame.index.is_unique or not frame.columns.is_unique:
                raise ValueError(f"Duplicate dates or assets in {name}")
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise ValueError(f"{name} must have a DatetimeIndex")
            if frame.index.hasnans:
                raise ValueError(f"Missing date in {name}")
        scores = scores.sort_index().reindex(columns=sorted(scores.columns, key=str))
        close = close.sort_index()
        if not scores.index.isin(close.index).all():
            raise ValueError("Signal dates are missing from the price calendar")
        rows, dates = [], []
        next_signal = 0
        if rebalance != "trading_days":
            windows = Calendar.period_end(close.index, scores.index, lag, rebalance)
        else:
            windows = [
                (
                    date,
                    int(close.index.get_loc(date)) + lag,
                    int(close.index.get_loc(date)) + lag + step,
                )
                for date in scores.index
            ]
        for date, entry, end in windows:
            raw = scores.loc[date]
            position = close.index.get_loc(date)
            if rebalance == "trading_days" and position < next_signal:
                continue
            if end >= len(close):
                break
            clean = raw.astype(float)
            clean = clean[np.isfinite(clean)]
            if len(clean) < 5:
                continue
            buckets = np.digitize(
                (clean.rank(method="first") / len(clean)).to_numpy(),
                np.linspace(0, 1, 6)[1:-1],
                right=True,
            )
            prices = (
                close.reindex(columns=clean.index)
                .iloc[[entry, end]]
                .to_numpy(dtype=float)
            )
            if (
                not np.isfinite(prices).all()
                or (prices[0] <= 0).any()
                or (prices[1] < 0).any()
            ):
                raise ValueError(
                    f"Missing or invalid held price for signal {date}; cannot reweight survivors"
                )
            if volume is not None:
                traded = volume.reindex(
                    index=close.index[[entry, end]], columns=clean.index
                ).to_numpy(dtype=float)
                if not np.isfinite(traded).all() or (traded <= 0).any():
                    raise ValueError(
                        f"Missing or nonpositive held volume for signal {date}; cannot reweight survivors"
                    )
            returns = (
                prices[1] / prices[0] * (1 - sell_bps / 10000) / (1 + buy_bps / 10000)
                - 1
            )
            row = {
                f"Q{bucket + 1}": float(returns[buckets == bucket].mean())
                for bucket in range(5)
            }
            row.update(entry_date=close.index[entry], exit_date=close.index[end])
            rows.append(row)
            dates.append(date)
            if rebalance == "trading_days":
                next_signal = position + step
        return pd.DataFrame(
            rows,
            index=pd.DatetimeIndex(dates, name=scores.index.name or "date"),
            columns=self.columns,
        )
