"""Period-end windows on the full observed trading calendar."""

from numbers import Integral

import pandas as pd


class Calendar:
    @staticmethod
    def month_end(
        dates: pd.DatetimeIndex, score_dates: pd.DatetimeIndex, lag: int
    ) -> list[tuple[pd.Timestamp, int, int]]:
        return Calendar.period_end(dates, score_dates, lag, "month_end")

    @staticmethod
    def period_end(
        dates: pd.DatetimeIndex, score_dates: pd.DatetimeIndex, lag: int, rebalance: str
    ) -> list[tuple[pd.Timestamp, int, int]]:
        """Return signal dates and entry/exit positions in ``dates``.

        Signals use each period's last observed trading day (Friday-ended weeks).
        The final observed date is a liquidation anchor for an incomplete period and is
        never an entry signal. Score bounds select signals after constructing
        the calendar; an absent tradable in-range anchor score is an error.
        """
        frequencies = {"month_end": "ME", "week_end": "W-FRI"}
        if not isinstance(rebalance, str) or rebalance not in frequencies:
            raise ValueError("Calendar rebalance must be month_end or week_end")
        if isinstance(lag, bool) or not isinstance(lag, Integral) or lag < 0:
            raise ValueError("lag must be a nonnegative integer")
        for name, index in (("price", dates), ("score", score_dates)):
            if not isinstance(index, pd.DatetimeIndex):
                raise ValueError(f"{name} dates must be a DatetimeIndex")
            if index.hasnans or not index.is_unique:
                raise ValueError(f"Missing or duplicate {name} dates")
            if not index.is_monotonic_increasing:
                raise ValueError(f"{name} dates must be sorted")
        if not score_dates.isin(dates).all():
            raise ValueError("Signal dates are missing from the price calendar")
        if dates.empty or score_dates.empty:
            return []
        anchors = (
            pd.Series(dates, index=dates)
            .resample(frequencies[rebalance])
            .last()
            .dropna()
        )
        windows = []
        for signal, end in zip(anchors.iloc[:-1], anchors.iloc[1:]):
            if not score_dates[0] <= signal <= score_dates[-1]:
                continue
            entry = int(dates.get_loc(signal)) + int(lag)
            exit_position = int(dates.get_loc(end))
            if entry >= exit_position:
                continue
            if signal not in score_dates:
                raise ValueError(
                    f"Missing {rebalance.replace('_', '-')} score for {signal.date()}"
                )
            windows.append((pd.Timestamp(signal), entry, exit_position))
        return windows
