from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    year: int
    train_years: int = 7
    validation: float = 0.2

    def bounds(
        self, dates: pd.DatetimeIndex
    ) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        start = pd.Timestamp(self.year - self.train_years, 1, 1)
        stop = pd.Timestamp(self.year, 1, 1)
        development = dates[(dates >= start) & (dates < stop)]
        if len(development) < 2:
            raise ValueError(f"Not enough development dates for fold {self.year}")
        cut = max(
            1, min(len(development) - 1, int(len(development) * (1 - self.validation)))
        )
        return start, development[cut], stop

    def fit_mask(self, dates: pd.DatetimeIndex) -> np.ndarray:
        start, cut, _ = self.bounds(dates)
        return np.asarray((dates >= start) & (dates < cut))

    def masks(self, dates: pd.DatetimeIndex, ends: np.ndarray, horizon: int):
        start, cut, stop = self.bounds(dates)
        if (ends + horizon >= len(dates)).any():
            raise ValueError("Labeled windows require a future label date")
        signal, label = dates[ends], dates[ends + horizon]
        train = (signal >= start) & (label < cut)
        valid = (signal >= cut) & (label < stop)
        test = (signal >= stop) & (label < pd.Timestamp(self.year + 1, 1, 1))
        return np.asarray(train), np.asarray(valid), np.asarray(test)
