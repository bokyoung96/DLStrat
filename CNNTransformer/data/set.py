from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Index:
    dates: pd.DatetimeIndex
    assets: np.ndarray
    ends: np.ndarray
    cols: np.ndarray
    labels: np.ndarray
    missing_labels: int = 0

    @classmethod
    def make(
        cls, close, universe, valid, lookback, horizon, *, labeled=True, min_valid=1.0
    ):
        universe = universe.reindex(index=close.index, columns=close.columns).fillna(
            False
        )
        if not universe.isin([True, False, 0, 1]).all().all():
            raise ValueError("Universe values must be boolean or 0/1")
        prices = close.to_numpy(dtype=float)
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != prices.shape:
            raise ValueError("Validity mask and close prices must have the same shape")
        counts = np.vstack(
            [np.zeros((1, prices.shape[1]), dtype=np.int64), valid.cumsum(axis=0)]
        )
        start = lookback - 1
        stop = len(close) - horizon if labeled else len(close)
        ends, cols, labels = [], [], []
        missing_labels = 0
        for end in range(start, stop):
            good = counts[end + 1] - counts[end + 1 - lookback] >= np.ceil(
                lookback * min_valid
            )
            good &= universe.iloc[end].to_numpy(dtype=bool)
            good &= np.isfinite(prices[end]) & (prices[end] > 0)
            if labeled:
                future_valid = np.isfinite(prices[end + horizon]) & (
                    prices[end + horizon] >= 0
                )
                missing_labels += int((good & ~future_valid).sum())
                good &= future_valid
            selected = np.flatnonzero(good)
            if not len(selected):
                continue
            ends.append(np.full(len(selected), end, dtype=np.int32))
            cols.append(selected.astype(np.int32))
            target = (
                (prices[end + horizon, selected] > prices[end, selected]).astype(
                    np.int64
                )
                if labeled
                else np.full(len(selected), -1, dtype=np.int64)
            )
            labels.append(target)
        if not ends:
            raise ValueError(
                "No eligible windows; inspect data coverage, universe and lookback"
            )
        return cls(
            close.index,
            np.asarray(close.columns, dtype=str),
            np.concatenate(ends),
            np.concatenate(cols),
            np.concatenate(labels),
            missing_labels,
        )

    def select(self, mask):
        return Index(
            self.dates,
            self.assets,
            self.ends[mask],
            self.cols[mask],
            self.labels[mask],
            self.missing_labels,
        )

    def __len__(self):
        return len(self.ends)


class Windows(Dataset):
    """Index the source panel lazily instead of allocating overlapping windows."""

    def __init__(self, panel, index: Index, lookback: int):
        self.panel, self.index, self.lookback = panel, index, lookback

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        end, col = self.index.ends[i], self.index.cols[i]
        x = self.panel.values[end + 1 - self.lookback : end + 1, col]
        return torch.from_numpy(np.array(x, dtype=np.float32)), int(
            self.index.labels[i]
        )


class Charts(Dataset):
    def __init__(self, images, rows, labels):
        self.images, self.rows, self.labels = (
            images,
            np.asarray(rows),
            np.asarray(labels),
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image = np.array(self.images[self.rows[i]], dtype=np.float32)
        return torch.from_numpy(image).unsqueeze(0), int(self.labels[i])
