"""Grads MFD statistics and filtering of the original full-view probability."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MFD:
    """Filter stocks by cross-sectional agreement across four inference views.

    ``keep`` is a percentile cutoff, not an exact count. Legacy average ranks
    retain ties together, so the selected fraction can differ from ``keep``.
    """

    views = ("full", "pm", "liq", "tech")

    def __init__(self, keep: float = 0.8, metric: str = "dispersion"):
        if not np.isfinite(keep) or not 0 <= keep <= 1:
            raise ValueError("keep must be in [0, 1]")
        if metric not in {"dispersion", "confidence", "score"}:
            raise ValueError("metric must be dispersion, confidence or score")
        self.keep = keep
        self.metric = metric

    def compute(
        self, views: dict[str, pd.DataFrame], universe: pd.DataFrame | None = None
    ) -> dict[str, pd.DataFrame]:
        missing = set(self.views) - views.keys()
        if missing:
            raise ValueError(f"Missing MFD views: {sorted(missing)}")
        for key in self.views:
            if not views[key].index.is_unique or not views[key].columns.is_unique:
                raise ValueError(f"Duplicate dates or assets in {key}")
            values = views[key].to_numpy(dtype=float)
            if ((values < 0) | (values > 1)).any():
                raise ValueError(f"MFD {key} probabilities must be in [0, 1]")
        full = views["full"]
        mask = pd.DataFrame(True, index=full.index, columns=full.columns)
        if universe is not None:
            mask = (
                universe.reindex(index=full.index, columns=full.columns)
                .astype("boolean")
                .fillna(False)
                .astype(bool)
            )
        filtered = {
            key: views[key]
            .reindex(index=full.index, columns=full.columns)
            .astype(float)
            .where(mask)
            for key in self.views
        }
        complete = np.logical_and.reduce(
            [np.isfinite(frame.to_numpy()) for frame in filtered.values()]
        )
        # Every view must rank the same eligible stocks. A partial observation
        # must not look artificially confident or change other stocks' ranks.
        filtered = {key: frame.where(complete) for key, frame in filtered.items()}
        stack = np.stack(
            [
                frame.rank(axis=1, pct=True).to_numpy(dtype=np.float32)
                for frame in filtered.values()
            ],
            axis=2,
        )
        valid = np.isfinite(stack)
        count = valid.sum(axis=2).astype(np.float32)
        mean = np.full(count.shape, np.nan, dtype=np.float32)
        np.divide(np.nansum(stack, axis=2), count, out=mean, where=count > 0)
        centered = np.where(valid, stack - mean[..., None], 0)
        variance = np.full(count.shape, np.nan, dtype=np.float32)
        np.divide((centered**2).sum(axis=2), count, out=variance, where=count > 0)
        dispersion = np.sqrt(variance)
        confidence = np.clip(1 - dispersion / 0.5, 0, 1)
        arrays = {
            "dispersion": dispersion,
            "confidence": confidence,
            "score": (mean - 0.5) * confidence + 0.5,
        }
        result = {
            key: pd.DataFrame(value, index=full.index, columns=full.columns)
            for key, value in arrays.items()
        }
        percentile = result[self.metric].rank(
            axis=1, pct=True, ascending=self.metric == "dispersion"
        )
        result["final"] = filtered["full"].where(percentile <= self.keep)
        return result
