"""Feature panels and training-only normalization.

Unlike Grads, signed volshock bypasses clipped log1p to preserve negative shocks.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..transformer.groups import FEATURE_ORDER

DERIVED = {"ret1_cs_rank": "ret1", "m1_cs_z": "m1", "vol20_cs_z": "vol20"}
EXEMPT = frozenset(
    {
        "price_z",
        "volz",
        "sto_k",
        "sto_d",
        "high52",
        "low52",
        "breakout",
        "rsi14",
        *DERIVED,
    }
)
LOG = frozenset({"turnover", "amihud", "pimpact", "volma20", "volma_r"})


@dataclass(frozen=True)
class Panel:
    dates: pd.DatetimeIndex
    assets: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    universe: np.ndarray


class Scaler:
    """Per-asset population statistics with a portable, explicit asset order."""

    def __init__(self, mean, scale, assets):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.assets = np.asarray(assets, dtype=str)

    @classmethod
    def fit(cls, panel: Panel, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(panel.dates),) or not mask.any():
            raise ValueError("Training date mask must select at least one panel date.")
        shape = panel.values.shape[1:]
        mean = np.zeros(shape, dtype=np.float64)
        scale = np.ones(shape, dtype=np.float64)
        for start in range(0, len(panel.assets), 32):
            x = panel.values[:, start : start + 32, :][mask].astype(np.float64)
            finite = np.isfinite(x)
            count = finite.sum(axis=0)
            mu = np.divide(
                np.where(finite, x, 0).sum(axis=0),
                count,
                out=np.zeros(x.shape[1:]),
                where=count > 0,
            )
            delta = np.where(finite, x - mu, 0)
            var = np.divide(
                (delta * delta).sum(axis=0),
                count,
                out=np.zeros_like(mu),
                where=count > 0,
            )
            sd = np.sqrt(var)
            sd[(sd == 0) | ~np.isfinite(sd)] = 1
            mean[start : start + 32] = mu
            scale[start : start + 32] = sd
        for j, f in enumerate(FEATURE_ORDER):
            if f in EXEMPT:
                mean[:, j] = 0
                scale[:, j] = 1
        return cls(mean, scale, panel.assets)

    def transform(self, panel: Panel):
        if not np.array_equal(self.assets, np.asarray(panel.assets, dtype=str)):
            raise ValueError("Panel asset order does not match fitted scaler.")
        if panel.values.shape[1:] != self.mean.shape:
            raise ValueError("Panel feature shape does not match fitted scaler.")
        x = np.empty_like(panel.values, dtype=np.float32)
        for start in range(0, len(panel.dates), 256):
            block = (
                panel.values[start : start + 256].astype(np.float64) - self.mean
            ) / self.scale
            np.nan_to_num(block, copy=False, nan=0, posinf=0, neginf=0)
            x[start : start + 256] = block
        return Panel(panel.dates, panel.assets, x, panel.valid, panel.universe)

    def state(self):
        return {
            "mean": self.mean.copy(),
            "scale": self.scale.copy(),
            "assets": self.assets.copy(),
            "features": np.asarray(FEATURE_ORDER, dtype=str),
        }

    @classmethod
    def from_state(cls, state):
        if not np.array_equal(state["features"], np.asarray(FEATURE_ORDER, dtype=str)):
            raise ValueError("Saved feature order is incompatible.")
        return cls(state["mean"], state["scale"], state["assets"])
