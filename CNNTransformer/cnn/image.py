"""OHLC, trailing moving average and volume charts with legacy pixel geometry."""

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


class Images:
    """Render one chart from chronological rows, including moving-average history."""

    def render(self, frame: pd.DataFrame, window: int = 20) -> np.ndarray:
        heights = {5: 32, 20: 64, 60: 96}
        if window not in heights:
            raise ValueError("Chart window must be 5, 20 or 60.")
        if len(frame) < 2 * window - 1:
            raise ValueError(
                "Chart requires at least 2 * window - 1 rows for trailing MA."
            )
        if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
            raise ValueError("Chart rows must have unique chronological indices.")
        tail = frame.iloc[-window:]
        prices = np.vstack(
            [
                tail[name].to_numpy(dtype=float)
                for name in ("open", "low", "high", "close")
            ]
            + [
                frame["close"]
                .rolling(window)
                .mean()
                .iloc[-window:]
                .to_numpy(dtype=float)
            ]
        )
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(
                "Chart prices and trailing MA must be finite and positive."
            )
        volume = tail["volume"].to_numpy(dtype=float)
        if not np.isfinite(volume).all() or (volume < 0).any():
            raise ValueError("Chart volume must be finite and nonnegative.")
        height = heights[window]
        volume_height = height // 5
        price_height = height - volume_height - 1
        prices = prices / prices[3, 0]
        low, high = prices.min(), prices.max()
        if low == high:
            # A flat valid price history is still an observation. Trading status
            # and executable volume are checked separately by the backtest.
            prices = np.full_like(prices, 0.5)
        else:
            prices = (prices - low) / (high - low)
        prices = (prices * (price_height - 1) + volume_height + 1).astype(int)
        max_volume = volume.max()
        volume = (
            ((volume / max_volume) * (volume_height - 1)).astype(int)
            if max_volume > 0
            else np.zeros(window, dtype=int)
        )
        image = Image.new("L", (window * 3, height), 0)
        draw = ImageDraw.Draw(image)
        for i in range(window):
            draw.point((i * 3, prices[0, i]), fill=255)
            draw.point((i * 3 + 2, prices[3, i]), fill=255)
            draw.line((i * 3 + 1, prices[1, i], i * 3 + 1, prices[2, i]), fill=255)
        for i in range(window - 1):
            draw.line((i * 3, prices[4, i], (i + 1) * 3, prices[4, i + 1]), fill=255)
        for i in range(window):
            draw.line((i * 3 + 1, 0, i * 3 + 1, volume[i]), fill=255)
        return np.asarray(
            image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), dtype=np.uint8
        ).copy()
