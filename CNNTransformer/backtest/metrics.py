"""Performance from actual daily NAV, including the initial cash baseline."""

import numpy as np
import pandas as pd


class Metrics:
    @staticmethod
    def compute(daily, initial_cash):
        if daily.empty or initial_cash <= 0:
            raise ValueError("Daily NAV and positive initial cash are required")
        rows = {}
        elapsed = (daily.index[-1] - daily.index[0]).days / 365.25
        for name in daily.columns:
            values = daily[name].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("NAV must be finite and nonnegative")
            previous = np.r_[initial_cash, values[:-1]]
            if ((previous == 0) & (values != 0)).any():
                raise ValueError(
                    "A bankrupt portfolio cannot recover without a cash flow"
                )
            returns = (
                np.divide(
                    values, previous, out=np.ones_like(values), where=previous > 0
                )
                - 1
            )
            peak = np.maximum.accumulate(np.r_[initial_cash, values])[1:]
            volatility = returns.std(ddof=1) if len(returns) > 1 else np.nan
            ratio = values[-1] / initial_cash
            rows[name] = {
                "total_return": ratio - 1,
                "cagr": ratio ** (1 / elapsed) - 1 if elapsed > 0 else np.nan,
                "annual_volatility": volatility * np.sqrt(252),
                "sharpe_rf0": (
                    returns.mean() / volatility * np.sqrt(252)
                    if volatility > 0
                    else np.nan
                ),
                "max_drawdown": float((values / peak - 1).min()),
                "positive_day_fraction": float((returns > 0).mean()),
                "final_nav": values[-1],
                "observations": len(values),
            }
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("portfolio")
