"""Fractional share accounting with a daily, actual-date valuation ledger."""

import numpy as np
import pandas as pd


class Ledger:
    """Fully liquidate and equal-weight each quintile at every entry.

    Quantities are fixed within each interval. Daily closes include execution
    fees on their actual dates; a same-day exit is processed before re-entry.
    The initial cash is the pre-trade baseline, even for a lag-zero first day.
    """

    groups = [f"Q{i}" for i in range(1, 6)]

    @staticmethod
    def build(periods, scores, close, *, buy_bps=0, sell_bps=0, initial_cash=1_000_000):
        for name, value in (("buy_bps", buy_bps), ("sell_bps", sell_bps)):
            if not np.isfinite(value) or not 0 <= value < 10000:
                raise ValueError(f"Invalid {name}")
        if not np.isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive")
        if periods.empty:
            raise ValueError("Cannot build a ledger without periods")
        for name, frame in (("period", periods), ("score", scores), ("price", close)):
            if (
                not isinstance(frame.index, pd.DatetimeIndex)
                or frame.index.hasnans
                or not frame.index.is_unique
                or not frame.columns.is_unique
            ):
                raise ValueError(f"Invalid {name} dates/assets")
        periods = periods.sort_index()
        close = close.sort_index()
        last_exit = None
        for signal, row in periods.iterrows():
            entry, end = pd.Timestamp(row.entry_date), pd.Timestamp(row.exit_date)
            if last_exit is not None and entry < last_exit:
                raise ValueError("Holding intervals overlap")
            if signal > entry or entry >= end:
                raise ValueError("Require signal <= entry < exit")
            if signal not in scores.index or any(
                date not in close.index for date in (signal, entry, end)
            ):
                raise ValueError("Missing signal or execution date")
            last_exit = end
        dates = close.loc[periods.index[0] : last_exit].index
        daily = pd.DataFrame(float(initial_cash), index=dates, columns=Ledger.groups)
        daily.index.name = "date"
        cash = dict.fromkeys(Ledger.groups, float(initial_cash))
        trades, holdings = [], []
        buy, sell = buy_bps / 10000, sell_bps / 10000
        for signal, row in periods.iterrows():
            entry, end = pd.Timestamp(row.entry_date), pd.Timestamp(row.exit_date)
            clean = (
                scores.loc[signal]
                .reindex(sorted(scores.columns, key=str))
                .astype(float)
            )
            clean = clean[np.isfinite(clean)]
            if len(clean) < 5:
                raise ValueError("Period requires at least five finite scores")
            buckets = np.digitize(
                (clean.rank(method="first") / len(clean)).to_numpy(),
                np.linspace(0, 1, 6)[1:-1],
                right=True,
            )
            for number, group in enumerate(Ledger.groups):
                assets = clean.index[buckets == number]
                before = cash[group]
                if before == 0:
                    daily.loc[entry:, group] = 0
                    continue
                prices = close.reindex(columns=assets).loc[entry:end].astype(float)
                if (
                    not np.isfinite(prices.to_numpy()).all()
                    or (prices.to_numpy() < 0).any()
                    or (prices.iloc[0] <= 0).any()
                ):
                    raise ValueError(
                        f"Missing or invalid held price: {signal} / {group}"
                    )
                quantities = before / len(assets) / (1 + buy) / prices.iloc[0]
                values = prices.mul(quantities, axis=1).sum(axis=1)
                after = float(values.iloc[-1] * (1 - sell))
                expected = before * (1 + float(row[group]))
                if not np.isfinite(expected) or not np.isclose(
                    after, expected, rtol=1e-10, atol=1e-8
                ):
                    raise ValueError(
                        f"Ledger does not reconcile with period returns: {signal} / {group}"
                    )
                daily.loc[values.index, group] = values
                daily.loc[end:, group] = after
                for asset in assets:
                    quantity = float(quantities[asset])
                    entry_price, exit_price = float(prices.iloc[0][asset]), float(
                        prices.iloc[-1][asset]
                    )
                    holdings.append(
                        dict(
                            signal=signal,
                            quintile=group,
                            asset=asset,
                            entry_date=entry,
                            exit_date=end,
                            quantity=quantity,
                            entry_price=entry_price,
                            exit_price=exit_price,
                            entry_value=quantity * entry_price,
                            exit_value=quantity * exit_price,
                        )
                    )
                    for date, side, price, rate in (
                        (entry, "buy", entry_price, buy),
                        (end, "sell", exit_price, sell),
                    ):
                        notional = quantity * price
                        fee = notional * rate
                        trades.append(
                            dict(
                                signal=signal,
                                date=date,
                                quintile=group,
                                asset=asset,
                                side=side,
                                price=price,
                                quantity=quantity,
                                notional=notional,
                                fee=fee,
                                cash_flow=(
                                    -notional - fee if side == "buy" else notional - fee
                                ),
                            )
                        )
                cash[group] = after
        trade_frame = pd.DataFrame(trades)
        if not trade_frame.empty:
            trade_frame["order"] = trade_frame.side.map({"sell": 0, "buy": 1})
            trade_frame = (
                trade_frame.sort_values(
                    ["date", "order", "quintile", "asset"], kind="stable"
                )
                .drop(columns="order")
                .reset_index(drop=True)
            )
        return {
            "daily": daily,
            "trades": trade_frame,
            "holdings": pd.DataFrame(holdings),
        }
