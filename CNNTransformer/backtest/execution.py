"""Actual-date execution ledger that carries untradable holdings forward."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from .calendar import Calendar


@dataclass
class _Position:
    id: int
    signal: pd.Timestamp
    quintile: str
    asset: str
    quantity: float
    entry_date: pd.Timestamp
    entry_price: float
    entry_value: float
    entry_fee: float
    last_price: float
    last_price_date: pd.Timestamp
    pending_exit: bool = False
    target_exit_date: pd.Timestamp | None = None
    valuation_stale: bool = False
    holding_row: int | None = None


class Execution:
    """Stateful quintile execution with halted exits carried until tradable.

    Rebalance dates sell existing tradable holdings first. Holdings that cannot
    trade stay invested and are retried daily; new entries use only available
    cash and keep the original equal-weight slots instead of reallocating cash
    from skipped entries.
    """

    groups = [f"Q{i}" for i in range(1, 6)]
    return_columns = [*groups, "entry_date", "exit_date"]

    def run(
        self,
        scores: pd.DataFrame,
        close: pd.DataFrame,
        volume: pd.DataFrame,
        *,
        rebalance: str = "month_end",
        step: int = 20,
        lag: int = 1,
        buy_bps: float = 0,
        sell_bps: float = 0,
        initial_cash: float = 1_000_000,
        status: pd.DataFrame | None = None,
    ) -> dict[str, pd.DataFrame]:
        self._validate(scores, close, volume, status, rebalance, step, lag)
        for name, value in (("buy_bps", buy_bps), ("sell_bps", sell_bps)):
            if not np.isfinite(value) or not 0 <= value < 10000:
                raise ValueError(f"Invalid {name}")
        if not np.isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive")

        scores = scores.sort_index().reindex(columns=sorted(scores.columns, key=str))
        close = close.sort_index()
        volume = volume.sort_index()
        status = status.sort_index() if status is not None else None
        windows = self._windows(scores, close, rebalance, step, lag)
        if not windows:
            raise ValueError("No complete holding periods within start/end")

        buy = buy_bps / 10000
        sell = sell_bps / 10000
        cash = {group: float(initial_cash) for group in self.groups}
        positions: list[_Position] = []
        holdings: list[dict] = []
        trades: list[dict] = []
        events: list[dict] = []
        period_rows: list[dict] = []
        period_index: list[pd.Timestamp] = []
        period_start: dict[pd.Timestamp, dict[str, float]] = {}
        next_id = 1

        by_entry: dict[pd.Timestamp, list[tuple[pd.Timestamp, int, int]]] = {}
        by_exit: dict[pd.Timestamp, list[tuple[pd.Timestamp, int, int]]] = {}
        for item in windows:
            signal, entry, end = item
            by_entry.setdefault(close.index[entry], []).append(item)
            by_exit.setdefault(close.index[end], []).append(item)

        first_signal = windows[0][0]
        dates = close.loc[first_signal:].index
        daily_rows = []

        def is_tradable(date: pd.Timestamp, asset: str) -> bool:
            price = self._at(close, date, asset)
            traded = self._at(volume, date, asset)
            if not (np.isfinite(price) and price > 0):
                return False
            if not (np.isfinite(traded) and traded > 0):
                return False
            if status is not None and self._at(status, date, asset) != "정상":
                return False
            return True

        def price_at(date: pd.Timestamp, asset: str) -> float:
            return float(self._at(close, date, asset))

        def nav(date: pd.Timestamp) -> dict[str, float]:
            values = dict(cash)
            for pos in positions:
                price = self._at(close, date, pos.asset)
                if np.isfinite(price) and price >= 0:
                    mark = float(price)
                    pos.last_price = mark
                    pos.last_price_date = date
                    pos.valuation_stale = False
                else:
                    mark = pos.last_price
                    pos.valuation_stale = True
                    events.append(
                        self._event(
                            date,
                            "valuation_stale",
                            pos,
                            price=price,
                            detail="carried last observed close",
                        )
                    )
                values[pos.quintile] += pos.quantity * mark
            return values

        def sell_position(date: pd.Timestamp, pos: _Position, reason: str) -> bool:
            nonlocal positions
            if not is_tradable(date, pos.asset):
                return False
            price = price_at(date, pos.asset)
            notional = pos.quantity * price
            fee = notional * sell
            cash[pos.quintile] += notional - fee
            trades.append(
                dict(
                    signal=pos.signal,
                    date=date,
                    quintile=pos.quintile,
                    asset=pos.asset,
                    side="sell",
                    price=price,
                    quantity=pos.quantity,
                    notional=notional,
                    fee=fee,
                    cash_flow=notional - fee,
                    reason=reason,
                )
            )
            if pos.holding_row is not None:
                holdings[pos.holding_row].update(
                    exit_date=date,
                    exit_price=price,
                    exit_value=notional,
                    exit_fee=fee,
                    status="closed",
                )
            positions = [item for item in positions if item.id != pos.id]
            return True

        def mark_pending(date: pd.Timestamp, target_exit: pd.Timestamp) -> None:
            for pos in positions:
                if pos.pending_exit:
                    continue
                pos.pending_exit = True
                pos.target_exit_date = target_exit
                if not is_tradable(date, pos.asset):
                    events.append(
                        self._event(
                            date,
                            "exit_deferred",
                            pos,
                            detail="holding remains until finite positive price and volume",
                        )
                    )

        def buy_bucket(
            date: pd.Timestamp,
            signal: pd.Timestamp,
            target_exit: pd.Timestamp,
            group: str,
            assets: list[str],
        ) -> None:
            nonlocal next_id
            if not assets:
                return
            slot_cash = cash[group] / len(assets)
            for asset in assets:
                if slot_cash <= 0:
                    continue
                if any(pos.quintile == group and pos.asset == asset for pos in positions):
                    events.append(
                        dict(
                            date=date,
                            event="entry_already_held",
                            signal=signal,
                            quintile=group,
                            asset=asset,
                            amount=slot_cash,
                            detail="slot cash retained while prior holding is unsettled",
                        )
                    )
                    continue
                if not is_tradable(date, asset):
                    events.append(
                        dict(
                            date=date,
                            event="entry_skipped",
                            signal=signal,
                            quintile=group,
                            asset=asset,
                            amount=slot_cash,
                            detail="entry requires finite positive price and volume",
                        )
                    )
                    continue
                price = price_at(date, asset)
                quantity = slot_cash / (1 + buy) / price
                notional = quantity * price
                fee = notional * buy
                cash[group] -= notional + fee
                row = dict(
                    signal=signal,
                    quintile=group,
                    asset=asset,
                    entry_date=date,
                    exit_date=pd.NaT,
                    quantity=quantity,
                    entry_price=price,
                    exit_price=np.nan,
                    entry_value=notional,
                    exit_value=np.nan,
                    entry_fee=fee,
                    exit_fee=np.nan,
                    target_exit_date=target_exit,
                    status="open",
                )
                holdings.append(row)
                positions.append(
                    _Position(
                        id=next_id,
                        signal=signal,
                        quintile=group,
                        asset=asset,
                        quantity=quantity,
                        entry_date=date,
                        entry_price=price,
                        entry_value=notional,
                        entry_fee=fee,
                        last_price=price,
                        last_price_date=date,
                        target_exit_date=target_exit,
                        holding_row=len(holdings) - 1,
                    )
                )
                trades.append(
                    dict(
                        signal=signal,
                        date=date,
                        quintile=group,
                        asset=asset,
                        side="buy",
                        price=price,
                        quantity=quantity,
                        notional=notional,
                        fee=fee,
                        cash_flow=-notional - fee,
                        reason="entry",
                    )
                )
                next_id += 1

        for date in dates:
            for pos in positions:
                if (
                    not pos.pending_exit
                    and pos.target_exit_date is not None
                    and pos.target_exit_date <= date
                ):
                    pos.pending_exit = True
                    if not is_tradable(date, pos.asset):
                        events.append(
                            self._event(
                                date,
                                "exit_deferred",
                                pos,
                                detail="holding remains until finite positive price and volume",
                            )
                        )
            for pos in list(positions):
                if pos.pending_exit:
                    sell_position(date, pos, "scheduled_exit" if date == pos.target_exit_date else "deferred_exit")

            for signal, entry, end in by_exit.get(date, []):
                entry_date = close.index[entry]
                start = period_start.get(signal)
                if start is None:
                    continue
                current = nav(date)
                row = {
                    group: current[group] / start[group] - 1
                    if start[group] > 0
                    else np.nan
                    for group in self.groups
                }
                row.update(entry_date=entry_date, exit_date=date)
                period_index.append(signal)
                period_rows.append(row)

            for signal, entry, end in by_entry.get(date, []):
                target_exit = close.index[end]
                mark_pending(date, target_exit)
                for pos in list(positions):
                    if pos.pending_exit:
                        sell_position(date, pos, "rebalance_exit")
                period_start[signal] = nav(date)
                buckets = self._buckets(scores.loc[signal])
                if buckets is None:
                    events.append(
                        dict(
                            date=date,
                            event="signal_skipped",
                            signal=signal,
                            quintile=None,
                            asset=None,
                            amount=np.nan,
                            detail="fewer than five finite scores",
                        )
                    )
                    continue
                for group, assets in buckets.items():
                    buy_bucket(date, signal, target_exit, group, assets)

            daily = nav(date)
            daily_rows.append(daily)

        last_date = dates[-1]
        for pos in positions:
            events.append(
                self._event(
                    last_date,
                    "terminal_unresolved",
                    pos,
                    detail="position not sold by final valuation date",
                )
            )

        daily = pd.DataFrame(daily_rows, index=dates, columns=self.groups)
        daily.index.name = "date"
        returns = pd.DataFrame(
            period_rows,
            index=pd.DatetimeIndex(period_index, name=scores.index.name or "date"),
            columns=self.return_columns,
        )
        return {
            "daily": daily,
            "trades": self._frame(trades, ["signal", "date", "quintile", "asset", "side"]),
            "holdings": self._frame(holdings, ["signal", "quintile", "asset"]),
            "events": self._frame(events, ["date", "event", "quintile", "asset"]),
            "returns": returns,
            "open_positions": self._open_positions(positions),
        }

    @staticmethod
    def _at(frame: pd.DataFrame, date: pd.Timestamp, asset: str):
        if date not in frame.index or asset not in frame.columns:
            return np.nan
        return frame.at[date, asset]

    @staticmethod
    def _event(date: pd.Timestamp, event: str, pos: _Position, **extra) -> dict:
        return dict(
            date=date,
            event=event,
            signal=pos.signal,
            quintile=pos.quintile,
            asset=pos.asset,
            quantity=pos.quantity,
            **extra,
        )

    @staticmethod
    def _frame(rows: list[dict], sort: list[str]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame = frame.sort_values(sort, kind="stable").reset_index(drop=True)
        return frame

    @staticmethod
    def _open_positions(positions: list[_Position]) -> pd.DataFrame:
        rows = [
            dict(
                signal=pos.signal,
                quintile=pos.quintile,
                asset=pos.asset,
                quantity=pos.quantity,
                entry_date=pos.entry_date,
                entry_price=pos.entry_price,
                entry_value=pos.entry_value,
                target_exit_date=pos.target_exit_date,
                last_price=pos.last_price,
                last_price_date=pos.last_price_date,
                pending_exit=pos.pending_exit,
                valuation_stale=pos.valuation_stale,
            )
            for pos in positions
        ]
        return pd.DataFrame(rows)

    @classmethod
    def _buckets(cls, raw: pd.Series) -> dict[str, list[str]] | None:
        clean = raw.astype(float)
        clean = clean[np.isfinite(clean)]
        if len(clean) < 5:
            return None
        buckets = np.digitize(
            (clean.rank(method="first") / len(clean)).to_numpy(),
            np.linspace(0, 1, 6)[1:-1],
            right=True,
        )
        return {
            group: clean.index[buckets == number].tolist()
            for number, group in enumerate(cls.groups)
        }

    @staticmethod
    def _windows(scores, close, rebalance, step, lag):
        if rebalance != "trading_days":
            return Calendar.period_end(close.index, scores.index, lag, rebalance)
        windows = []
        next_signal = 0
        for date in scores.index:
            position = int(close.index.get_loc(date))
            if position < next_signal:
                continue
            entry = position + lag
            end = entry + step
            if end >= len(close):
                break
            windows.append((pd.Timestamp(date), entry, end))
            next_signal = position + step
        return windows

    @staticmethod
    def _validate(scores, close, volume, status, rebalance, step, lag) -> None:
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
        for name, frame in (
            ("scores", scores),
            ("close", close),
            ("volume", volume),
            *((("status", status),) if status is not None else ()),
        ):
            if not isinstance(frame, pd.DataFrame):
                raise ValueError(f"{name} must be a DataFrame")
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise ValueError(f"{name} must have a DatetimeIndex")
            if frame.index.hasnans or not frame.index.is_unique:
                raise ValueError(f"Missing or duplicate {name} dates")
            if not frame.columns.is_unique:
                raise ValueError(f"Duplicate {name} assets")
        if not scores.index.isin(close.index).all():
            raise ValueError("Signal dates are missing from the price calendar")
