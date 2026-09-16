"""Evaluate saved scores using an independent backtest configuration."""

import hashlib
import json

import pandas as pd

from ..core.path import Data
from ..data.read import Market
from ..data.store import KINDS, _hash
from .calendar import Calendar
from .ledger import Ledger
from .execution import Execution
from .metrics import Metrics
from .output import Output
from .run import Backtest
from .source import Source
from .universe import Selection


class Job:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, scores=None):
        cfg = self.cfg
        data_hashes = {
            kind.name: _hash(cfg.paths.file(kind))
            for kind in KINDS
            if cfg.paths.file(kind).exists()
        }
        metadata_hashes = {
            kind.name: _hash(cfg.paths.file(kind))
            for kind in (Data.MARKET, Data.STATUS)
            if cfg.paths.file(kind).exists()
        }
        source = Source(cfg)
        scores = source.load(scores)
        # KOSPI training also depends on market classification metadata.
        if source.data_hashes and "MARKET" in source.data_hashes:
            data_hashes["MARKET"] = _hash(cfg.paths.file(Data.MARKET))
        if source.data_hashes != data_hashes:
            raise ValueError(
                "Saved scores and backtest data belong to different snapshots"
            )
        if not isinstance(scores.index, pd.DatetimeIndex) or scores.index.hasnans:
            raise ValueError("Scores require valid signal dates")
        if scores.index.has_duplicates or scores.columns.has_duplicates:
            raise ValueError("Duplicate score dates or assets")
        scores = scores.sort_index()
        market = Market(cfg.paths)
        close = market.frame(Data.PRICE, "close")
        volume = market.frame(Data.PRICE, "volume")
        if cfg.start is not None:
            scores = scores.loc[scores.index >= pd.Timestamp(cfg.start)]
        if cfg.end is not None:
            bound = pd.Timestamp(cfg.end)
            scores = scores.loc[scores.index <= bound]
            close = close.loc[close.index <= bound]
        positions = close.index.get_indexer(scores.index)
        if (positions < 0).any():
            raise ValueError("Signal dates are missing from the price calendar")
        if cfg.rebalance != "trading_days":
            windows = Calendar.period_end(
                close.index, scores.index, cfg.lag, cfg.rebalance
            )
            scores = scores.loc[[signal for signal, _, _ in windows]]
        else:
            # Fixed-day mode requires complete step-length holding periods.
            scores = scores.loc[positions + cfg.lag + cfg.step < len(close)]
        if scores.empty:
            raise ValueError("No complete holding periods within start/end")
        scores = Selection(cfg.paths, cfg.universe).apply(scores)
        eligible_counts = scores.notna().sum(axis=1)
        extra_frames = {}
        if cfg.execution == "actual":
            status = (
                market.frame(Data.STATUS)
                if cfg.paths.file(Data.STATUS).exists()
                else None
            )
            ledger = Execution().run(
                scores, close, volume,
                rebalance=cfg.rebalance, step=cfg.step, lag=cfg.lag,
                buy_bps=cfg.buy_bps, sell_bps=cfg.sell_bps,
                initial_cash=cfg.initial_cash, status=status,
            )
            result = ledger["returns"]
            extra_frames = {
                name: ledger[name] for name in ("events", "open_positions")
            }
        else:
            result = Backtest().run(
                scores,
                close,
                rebalance=cfg.rebalance,
                step=cfg.step,
                lag=cfg.lag,
                buy_bps=cfg.buy_bps,
                sell_bps=cfg.sell_bps,
                volume=volume,
            )
            if result.empty:
                raise ValueError("No eligible quintile periods within start/end")
            ledger = Ledger.build(
                result,
                scores,
                close,
                buy_bps=cfg.buy_bps,
                sell_bps=cfg.sell_bps,
                initial_cash=cfg.initial_cash,
            )
            # Every position is liquidated at the last ledger date; remaining days
            # are cash, not missing held prices to forward-fill.
            last_nav = ledger["daily"].iloc[-1]
            for date in close.index[close.index > ledger["daily"].index[-1]]:
                ledger["daily"].loc[date] = last_nav
        metrics = Metrics.compute(ledger["daily"], cfg.initial_cash)
        identity = {
            "version": 3,
            "sources": source.files,
            "settings": cfg.state(),
            "data_hashes": data_hashes,
            "metadata": metadata_hashes,
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
            :10
        ]
        target = cfg.paths.out / "backtest" / cfg.model / key
        info = {
            **cfg.state(),
            "sources": source.files,
            "training_universe": source.training_universe,
            "data_hashes": data_hashes,
            "metadata_hashes": metadata_hashes,
            "aggregation": (
                "(p5 + p20 + p60) / 3; all three required"
                if cfg.model == "cnn_mean"
                else None
            ),
            "Q1": "lowest scores",
            "Q5": "highest scores",
            "periods": len(result),
            "universe_policy": f"signal-date {cfg.universe}; normal status when available; no future membership filter; all means available saved scores only",
            "eligible_assets_per_signal": {
                str(date.date()): int(count) for date, count in eligible_counts.items()
            },
            "open_positions": len(extra_frames.get("open_positions", [])),
            "valuation_policy": (
                "carry last observed close for unavailable held quotes; mark unresolved holdings, never assume cash settlement"
                if cfg.execution == "actual" else "complete observed holding prices required"
            ),
            "result_status": (
                "provisional_unsettled_positions"
                if len(extra_frames.get("open_positions", [])) else "completed"
            ),
            "first_signal": str(result.index.min().date()),
            "last_exit": str(pd.to_datetime(result.exit_date).max().date()),
            "last_valuation": str(ledger["daily"].index[-1].date()),
            "date_policy": (
                "signal+lag entry; scheduled exits become pending until tradable; attempt terminal liquidation, retain unresolved positions"
                if cfg.execution == "actual" else (
                    f"start <= {cfg.rebalance} signal; signal+lag entry; next {cfg.rebalance} exit; last available date liquidates final partial period"
                    if cfg.rebalance != "trading_days" else
                    "start <= signal; exit <= end; inclusive; incomplete fixed-day periods excluded"
                )
            ),
            "returns": "close-to-close price returns; cash dividends not added",
            "execution_assumption": (
                "same-close signal and fill (lag=0), optimistic comparison"
                if cfg.lag == 0
                else "signal close observed before later trading-day close execution"
            ),
            "accounting": (
                "fractional shares; halted exits remain invested until tradable; new purchases use available cash; terminal holdings may remain unsettled"
                if cfg.execution == "actual" else
                "fractional fixed quantities; full liquidation per period; daily NAV = cash + sum(price * quantity)"
            ),
            "performance": "daily NAV; initial_cash baseline; volatility/sharpe use 252 observations per year, risk-free rate zero; CAGR uses calendar elapsed days",
        }
        if data_hashes != {
            kind.name: _hash(cfg.paths.file(kind))
            for kind in (*KINDS, *((Data.MARKET,) if "MARKET" in data_hashes else ()))
            if cfg.paths.file(kind).exists()
        } or metadata_hashes != {
            kind.name: _hash(cfg.paths.file(kind))
            for kind in (Data.MARKET, Data.STATUS)
            if cfg.paths.file(kind).exists()
        }:
            raise ValueError(
                "Backtest data changed during evaluation; no results published"
            )
        return Output.save(
            target,
            {
                "scores": scores,
                "returns": result,
                "equity": ledger["daily"] / cfg.initial_cash,
                "nav": ledger["daily"],
                "trades": ledger["trades"],
                "holdings": ledger["holdings"],
                "metrics": metrics,
                **extra_frames,
            },
            info,
        )
