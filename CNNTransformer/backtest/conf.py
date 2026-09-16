import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path

from ..core.config_path import config_base
from ..core.path import Paths


@dataclass(frozen=True)
class BacktestConfig:
    data: str = "input/data"
    out: str = "out"
    scores: str | None = None
    model: str = "transformer"
    universe: str = "kospi200"
    execution: str = "strict"
    start: str | None = None
    end: str | None = None
    rebalance: str = "month_end"
    step: int = 20
    lag: int = 1
    buy_bps: float = 0.0
    sell_bps: float = 0.0
    initial_cash: float = 1_000_000.0
    _base: Path = field(default_factory=Path.cwd, repr=False, compare=False)

    def __post_init__(self):
        if self.universe not in ("kospi200", "kospi", "all"):
            raise ValueError("backtest universe must be kospi200, kospi or all")
        if self.execution not in ("strict", "actual"):
            raise ValueError("execution must be strict or actual")
        if (
            isinstance(self.initial_cash, bool)
            or not isinstance(self.initial_cash, (int, float))
            or not math.isfinite(self.initial_cash)
            or self.initial_cash <= 0
        ):
            raise ValueError("initial_cash must be finite and positive")
        if not isinstance(self.model, str) or self.model not in {
            "cnn",
            "cnn_mean",
            "transformer",
            "mfd",
        }:
            raise ValueError("model must be cnn, cnn_mean, transformer or mfd")
        if not isinstance(self.rebalance, str) or self.rebalance not in {
            "month_end",
            "week_end",
            "trading_days",
        }:
            raise ValueError("rebalance must be month_end, week_end or trading_days")
        for key in ("data", "out", "scores"):
            value = getattr(self, key)
            if key == "scores" and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty path string")
        for key in ("start", "end"):
            value = getattr(self, key)
            if value is None:
                continue
            if not isinstance(value, str) or not re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
            ):
                raise ValueError(f"{key} must be YYYY-MM-DD or null")
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"{key} must be a valid calendar date") from exc
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("start must be on or before end")
        for key, minimum in (("step", 1), ("lag", 0)):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        for key in ("buy_bps", "sell_bps"):
            value = getattr(self, key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value < 10000
            ):
                raise ValueError(f"{key} must be a finite number in [0, 10000)")

    @property
    def paths(self) -> Paths:
        return Paths(
            self._base / Path(self.data).expanduser(),
            self._base / Path(self.out).expanduser(),
        )

    def score_path(self, override: str | Path | None = None) -> Path:
        if override is not None:
            if not str(override).strip():
                raise ValueError("scores path must not be empty")
            return Path(override).expanduser().resolve()
        if self.scores is None:
            raise ValueError("Set scores in backtest.json or provide --scores")
        return (self._base / Path(self.scores).expanduser()).resolve()

    def state(self) -> dict:
        return {key: value for key, value in asdict(self).items() if key != "_base"}

    @classmethod
    def load(cls, path: str | Path) -> "BacktestConfig":
        path = Path(path).expanduser().resolve()
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("Backtest config must be a JSON object")
        allowed = {item.name for item in fields(cls)} - {"_base"}
        extra = raw.keys() - allowed
        if extra:
            raise ValueError(f"Unknown backtest config keys: {sorted(extra)}")
        return cls(**raw, _base=config_base(path))
