import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path

from .config_path import config_base
from .path import Paths


@dataclass(frozen=True)
class Config:
    data: str = "input"
    out: str = "out"
    model: str = "transformer"
    device: str = "auto"
    lookback: int = 60
    horizon: int = 20
    cnn_window: int = 20
    d_model: int = 64
    heads: int = 4
    layers: int = 3
    ff: int = 128
    drop: float = 0.1
    train_years: int = 7
    validation: float = 0.2
    years: tuple[int, ...] = tuple(range(2020, 2027))
    batch: int = 64
    epochs: int = 10
    patience: int = 3
    lr: float = 0.0001
    seed: int = 42
    workers: int = 0
    min_valid: float = 0.95
    keep: float = 0.8
    training_universe: str = "kospi200"
    score_start: str | None = None
    score_end: str | None = None
    _base: Path = field(default_factory=Path.cwd, repr=False, compare=False)

    def __post_init__(self):
        for key in ("score_start", "score_end"):
            value = getattr(self, key)
            if value is not None:
                if not isinstance(value, str) or not re.fullmatch(
                    r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
                ):
                    raise ValueError(f"{key} must be YYYY-MM-DD or null")
                date.fromisoformat(value)
        if (
            self.score_start is not None
            and self.score_end is not None
            and self.score_start > self.score_end
        ):
            raise ValueError("score_start must be on or before score_end")
        object.__setattr__(self, "years", tuple(self.years))
        if self.model not in {"cnn", "cnn_mean", "transformer", "mfd"}:
            raise ValueError("model must be cnn, cnn_mean, transformer or mfd")
        if self.device not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError("device must be auto, cpu, mps or cuda")
        if self.training_universe not in {"kospi200", "kospi"}:
            raise ValueError("training_universe must be kospi200 or kospi")
        if self.cnn_window not in {5, 20, 60}:
            raise ValueError("cnn_window must be 5, 20 or 60")
        for key in (
            "lookback",
            "horizon",
            "heads",
            "layers",
            "ff",
            "train_years",
            "batch",
            "epochs",
            "patience",
        ):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.d_model not in {64, 128} or self.d_model % self.heads:
            raise ValueError("d_model must be 64 or 128 and divisible by heads")
        if not 0 < self.validation < 1 or not 0 < self.min_valid <= 1:
            raise ValueError("validation must be (0,1), min_valid (0,1]")
        if not 0 <= self.keep <= 1 or not 0 <= self.drop < 1:
            raise ValueError("invalid keep or dropout")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")
        if self.workers != 0:
            raise ValueError(
                "workers must be 0: datasets share a memory-mapped panel on Mac/Windows"
            )
        if not self.years or len(set(self.years)) != len(self.years):
            raise ValueError("years must be nonempty and unique")

    @property
    def paths(self) -> Paths:
        return Paths(
            self._base / Path(self.data).expanduser(),
            self._base / Path(self.out).expanduser(),
        )

    @property
    def backbone(self) -> str:
        return "cnn" if self.model in {"cnn", "cnn_mean"} else "transformer"

    @property
    def window(self) -> int:
        return self.cnn_window if self.backbone == "cnn" else self.lookback

    @property
    def tag(self) -> str:
        if self.model == "cnn_mean":
            base = f"cnn_mean_{self.horizon}"
        else:
            base = f"{self.backbone}_{self.window}_{self.horizon}"
        if self.training_universe == "kospi200":
            return base
        return f"{base}_{self.training_universe}"

    def state(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "_base"}

    @classmethod
    def from_checkpoint(cls, values):
        """Old checkpoints carried execution costs that do not affect the model."""
        old_keys = {"step", "lag", "buy_bps", "sell_bps"}
        return cls(**{k: v for k, v in values.items() if k not in old_keys})

    @classmethod
    def load(cls, path: Path | str) -> "Config":
        path = Path(path).expanduser().resolve()
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        allowed = {f.name for f in fields(cls)} - {"_base"}
        extra = raw.keys() - allowed
        if extra:
            raise ValueError(f"Unknown config keys: {sorted(extra)}")
        return cls(**raw, _base=config_base(path))
