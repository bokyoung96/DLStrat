from dataclasses import dataclass
from enum import Enum, unique
from pathlib import Path


@unique
class Data(str, Enum):
    RAW_CLOSE = "raw_close.csv"
    PRICE = "price.parquet"
    FEATURES = "features/features_price.parquet"
    UNIVERSE = "universe_k200.parquet"
    BENCHMARK = "benchmark.parquet"
    CAP = "mktcap.parquet"
    SECTOR = "sector.parquet"
    MARKET = "market.parquet"
    STATUS = "status.parquet"
    FLOAT_CAP = "float.parquet"
    SHARES = "shares.parquet"


@dataclass(frozen=True)
class Paths:
    data: Path
    out: Path = Path("out")

    def __post_init__(self):
        object.__setattr__(self, "data", Path(self.data).expanduser().resolve())
        object.__setattr__(self, "out", Path(self.out).expanduser().resolve())

    def file(self, kind: Data) -> Path:
        if not isinstance(kind, Data):
            raise TypeError("Use Data enum for data paths.")
        return self.data / kind.value

    def run(self, name: str) -> Path:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Run name must be a single directory name.")
        return self.out / name
