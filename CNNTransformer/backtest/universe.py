"""Investment eligibility from same-day metadata, separate from model tensors."""

import numpy as np
import pandas as pd

from ..core.path import Data
from ..data.read import Market


class Selection:
    """Apply configured signal-date membership and normal-trade status.

    Status recognizes the source's exact Korean values 정상 / 거래정지 only.
    Unknown/missing metadata for an otherwise eligible score is an error.
    Dates are never forward/backward filled; later suspension cannot change a
    historical signal. Execution-time tradability remains Backtest's concern.
    Optional metadata absent from an older snapshot imposes no extra filter.
    """

    def __init__(self, paths, universe="kospi200"):
        if universe not in ("kospi200", "kospi", "all"):
            raise ValueError("backtest universe must be kospi200, kospi or all")
        self.universe = universe
        self.paths = paths
        self.market = Market(paths)

    @staticmethod
    def _validate(frame, selected, known, name):
        bad = selected & ~known
        if bad.to_numpy().any():
            row, col = np.argwhere(bad.to_numpy())[0]
            date, asset = frame.index[row], frame.columns[col]
            value = frame.iloc[row, col]
            raise ValueError(
                f"{name}: missing or unknown metadata at {date} / {asset}: {value!r}; "
                "provide exact same-day metadata; no fill or text-decoding guesses"
            )

    def apply(self, scores: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(scores.index, pd.DatetimeIndex) or scores.index.hasnans:
            raise ValueError("Scores require valid signal dates")
        if not scores.index.is_unique or not scores.columns.is_unique:
            raise ValueError("Scores have duplicate dates or assets")
        candidates = scores.notna()
        if (candidates & ~np.isfinite(scores)).to_numpy().any():
            raise ValueError("Scores contain non-finite values")

        def aligned(kind):
            return self.market.frame(kind).reindex(
                index=scores.index, columns=scores.columns
            )

        selected = candidates.copy()
        if self.universe == "kospi200":
            membership = aligned(Data.UNIVERSE)
            self._validate(
                membership, candidates, membership.isin([True, False, 0, 1]), "universe"
            )
            selected &= membership.eq(1)
        if self.universe == "kospi" and not self.paths.file(Data.MARKET).exists():
            raise ValueError("kospi selection requires market.parquet")
        if self.universe != "all" and self.paths.file(Data.MARKET).exists():
            market = aligned(Data.MARKET)
            self._validate(market, selected, market.notna() & market.ne(""), "market")
            selected &= market.eq("KS")
        if self.paths.file(Data.STATUS).exists():
            status = aligned(Data.STATUS)
            self._validate(
                status, selected, status.isin(["정상", "거래정지"]), "status"
            )
            selected &= status.eq("정상")
        return scores.where(selected)
