import hashlib
import json
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype


class Mean:
    """Equal-weight probabilities from 5, 20 and 60-day CNNs at one horizon."""

    windows = (5, 20, 60)

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def provenance(path, frame, model, *, window=None, horizon=None):
        """Reject untracked or future-trained saved probabilities, without path dependencies."""
        manifest = path.with_name("info.json")
        if not manifest.is_file():
            raise ValueError(
                f"Missing score provenance manifest: {manifest}; regenerate scores"
            )
        manifest_hash = Mean._hash(manifest)
        info = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(info, dict) or info.get("schema") != 2:
            raise ValueError(
                f"Unsupported score provenance manifest: {manifest}; regenerate scores"
            )
        if info.get("model") != model:
            raise ValueError(f"Score model does not match {model}: {path}")
        if info.get("training_label_policy") != "observed_outcomes":
            raise ValueError(f"Unverified training label policy: {path}; retrain")
        hashes = info.get("data_hashes")

        def valid_hash(value):
            return (
                isinstance(value, str)
                and re.fullmatch(r"[0-9a-f]{64}", value) is not None
            )

        if (
            not isinstance(hashes, dict)
            or not hashes
            or not all(
                isinstance(key, str) and valid_hash(value)
                for key, value in hashes.items()
            )
            or not valid_hash(info.get("checkpoint_hash"))
        ):
            raise ValueError(f"Invalid score provenance hashes: {path}")
        if (
            not isinstance(info.get("horizon"), int)
            or isinstance(info["horizon"], bool)
            or info["horizon"] <= 0
        ):
            raise ValueError(f"Invalid score horizon: {path}")
        if horizon is not None and info["horizon"] != horizon:
            raise ValueError(f"Score horizon does not match {horizon}: {path}")
        if model != "cnn_mean" and (
            not isinstance(info.get("window"), int)
            or isinstance(info["window"], bool)
            or info["window"] <= 0
        ):
            raise ValueError(f"Invalid score window: {path}")
        if window is not None and info.get("window") != window:
            raise ValueError(f"Score window does not match {window}: {path}")
        if (
            not isinstance(frame.index, pd.DatetimeIndex)
            or frame.empty
            or frame.index.hasnans
        ):
            raise ValueError(f"Invalid score dates for provenance: {path}")
        cutoff = info.get("test_start")
        if not isinstance(cutoff, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", cutoff
        ):
            raise ValueError(f"Invalid training cutoff: {path}")
        try:
            cutoff_date = pd.Timestamp(cutoff)
            valid_cutoff = cutoff_date <= frame.index.min()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid training cutoff: {path}") from exc
        if not valid_cutoff:
            raise ValueError(f"Scores precede checkpoint evaluation cutoff: {path}")
        if Mean._hash(manifest) != manifest_hash:
            raise ValueError(f"Score manifest changed while reading: {manifest}")
        return info

    @staticmethod
    def combine(frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
        if set(frames) != set(Mean.windows):
            raise ValueError("CNN mean requires exactly windows 5, 20 and 60")
        checked = []
        for window in Mean.windows:
            frame = frames[window]
            if (
                not isinstance(frame.index, pd.DatetimeIndex)
                or frame.index.hasnans
                or not frame.index.is_unique
                or not frame.columns.is_unique
                or frame.columns.hasnans
            ):
                raise ValueError(f"Invalid score dates/assets for CNN {window}")
            if not all(
                is_numeric_dtype(dtype) and not is_complex_dtype(dtype)
                for dtype in frame.dtypes
            ):
                raise ValueError(f"CNN {window} probabilities must be numeric")
            values = frame.to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"CNN {window} probabilities must be in [0, 1]")
            checked.append(
                pd.DataFrame(values, index=frame.index, columns=frame.columns)
            )
        # DataFrame addition uses outer alignment and propagates every missing vote.
        result = (checked[0] + checked[1] + checked[2]) / 3.0
        result = result.sort_index().sort_index(axis=1)
        if not np.isfinite(result.to_numpy()).any():
            raise ValueError("No dates/assets have all three CNN probabilities")
        return result

    def images(self) -> list[Path]:
        from ..data.cache import Cache

        return [
            Cache(replace(self.cfg, model="cnn", cnn_window=window)).build()
            for window in self.windows
        ]

    def train(self) -> list[Path]:
        from ..train.run import Run

        paths = []
        for window in self.windows:
            paths.extend(Run(replace(self.cfg, model="cnn", cnn_window=window)).train())
        return paths

    def score(self, year: int, *, latest: bool = False) -> Path:
        from ..train.run import Run

        root = self.cfg.paths.run(self.cfg.tag) / str(year)
        if not latest:
            self._available(root / "scores" / "cnn_mean")
        frames = {}
        sources = {}
        metadata: list[dict] = []
        for window in self.windows:
            cfg = replace(self.cfg, model="cnn", cnn_window=window)
            path = (
                cfg.paths.run(cfg.tag) / str(year) / "scores" / "cnn" / "full.parquet"
            )
            reused = not latest and path.is_file()
            if not reused:
                path = Run(cfg).score(year, latest=latest)
            score_hash = self._hash(path)
            manifest_hash = (
                self._hash(path.with_name("info.json"))
                if path.with_name("info.json").is_file()
                else None
            )
            frame = pd.read_parquet(path)
            info = self.provenance(
                path, frame, "cnn", window=window, horizon=self.cfg.horizon
            )
            if (
                self._hash(path) != score_hash
                or self._hash(path.with_name("info.json")) != manifest_hash
            ):
                raise ValueError("CNN score files changed while reading")
            if metadata and info["data_hashes"] != metadata[0]["data_hashes"]:
                raise ValueError("CNN scores use different data snapshots")
            if metadata and info.get("training_universe", "kospi200") != metadata[
                0
            ].get("training_universe", "kospi200"):
                raise ValueError("CNN scores use different training universes")
            metadata.append(info)
            if not latest and (
                not isinstance(frame.index, pd.DatetimeIndex)
                or not (frame.index.year == year).all()
            ):
                raise ValueError(f"CNN {window} scores do not belong to year {year}")
            frames[window] = frame
            if self.cfg.score_start is not None:
                frames[window] = frames[window].loc[
                    frames[window].index >= pd.Timestamp(self.cfg.score_start)
                ]
            if self.cfg.score_end is not None:
                frames[window] = frames[window].loc[
                    frames[window].index <= pd.Timestamp(self.cfg.score_end)
                ]
            sources[str(window)] = {
                "path": str(path.resolve()),
                "sha256": score_hash,
                "manifest_hash": manifest_hash,
                "reused": reused,
                "checkpoint_hash": info["checkpoint_hash"],
            }
        result = self.combine(frames)
        if latest:
            dates = [frame.index.max() for frame in frames.values()]
            if len(set(dates)) != 1:
                raise ValueError("Latest CNN score dates must match")
            result = result.loc[[dates[0]]]
            if not np.isfinite(result.to_numpy()).any():
                raise ValueError("Latest date has no complete CNN probabilities")
            root = root / "latest" / str(dates[0].date()) / "cnn_mean"
        else:
            root = root / "scores" / "cnn_mean"
        self._available(root)
        report = {
            "schema": 2,
            "model": "cnn_mean",
            "test_start": max(info["test_start"] for info in metadata),
            "data_hashes": metadata[0]["data_hashes"],
            "checkpoint_hash": hashlib.sha256(
                json.dumps([info["checkpoint_hash"] for info in metadata]).encode()
            ).hexdigest(),
            "training_label_policy": "observed_outcomes",
            "training_universe": metadata[0].get("training_universe", "kospi200"),
            "windows": list(self.windows),
            "weights": [1 / 3] * 3,
            "horizon": self.cfg.horizon,
            "score_start": self.cfg.score_start,
            "score_end": self.cfg.score_end,
            "sources": sources,
            "missing": "All three probabilities required; no skipna averaging",
            "first_signal": str(result.index.min().date()),
            "last_signal": str(result.index.max().date()),
            "samples": int(np.isfinite(result.to_numpy()).sum()),
        }
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".pending-", dir=root.parent
        ) as temporary:
            staged = Path(temporary) / "scores"
            staged.mkdir()
            result.to_parquet(staged / "full.parquet")
            (staged / "info.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            if root.exists():
                raise FileExistsError(f"Scores already exist: {root}")
            os.rename(staged, root)
        return root / "full.parquet"

    @staticmethod
    def _available(root: Path):
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(
                f"Scores already exist: {root}. Choose a new output folder."
            )

    @staticmethod
    def _hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
