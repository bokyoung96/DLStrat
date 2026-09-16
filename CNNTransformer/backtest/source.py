"""Resolve saved model probabilities without training during a backtest."""

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype

from ..cnn.mean import Mean
from ..core.config_path import config_path
from ..core.conf import Config


class Source:
    def __init__(self, cfg):
        self.cfg = cfg
        self.files: dict[str, str] = {}
        self.data_hashes: dict[str, str] | None = None
        self.horizon: int | None = None
        self.training_universe = None

    def read(self, path, model, *, window=None, horizon=None):
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved scores: {path}. Run score first.")
        score_hash = Mean._hash(path)
        manifest = path.with_name("info.json")
        manifest_hash = Mean._hash(manifest) if manifest.is_file() else None
        frame = pd.read_parquet(path)
        info = Mean.provenance(path, frame, model, window=window, horizon=horizon)
        if Mean._hash(path) != score_hash or Mean._hash(manifest) != manifest_hash:
            raise ValueError("Score files changed while reading")
        if self.data_hashes is not None and info["data_hashes"] != self.data_hashes:
            raise ValueError("Saved scores use different data snapshots")
        if self.horizon is not None and info["horizon"] != self.horizon:
            raise ValueError("Saved scores use different horizons")
        training_universe = info.get("training_universe", "kospi200")
        if training_universe not in ("kospi", "kospi200"):
            raise ValueError("Unknown score training universe")
        if self.training_universe is not None and self.training_universe != training_universe:
            raise ValueError("Saved scores use different training universes")
        self.training_universe = training_universe
        self.data_hashes = info["data_hashes"]
        self.horizon = info["horizon"]
        if (
            not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.hasnans
            or not frame.index.is_unique
            or not frame.columns.is_unique
        ):
            raise ValueError(f"Invalid score dates or assets: {path}")
        if not all(
            is_numeric_dtype(dtype) and not is_complex_dtype(dtype)
            for dtype in frame.dtypes
        ):
            raise ValueError(f"Scores must be real numeric probabilities: {path}")
        values = frame.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Scores must be probabilities in [0, 1]: {path}")
        self.files[str(path.resolve())] = score_hash
        self.files[str(manifest.resolve())] = str(manifest_hash)
        return frame.sort_index()

    @staticmethod
    def path(cfg, year):
        name = f"mfd_{cfg.keep:g}" if cfg.model == "mfd" else cfg.model
        file = "final.parquet" if cfg.model == "mfd" else "full.parquet"
        return cfg.paths.run(cfg.tag) / str(year) / "scores" / name / file

    def load(self, override=None):
        self.files = {}
        self.data_hashes = None
        self.horizon = None
        self.training_universe = None
        if isinstance(override, (list, tuple)):
            if not override:
                raise ValueError("No yearly score files")
            import json

            frames = []
            for path in override:
                frame = self.read(path, self.cfg.model)
                info = json.loads(
                    path.with_name("info.json").read_text(encoding="utf-8-sig")
                )
                year = pd.Timestamp(info["test_start"]).year
                if not (frame.index.year == year).all():
                    raise ValueError(
                        "Score dates differ from checkpoint evaluation year"
                    )
                frames.append(frame)
            combined = pd.concat(frames).sort_index()
            if not combined.index.is_unique:
                raise ValueError("Overlapping evaluation years in saved scores")
            return combined
        if override is not None or self.cfg.scores is not None:
            return self.read(self.cfg.score_path(override), self.cfg.model)
        path = config_path(self.cfg._base, f"{self.cfg.model}.json")
        model_cfg = Config.load(path)
        if model_cfg.model != self.cfg.model:
            raise ValueError(f"Model setting does not match {self.cfg.model}: {path}")
        frames = []
        for year in model_cfg.years:
            if self.cfg.start is not None and year < pd.Timestamp(self.cfg.start).year:
                continue
            if self.cfg.end is not None and year > pd.Timestamp(self.cfg.end).year:
                continue
            if model_cfg.model == "cnn_mean":
                frame = Mean.combine(
                    {
                        window: self.read(
                            self.path(
                                replace(model_cfg, model="cnn", cnn_window=window), year
                            ),
                            "cnn",
                            window=window,
                            horizon=model_cfg.horizon,
                        )
                        for window in Mean.windows
                    }
                )
            else:
                frame = self.read(
                    self.path(model_cfg, year),
                    model_cfg.model,
                    window=model_cfg.window,
                    horizon=model_cfg.horizon,
                )
            if (frame.index.year != year).any():
                raise ValueError(
                    f"Saved scores contain dates outside evaluation year {year}"
                )
            if model_cfg.score_start is not None:
                frame = frame.loc[frame.index >= pd.Timestamp(model_cfg.score_start)]
            if model_cfg.score_end is not None:
                frame = frame.loc[frame.index <= pd.Timestamp(model_cfg.score_end)]
            frames.append(frame)
        if not frames:
            raise ValueError("No configured evaluation years within start/end")
        result = pd.concat(frames).sort_index()
        if not result.index.is_unique:
            raise ValueError("Overlapping evaluation years in saved scores")
        return result
