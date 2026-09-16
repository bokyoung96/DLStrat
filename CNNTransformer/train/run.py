import gc
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.conf import Config
from ..core.path import Data
from ..data.cache import Cache, stamp
from ..data.panel import Panel, Scaler
from ..data.read import Market
from ..data.set import Charts, Index, Windows
from ..data.split import Fold
from ..data.store import KINDS, _hash
from ..mfd.score import MFD
from ..transformer.groups import FEATURE_ORDER
from .fit import Trainer, load
from .predict import Scores


class Run:
    """A saved-data experiment; heavy operations run only when explicitly called."""

    def __init__(self, cfg):
        if cfg.model == "cnn_mean":
            raise ValueError("Use Mean(cfg) for the three CNN experiments")
        self.cfg = cfg
        self.market = Market(cfg.paths)
        self.root = cfg.paths.run(cfg.tag)

    def _close(self, dates, assets):
        close = self.market.frame(Data.PRICE, "close", assets)
        if not close.index.equals(dates):
            raise ValueError("Price and input dates must match exactly")
        return close

    def _score_dates(self, dates, year, latest):
        mask = (
            np.ones(len(dates), dtype=bool)
            if latest
            else np.asarray(dates.year == year)
        )
        if self.cfg.score_start is not None:
            mask &= dates >= pd.Timestamp(self.cfg.score_start)
        if self.cfg.score_end is not None:
            mask &= dates <= pd.Timestamp(self.cfg.score_end)
        if latest and mask.any():
            mask &= dates == dates[mask].max()
        return mask

    def _cnn_labeled(self, cached):
        close = self._close(cached.dates, cached.assets).to_numpy(dtype=float)
        self._check_labels(cached, close)
        future = cached.ends + self.cfg.horizon
        good = future < len(cached.dates)
        rows = np.flatnonzero(good)
        targets = close[future[rows], cached.cols[rows]]
        known = np.isfinite(targets) & (targets >= 0)
        missing_labels = int((~known).sum())
        rows = rows[known]
        base = close[cached.ends[rows], cached.cols[rows]]
        target = close[future[rows], cached.cols[rows]]
        idx = Index(
            cached.dates,
            cached.assets,
            cached.ends[rows],
            cached.cols[rows],
            (target > base).astype(np.int64),
            missing_labels,
        )
        return idx, rows

    def _check_labels(self, candidates, close):
        """Do not silently censor missing training/validation outcome prices."""
        known_date = candidates.ends + self.cfg.horizon < len(candidates.dates)
        ends = candidates.ends[known_date]
        cols = candidates.cols[known_date]
        future = close[ends + self.cfg.horizon, cols]
        missing = ~np.isfinite(future) | (future < 0)
        for year in self.cfg.years:
            fold = Fold(year, self.cfg.train_years, self.cfg.validation)
            train, valid, _ = fold.masks(candidates.dates, ends, self.cfg.horizon)
            count = int((missing & (train | valid)).sum())
            if count:
                raise ValueError(
                    f"Fold {year}: {count} missing future label prices; resolve terminal prices before training, cannot censor survivors"
                )

    def train(self):
        if self.cfg.model == "mfd":
            raise ValueError(
                "MFD shares Transformer checkpoints. Train --model transformer, then score --model mfd."
            )
        source_hashes = {kind.name: _hash(self.cfg.paths.file(kind)) for kind in KINDS}
        if self.cfg.backbone == "cnn":
            images, cached = Cache(self.cfg).load()
            index, rows = self._cnn_labeled(cached)
            panel = None
        else:
            panel = self.market.panel()
            close = self._close(panel.dates, panel.assets)
            universe = self.market.frame(Data.UNIVERSE)
            candidates = Index.make(
                close,
                universe,
                panel.valid,
                self.cfg.lookback,
                self.cfg.horizon,
                labeled=False,
                min_valid=self.cfg.min_valid,
            )
            self._check_labels(candidates, close.to_numpy(dtype=float))
            index = Index.make(
                close,
                universe,
                panel.valid,
                self.cfg.lookback,
                self.cfg.horizon,
                min_valid=self.cfg.min_valid,
            )
        paths = []
        for year in self.cfg.years:
            fold = Fold(year, self.cfg.train_years, self.cfg.validation)
            train_mask, valid_mask, test_mask = fold.masks(
                index.dates, index.ends, self.cfg.horizon
            )
            start, cut, test_start = fold.bounds(index.dates)
            if not train_mask.any() or not valid_mask.any():
                raise ValueError(f"Fold {year} has no training/validation samples")
            metadata = {
                "year": year,
                "assets": index.assets.tolist(),
                "seen_assets": sorted(
                    set(index.assets[index.cols[train_mask]].tolist())
                ),
                "features": list(FEATURE_ORDER) if panel is not None else [],
                "source": stamp(self.cfg.paths),
                "data_hashes": source_hashes,
                "label": "close[t+horizon] > close[t]",
                "training_label_policy": "complete_outcomes",
                "missing_future_labels_all_dates": index.missing_labels,
                "train_start": str(start.date()),
                "validation_start": str(cut.date()),
                "test_start": str(test_start.date()),
                "train_signal_start": str(
                    index.dates[index.ends[train_mask]].min().date()
                ),
                "train_signal_end": str(
                    index.dates[index.ends[train_mask]].max().date()
                ),
                "train_label_end": str(
                    index.dates[index.ends[train_mask] + self.cfg.horizon].max().date()
                ),
                "validation_signal_start": str(
                    index.dates[index.ends[valid_mask]].min().date()
                ),
                "validation_signal_end": str(
                    index.dates[index.ends[valid_mask]].max().date()
                ),
                "validation_label_end": str(
                    index.dates[index.ends[valid_mask] + self.cfg.horizon].max().date()
                ),
                "counts": {
                    "train": int(train_mask.sum()),
                    "validation": int(valid_mask.sum()),
                    "test_labeled": int(test_mask.sum()),
                },
            }
            if not (
                metadata["train_label_end"] < metadata["validation_start"]
                and metadata["validation_label_end"] < metadata["test_start"]
            ):
                raise ValueError("Fold label boundary crossed; refusing training")
            if panel is not None:
                scaler = Scaler.fit(panel, fold.fit_mask(panel.dates))
                scaled = scaler.transform(panel)
                metadata["scaler"] = scaler.state()
                train = Windows(scaled, index.select(train_mask), self.cfg.lookback)
                valid = Windows(scaled, index.select(valid_mask), self.cfg.lookback)
            else:
                train = Charts(images, rows[train_mask], index.labels[train_mask])
                valid = Charts(images, rows[valid_mask], index.labels[valid_mask])
            checkpoint = self.root / str(year) / "model.pt"
            audit = {
                k: v
                for k, v in metadata.items()
                if k not in {"scaler", "assets", "features", "seen_assets"}
            }
            print(json.dumps(audit), flush=True)
            if checkpoint.exists():
                raise FileExistsError(
                    f"Checkpoint exists: {checkpoint}. Choose another output folder."
                )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".pending-", dir=checkpoint.parent
            ) as temporary:
                staged = Path(temporary) / "model.pt"
                Trainer(self.cfg).fit(train, valid, staged, metadata)
                if source_hashes != {
                    kind.name: _hash(self.cfg.paths.file(kind)) for kind in KINDS
                }:
                    raise ValueError("Training data changed; no checkpoint published")
                if checkpoint.exists():
                    raise FileExistsError(f"Checkpoint exists: {checkpoint}")
                os.replace(staged.with_suffix(".json"), checkpoint.with_suffix(".json"))
                os.rename(staged, checkpoint)
            paths.append(checkpoint)
            checkpoint.with_name("audit.json").write_text(json.dumps(audit, indent=2))
            del train, valid
            if panel is not None:
                del scaled, scaler
            gc.collect()
        return paths

    def score(self, year, *, latest=False):
        checkpoint = self.root / str(year) / "model.pt"
        source_hashes = {kind.name: _hash(self.cfg.paths.file(kind)) for kind in KINDS}
        checkpoint_hash = _hash(checkpoint)
        model, info = load(checkpoint, self.cfg.device)
        if info.get("training_label_policy") != "complete_outcomes":
            raise ValueError(
                "Checkpoint predates complete-outcome validation; retrain before scoring"
            )
        saved = Config.from_checkpoint(info["config"])
        if (
            saved.backbone != self.cfg.backbone
            or saved.window != self.cfg.window
            or saved.horizon != self.cfg.horizon
        ):
            raise ValueError("Checkpoint and requested experiment differ")
        cfg = replace(
            saved,
            data=self.cfg.data,
            out=self.cfg.out,
            _base=self.cfg._base,
            model=self.cfg.model,
            device=self.cfg.device,
            batch=self.cfg.batch,
            keep=self.cfg.keep,
        )
        if cfg.backbone == "cnn":
            images, index = Cache(cfg).load()
            allowed = np.isin(index.assets[index.cols], info["seen_assets"])
            date_mask = self._score_dates(index.dates, year, latest)[index.ends]
            select = allowed & np.asarray(date_mask)
            selected = index.select(select)
            dataset = Charts(images, np.flatnonzero(select), selected.labels)
        else:
            panel = self.market.panel()
            positions = {asset: i for i, asset in enumerate(panel.assets)}
            missing = set(info["assets"]) - positions.keys()
            if missing:
                raise ValueError(
                    f"Snapshot lost checkpoint assets: {sorted(missing)[:5]}"
                )
            columns = [positions[asset] for asset in info["assets"]]
            panel = Panel(
                panel.dates,
                np.asarray(info["assets"]),
                panel.values[:, columns],
                panel.valid[:, columns],
                panel.universe[:, columns],
            )
            index = Index.make(
                self._close(panel.dates, panel.assets),
                self.market.frame(Data.UNIVERSE),
                panel.valid,
                cfg.lookback,
                cfg.horizon,
                labeled=False,
                min_valid=cfg.min_valid,
            )
            mask = self._score_dates(index.dates, year, latest)[index.ends]
            mask &= np.isin(index.assets[index.cols], info["seen_assets"])
            selected = index.select(np.asarray(mask))
            panel = Scaler.from_state(info["scaler"]).transform(panel)
            dataset = Windows(panel, selected, cfg.lookback)
        if not len(selected):
            raise ValueError("No eligible inference samples for selected year/date")
        if selected.dates[selected.ends].min().isoformat() < info["test_start"]:
            raise ValueError("Cannot score a pre-evaluation date with this checkpoint")
        values = Scores(model, cfg.device, cfg.batch).predict(
            dataset, views=cfg.model == "mfd"
        )
        frames = {name: Scores.frame(selected, value) for name, value in values.items()}
        if cfg.model == "mfd":
            frames.update(
                MFD(keep=cfg.keep).compute(frames, self.market.frame(Data.UNIVERSE))
            )
        name = f"mfd_{cfg.keep:g}" if cfg.model == "mfd" else cfg.model
        root = self.root / str(year) / ("latest" if latest else "scores")
        if latest:
            root = root / str(selected.dates[selected.ends].max().date())
        root = root / name
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(
                f"Scores already exist: {root}. Choose a new output folder to replace a run."
            )
        if source_hashes != {
            kind.name: _hash(cfg.paths.file(kind)) for kind in KINDS
        } or checkpoint_hash != _hash(checkpoint):
            raise ValueError(
                "Source data or checkpoint changed during scoring; no scores published"
            )
        report = {
            "schema": 2,
            "model": cfg.model,
            "window": cfg.window,
            "horizon": cfg.horizon,
            "test_start": info["test_start"],
            "training_label_policy": info["training_label_policy"],
            "data_hashes": source_hashes,
            "checkpoint_hash": checkpoint_hash,
            "checkpoint": str(checkpoint.resolve()),
            "first_signal": str(selected.dates[selected.ends].min().date()),
            "last_signal": str(selected.dates[selected.ends].max().date()),
            "samples": len(selected),
            "keep": cfg.keep if cfg.model == "mfd" else None,
            "source_changed": stamp(cfg.paths) != info["source"],
            "score_start": self.cfg.score_start,
            "score_end": self.cfg.score_end,
            "normalization": "saved checkpoint statistics; never refitted",
        }
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".pending-", dir=root.parent
        ) as temporary:
            staged = Path(temporary) / "scores"
            staged.mkdir()
            for name, frame in frames.items():
                frame.to_parquet(staged / f"{name}.parquet")
            (staged / "info.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            if root.exists():
                raise FileExistsError(f"Scores already exist: {root}")
            os.rename(staged, root)
        return root / ("final.parquet" if cfg.model == "mfd" else "full.parquet")
