import hashlib
import json
import os

import numpy as np
import pandas as pd

from ..cnn.image import Images
from ..core.path import Data
from .read import Market
from .set import Index
from .store import KINDS, _hash


def universe_kinds(name):
    if name == "kospi200":
        return (Data.UNIVERSE,)
    if name == "kospi":
        return (Data.MARKET,)
    raise ValueError("universe must be kospi200 or kospi")


def source_kinds(cfg):
    result = list(KINDS)
    for kind in universe_kinds(cfg.training_universe):
        if kind not in result:
            result.append(kind)
    return tuple(result)


def stamp(paths, kinds=(Data.PRICE, Data.FEATURES, Data.UNIVERSE, Data.RAW_CLOSE)):
    """Cheap change detection; staged snapshots also carry full SHA256 hashes."""
    result = {}
    for kind in kinds:
        stat = paths.file(kind).stat()
        result[kind.name] = {"bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
    return result


class Cache:
    def __init__(self, cfg):
        self.cfg = cfg
        root = cfg.paths.out / "images"
        if cfg.training_universe != "kospi200":
            root = root / cfg.training_universe
        self.root = root / str(cfg.cnn_window)

    def signature(self):
        raw = {
            "version": 3,
            "window": self.cfg.cnn_window,
            "source": {
                kind.name: _hash(self.cfg.paths.file(kind))
                for kind in (Data.PRICE, *universe_kinds(self.cfg.training_universe))
            },
        }
        if self.cfg.training_universe != "kospi200":
            raw.update(version=4, training_universe=self.cfg.training_universe)
        return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()

    def load(self):
        info = self.root / "info.json"
        if not info.exists():
            raise FileNotFoundError(
                "Image cache missing. Run: python run.py images --model cnn"
            )
        metadata = json.loads(info.read_text())
        if metadata["signature"] != self.signature():
            raise ValueError(
                "Image cache belongs to different source data. Regenerate images."
            )
        images = np.load(self.root / "images.npy", mmap_mode="r", allow_pickle=False)
        with np.load(self.root / "index.npz", allow_pickle=False) as idx:
            index = Index(
                pd.DatetimeIndex(idx["dates"]),
                idx["assets"],
                idx["ends"],
                idx["cols"],
                idx["labels"],
            )
        if len(images) != len(index):
            raise ValueError("Incomplete image cache")
        return images, index

    def build(self):
        source_signature = self.signature()
        market = Market(self.cfg.paths)
        universe = market.universe(self.cfg.training_universe)
        assets = sorted(universe.columns[universe.fillna(False).astype(bool).any()])
        frames = {
            key: market.frame(Data.PRICE, key, assets)
            for key in ("open", "high", "low", "close", "volume")
        }
        close = frames["close"]
        valid = np.ones(close.shape, dtype=bool)
        for key, frame in frames.items():
            if not frame.index.equals(close.index):
                raise ValueError("OHLCV dates differ")
            arr = frame.to_numpy(dtype=float)
            valid &= np.isfinite(arr) & ((arr >= 0) if key == "volume" else (arr > 0))
        index = Index.make(
            close,
            universe,
            valid,
            2 * self.cfg.cnn_window - 1,
            self.cfg.horizon,
            labeled=False,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        # The manifest is written last; interrupted builds are never treated as complete.
        manifest = self.root / "info.json"
        manifest.unlink(missing_ok=True)
        height = {5: 32, 20: 64, 60: 96}[self.cfg.cnn_window]
        temp = self.root / "images.tmp.npy"
        image_map = np.lib.format.open_memmap(
            temp,
            mode="w+",
            dtype=np.uint8,
            shape=(len(index), height, self.cfg.cnn_window * 3),
        )
        renderer = Images()
        arrays = {key: frame.to_numpy() for key, frame in frames.items()}
        for row, (end, col) in enumerate(zip(index.ends, index.cols)):
            start = end + 1 - (2 * self.cfg.cnn_window - 1)
            sample = pd.DataFrame(
                {key: arr[start : end + 1, col] for key, arr in arrays.items()}
            )
            image_map[row] = renderer.render(sample, self.cfg.cnn_window)
            if row % 10000 == 0:
                print(f"images {row:,}/{len(index):,}", flush=True)
        image_map.flush()
        del image_map
        if self.signature() != source_signature:
            temp.unlink(missing_ok=True)
            raise ValueError(
                "Source changed during image rendering; regenerate after update completes"
            )
        os.replace(temp, self.root / "images.npy")
        np.savez(
            self.root / "index.npz",
            dates=index.dates.to_numpy(),
            assets=index.assets,
            ends=index.ends,
            cols=index.cols,
            labels=index.labels,
        )
        manifest.write_text(
            json.dumps({"signature": source_signature, "count": len(index)})
        )
        return self.root
