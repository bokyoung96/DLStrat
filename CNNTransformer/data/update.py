"""Build portable, immutable snapshots from QW Auto Refresh CSV exports."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..core.config_path import config_base
from ..core.path import Data, Paths
from .features import Features
from .raw import Raw
from .store import Snapshot, _hash


class Refresh:
    VERSION = "qw-4"
    REQUIRED = (
        "qw_adj_c.csv",
        "qw_adj_o.csv",
        "qw_adj_h.csv",
        "qw_adj_l.csv",
        "qw_v.csv",
        "qw_mktcap.csv",
        "qw_c.csv",
        "qw_k200_yn.csv",
        "qw_mkt_typ.csv",
    )
    AUX = {
        Data.MARKET: ("qw_mkt_typ.csv", False),
        Data.STATUS: ("qw_trs_ban.csv", False),
        Data.SECTOR: ("qw_wics_sec_big.csv", False),
        Data.FLOAT_CAP: ("qw_mktcap_flt.csv", True),
        Data.SHARES: ("qw_sha_out.csv", True),
    }

    def __init__(self, source):
        self.source = Path(source).expanduser().resolve()

    def _inputs(self):
        names = list(self.REQUIRED)
        names += [
            name for name, _ in self.AUX.values() if (self.source / name).exists()
        ]
        benchmark = self.benchmark()
        if benchmark is not None:
            names.append(benchmark.name)
        return {name: _hash(self.source / name) for name in sorted(set(names))}

    def benchmark(self):
        # The spreadsheet is the QW output; parquet is only a legacy fallback.
        for name in ("qw_BM.xlsx", "qw_BM.parquet"):
            path = self.source / name
            if path.exists():
                return path
        return None

    def _verify(self, target, inputs):
        report = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if report.get("version") != self.VERSION or report.get("inputs") != inputs:
            raise ValueError(f"{target}: manifest source/version mismatch")
        required = {Data.PRICE, Data.FEATURES, Data.UNIVERSE, Data.RAW_CLOSE}
        required.update(kind for kind, (name, _) in self.AUX.items() if name in inputs)
        if "qw_BM.parquet" in inputs or "qw_BM.xlsx" in inputs:
            required.add(Data.BENCHMARK)
        for kind in required:
            entry = report.get("files", {}).get(kind.name.lower(), {})
            if entry.get("destination") != kind.value or not entry.get("sha256"):
                raise ValueError(f"{target}: manifest missing file/hash: {kind.name}")
        for entry in report["files"].values():
            if _hash(target / entry["destination"]) != entry["sha256"]:
                raise ValueError(f"{target}: snapshot hash mismatch")
        return target

    def build(self, destination, current=None):
        import hashlib

        inputs = self._inputs()
        if current is not None:
            current = Path(current).resolve()
            manifest = current / "manifest.json"
            if manifest.exists():
                previous = json.loads(manifest.read_text(encoding="utf-8"))
                if (
                    previous.get("version") == self.VERSION
                    and previous.get("inputs") == inputs
                ):
                    return self._verify(current, inputs)
        key = hashlib.sha256(
            json.dumps([self.VERSION, inputs], sort_keys=True).encode()
        ).hexdigest()[:12]
        parent = Path(destination).expanduser().resolve()
        target = parent / f"qw-{key}"
        if target.exists():
            return self._verify(target, inputs)
        raw = Raw(self.source, quarantine=True)
        price = raw.price()
        close = price["close"]
        raw_close = raw.frame("qw_c.csv", numeric=True)
        universe = raw.frame("qw_k200_yn.csv", numeric=True)
        if not universe.index.equals(close.index) or not universe.columns.equals(
            close.columns
        ):
            raise ValueError("K200 and price dates/assets must match exactly")
        known = universe.to_numpy()
        if not np.isin(known[~np.isnan(known)], [0, 1]).all():
            raise ValueError("K200 must contain only 0, 1 or missing")
        warnings = []
        invalid_ohlc = (
            (price["high"] < price["low"])
            | (price["open"] > price["high"])
            | (price["open"] < price["low"])
            | (close > price["high"])
            | (close < price["low"])
        )
        quality = {
            "inconsistent_ohlc": int(invalid_ohlc.to_numpy().sum()),
            "negative_market_cap": int((price["mcap"] < 0).to_numpy().sum()),
            "zero_market_cap": int((price["mcap"] == 0).to_numpy().sum()),
        }
        if quality["inconsistent_ohlc"]:
            warnings.append(
                f"Inconsistent OHLC bars: {quality['inconsistent_ohlc']}; source values retained, supplier correction required before relying on affected samples."
            )
        if quality["negative_market_cap"] or quality["zero_market_cap"]:
            warnings.append(
                f"Nonpositive market cap: {quality['negative_market_cap']} negative, {quality['zero_market_cap']} zero; turnover treats these as missing."
            )
        if universe.isna().any().any():
            warnings.append(
                "Missing K200 flags are preserved; investment excludes unknown membership."
            )
        latest_count = int(universe.iloc[-1].eq(1).sum())
        if latest_count != 200:
            warnings.append(
                f"Latest K200 membership count is {latest_count}, not 200; source retained unchanged."
            )
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".qw-", dir=parent) as staging:
            temp = Path(staging)
            (temp / "features").mkdir()
            panel = pd.concat(price, axis=1)
            panel.columns = panel.columns.map(str)
            panel.to_parquet(temp / Data.PRICE.value)
            del panel
            raw_close.to_csv(temp / Data.RAW_CLOSE.value)
            universe.to_parquet(temp / Data.UNIVERSE.value)
            # Compute with complete histories, but bound temporary memory by asset chunks.
            arrays, names = [], []
            for start in range(0, len(close.columns), 32):
                assets = close.columns[start : start + 32]
                frame = Features().build(
                    {k: v[assets] for k, v in price.items()}, raw_close[assets]
                )
                for name in frame:
                    names.append(str(name))
                    arrays.append(
                        pa.array(
                            frame[name].to_numpy(dtype=np.float32), from_pandas=True
                        )
                    )
            index = close.index.copy()
            index.name = "date"
            empty = pd.DataFrame(
                columns=names, index=pd.DatetimeIndex([], name="date"), dtype=np.float32
            )
            metadata = pa.Table.from_pandas(empty).schema.metadata
            arrays.append(pa.array(index))
            table = pa.Table.from_arrays(
                arrays, names=names + ["date"]
            ).replace_schema_metadata(metadata)
            pq.write_table(table, temp / Data.FEATURES.value)
            del arrays, table, frame
            for kind, (filename, numeric) in self.AUX.items():
                if not (self.source / filename).exists():
                    warnings.append(f"Missing optional source: {filename}")
                    continue
                frame = raw.frame(filename, numeric=numeric)
                frame.to_parquet(temp / kind.value)
                if frame.index.max() < close.index.max():
                    warnings.append(
                        f"{filename}: ends {frame.index.max().date()}, price ends {close.index.max().date()}; no forward fill."
                    )
                if kind is Data.STATUS:
                    values = set(frame.stack().astype(str).unique())
                    unexpected = values - {"정상", "거래정지"}
                    if unexpected:
                        warnings.append(
                            f"Trade status has unrecognized values: {sorted(unexpected)}; automatic status filtering must fail on unknown values."
                        )
            bm = self.benchmark()
            if bm is not None:
                if bm.suffix == ".xlsx":
                    from .excel import Excel

                    frame = Excel(bm).frame()
                else:
                    frame = pd.read_parquet(bm)
                if (
                    not isinstance(frame.index, pd.DatetimeIndex)
                    or frame.index.has_duplicates
                    or frame.index.hasnans
                ):
                    raise ValueError("Benchmark needs a unique date index")
                frame.sort_index().to_parquet(temp / Data.BENCHMARK.value)
            else:
                warnings.append(
                    "Missing optional source: qw_BM.xlsx (legacy qw_BM.parquet also absent)"
                )
            if self._inputs() != inputs:
                raise ValueError(
                    "QW source changed during refresh; retry after export completes"
                )
            if raw.excluded:
                warnings.append(
                    "Unnamed trailing export columns excluded; original CSV files retained. See excluded_columns and inputs hashes."
                )
            report = Snapshot(Paths(temp)).inspect()
            report.update(
                version=self.VERSION,
                source=str(self.source),
                inputs=inputs,
                warnings=warnings,
                latest_k200_count=latest_count,
                quality=quality,
                excluded_columns=raw.excluded,
            )
            for kind in Data:
                file = temp / kind.value
                if file.exists():
                    entry = report["files"].setdefault(kind.name.lower(), {})
                    entry.update(
                        destination=kind.value,
                        sha256=_hash(file),
                        bytes=file.stat().st_size,
                    )
                    entry.pop("path", None)
            (temp / "manifest.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            # Rename only a completed snapshot; the previous data directory is untouched.
            temp.rename(target)
        return target

    @staticmethod
    def activate(config, target):
        config = Path(config).resolve()
        target = Path(target).expanduser().resolve()
        values = json.loads(config.read_text(encoding="utf-8-sig"))
        values["data"] = Path(os.path.relpath(target, config_base(config))).as_posix()
        fd, name = tempfile.mkstemp(prefix="config-", suffix=".json", dir=config.parent)
        os.close(fd)
        temp = Path(name)
        try:
            temp.write_text(
                json.dumps(values, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temp.replace(config)
        finally:
            temp.unlink(missing_ok=True)
