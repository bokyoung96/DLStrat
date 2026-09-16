"""Validate and stage immutable input snapshots; never silently reuse differing data."""

import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..core.path import Data
from ..transformer.groups import FEATURE_ORDER
from .panel import DERIVED
from .read import _column

KINDS = (Data.PRICE, Data.FEATURES, Data.UNIVERSE, Data.RAW_CLOSE)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Snapshot:
    def __init__(self, paths):
        self.paths = paths

    def _sources(self, source):
        root = Path(source).expanduser().resolve()
        files = {kind: root / kind.value for kind in KINDS}
        if not files[Data.RAW_CLOSE].exists():
            files[Data.RAW_CLOSE] = root.parent / "raw/qw_c.csv"
        return files

    def inspect(self, source=None):
        files = self._sources(self.paths.data if source is None else source)
        report: dict[str, dict[str, dict[str, object]]] = {"files": {}}
        reference = None
        for kind, path in files.items():
            if kind is Data.RAW_CLOSE:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    columns = next(csv.reader(stream))
                if len(columns) != len(set(columns)):
                    raise ValueError(f"{path}: duplicate columns")
                dates = pd.DatetimeIndex(
                    pd.to_datetime(
                        pd.read_csv(path, usecols=[0], encoding="utf-8-sig").iloc[:, 0],
                        errors="raise",
                    )
                )
                if len(columns) < 2:
                    raise ValueError("Raw close CSV needs ticker columns.")
                count = len(dates)
            else:
                file = pq.ParquetFile(path)
                schema = file.schema_arrow
                columns = schema.names
                count = file.metadata.num_rows
                metadata = json.loads((schema.metadata or {}).get(b"pandas", b"{}"))
                index = metadata.get("index_columns", [])
                name = next((x for x in index if isinstance(x, str)), None)
                if name is None:
                    name = next(
                        (
                            x
                            for x in columns
                            if x.lower()
                            in {"date", "index", "unnamed: 0", "__index_level_0__"}
                        ),
                        None,
                    )
                if name is None:
                    raise ValueError(f"{path}: missing date column")
                dates = pd.DatetimeIndex(
                    pd.to_datetime(
                        file.read(columns=[name]).column(0).to_pandas(), errors="raise"
                    )
                )
                fields = {
                    str(_column(c)[0]) for c in columns if isinstance(_column(c), tuple)
                }
                if kind is Data.FEATURES:
                    missing = set(FEATURE_ORDER) - set(DERIVED) - fields
                    if missing:
                        raise ValueError(f"{path}: missing features {sorted(missing)}")
                if kind is Data.PRICE:
                    missing = {"open", "high", "low", "close", "vol", "mcap"} - fields
                    if missing:
                        raise ValueError(
                            f"{path}: missing price fields {sorted(missing)}"
                        )
            if len(dates) == 0 or dates.hasnans or dates.has_duplicates:
                raise ValueError(f"{path}: empty or invalid/duplicate dates")
            dates = dates.sort_values()
            if reference is None:
                reference = dates
            elif not reference.equals(dates):
                raise ValueError(f"{path}: snapshot date indices differ")
            report["files"][kind.name.lower()] = {
                "path": str(path),
                "rows": int(count),
                "columns": len(columns),
                "min_date": str(dates.min().date()),
                "max_date": str(dates.max().date()),
                "bytes": path.stat().st_size,
            }
        return report

    def stage(self, source):
        report = self.inspect(source)
        sources = self._sources(source)
        target = Path(self.paths.data)
        manifest = target / "manifest.json"
        hashes = {kind: _hash(path) for kind, path in sources.items()}
        existing = None
        if manifest.exists():
            existing = json.loads(manifest.read_text(encoding="utf-8"))
            for kind in KINDS:
                entry = existing.get("files", {}).get(kind.name.lower(), {})
                dest = target / kind.value
                if not dest.exists() or entry.get("sha256") != _hash(dest):
                    raise ValueError(f"{dest}: manifest hash mismatch")
        # Complete every conflict check before creating directories or copying.
        for kind in KINDS:
            dest = target / kind.value
            if dest.exists() and _hash(dest) != hashes[kind]:
                raise ValueError(f"{dest}: existing data differs from source")
        if existing is not None:
            return target
        target.mkdir(parents=True, exist_ok=True)
        for kind, src in sources.items():
            dest = target / kind.value
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                fd, temp_name = tempfile.mkstemp(
                    prefix=dest.name + ".", suffix=".tmp", dir=dest.parent
                )
                os.close(fd)
                temp = Path(temp_name)
                try:
                    shutil.copy2(src, temp)
                    if _hash(temp) != hashes[kind]:
                        raise ValueError(f"{src}: source changed during copy")
                    temp.replace(dest)
                finally:
                    if temp.exists():
                        temp.unlink()
            if _hash(dest) != hashes[kind]:
                raise ValueError(f"{dest}: staged hash mismatch")
            report["files"][kind.name.lower()]["sha256"] = hashes[kind]
            report["files"][kind.name.lower()]["destination"] = kind.value
        fd, temp_name = tempfile.mkstemp(prefix="manifest.", suffix=".tmp", dir=target)
        os.close(fd)
        temp = Path(temp_name)
        try:
            temp.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temp.replace(manifest)
        finally:
            if temp.exists():
                temp.unlink()
        return target
