"""Strict readers for exported QW CSV files; spreadsheet macros are never executed."""

import csv
import re
from pathlib import Path

import pandas as pd


class Raw:
    def __init__(self, source, *, quarantine=False):
        self.source = Path(source).expanduser().resolve()
        self.quarantine = quarantine
        self.excluded: dict[str, dict[str, int]] = {}

    def frame(self, filename, numeric=False):
        path = self.source / filename
        if not path.suffix:
            path = path.with_suffix(".csv")
        for encoding in ("utf-8-sig", "cp949"):
            try:
                with path.open(encoding=encoding, newline="") as stream:
                    header = next(csv.reader(stream))
                frame = pd.read_csv(
                    path,
                    encoding=encoding,
                    dtype="string",
                    keep_default_na=False,
                    na_values=[""],
                )
                break
            except UnicodeDecodeError:
                if encoding == "cp949":
                    raise
        # QW may export the worksheet's empty trailing used-range columns.
        excluded_columns = excluded_cells = 0
        while len(header) > 1 and not header[-1].strip():
            values = frame.iloc[:, len(header) - 1].str.strip().replace("", pd.NA)
            if values.notna().any() and not self.quarantine:
                raise ValueError(f"{path}: unnamed trailing column contains data")
            excluded_columns += 1
            excluded_cells += int(values.notna().sum())
            header.pop()
        if excluded_columns:
            self.excluded[path.name] = {
                "columns": excluded_columns,
                "nonempty_cells": excluded_cells,
            }
        frame = frame.iloc[:, : len(header)]
        if len(header) < 2:
            raise ValueError(f"{path}: expected dates and asset columns")
        assets = []
        for value in header[1:]:
            value = value.strip()
            assets.append("A" + value if re.fullmatch(r"\d{6}", value) else value)
        if len(set(assets)) != len(assets):
            raise ValueError(f"{path}: duplicate normalized assets")
        if any(not x for x in assets):
            raise ValueError(f"{path}: empty asset name")
        dates = pd.DatetimeIndex(
            pd.to_datetime(frame.iloc[:, 0], errors="raise"), name="date"
        )
        if dates.hasnans:
            raise ValueError(f"{path}: missing dates")
        if dates.has_duplicates:
            raise ValueError(f"{path}: duplicate dates")
        frame = frame.iloc[:, 1:]
        frame.columns = assets
        frame.index = dates
        for name in frame.columns:
            values = frame[name].str.strip().replace("", pd.NA)
            if numeric:
                try:
                    values = pd.to_numeric(values, errors="raise").astype("float64")
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"{path}: unexpected nonnumeric cell in {name}"
                    ) from error
            frame[name] = values
        return frame.sort_index()

    def price(self):
        names = {
            "close": "qw_adj_c.csv",
            "open": "qw_adj_o.csv",
            "high": "qw_adj_h.csv",
            "low": "qw_adj_l.csv",
            "vol": "qw_v.csv",
            "mcap": "qw_mktcap.csv",
        }
        output = {}
        reference = None
        for field, filename in [*names.items(), ("raw", "qw_c.csv")]:
            frame = self.frame(filename, numeric=True)
            if reference is None:
                reference = frame
            elif not reference.index.equals(
                frame.index
            ) or not reference.columns.equals(frame.columns):
                raise ValueError(
                    f"{filename}: primary price dates/assets do not align exactly"
                )
            if field != "raw":
                output[field] = frame
        return output
