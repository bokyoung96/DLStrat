"""Read the cached cells of a QW benchmark workbook without executing Excel."""

import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


class Excel:
    """Reader for QW's first-sheet Code row 8 / DATE row 14 export layout."""

    NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    def __init__(self, path):
        self.path = Path(path)

    def frame(self) -> pd.DataFrame:
        with zipfile.ZipFile(self.path) as archive:
            workbook = ET.fromstring(archive.read("xl/workbook.xml"))
            sheet = workbook.find("s:sheets/s:sheet", self.NS)
            if sheet is None:
                raise ValueError("QW workbook has no worksheet.")
            rid = sheet.get(f"{{{self.REL}}}id")
            relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            relation = next((r for r in relationships if r.get("Id") == rid), None)
            if (
                relation is None
                or relation.get("TargetMode") == "External"
                or not relation.get("Type", "").endswith("/worksheet")
            ):
                raise ValueError("QW first sheet must be an internal worksheet.")
            target = relation.get("Target", "")
            member = posixpath.normpath(
                target.lstrip("/")
                if target.startswith("/")
                else posixpath.join("xl", target)
            )
            if not member.startswith("xl/"):
                raise ValueError("Invalid worksheet location.")
            props = workbook.find("s:workbookPr", self.NS)
            epoch1904 = props is not None and props.get("date1904", "0").lower() in (
                "1",
                "true",
            )
            shared = []
            if "xl/sharedStrings.xml" in archive.namelist():
                strings = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                shared = [
                    "".join(t.text or "" for t in si.findall(".//s:t", self.NS))
                    for si in strings
                ]
            document = ET.fromstring(archive.read(member))

        rows = {}
        for row in document.findall("s:sheetData/s:row", self.NS):
            number = int(row.get("r", "0"))
            if number not in (8, 14) and number < 15:
                continue
            if number in rows:
                raise ValueError(f"Duplicate worksheet row {number}.")
            cells = {}
            for cell in row.findall("s:c", self.NS):
                reference = cell.get("r", "")
                match = re.fullmatch(r"([A-Z]+)(\d+)", reference)
                if not match or int(match[2]) != number:
                    raise ValueError(f"Invalid cell reference {reference!r}.")
                column = 0
                for letter in match[1]:
                    column = column * 26 + ord(letter) - ord("A") + 1
                if column in cells:
                    raise ValueError(f"Duplicate cell {reference}.")
                cells[column] = self._value(cell, shared)
            rows[number] = cells
        header = rows.get(8, {})
        if str(header.get(1, "")).strip() != "Code":
            raise ValueError("Expected Code in A8 of QW benchmark export.")
        if "".join(str(rows.get(14, {}).get(1, "")).split()).upper() != "DATE":
            raise ValueError("Expected D A T E in A14 of QW benchmark export.")
        populated = [
            column
            for column, value in header.items()
            if column > 1 and value is not None
        ]
        if not populated:
            raise ValueError("QW workbook has no benchmark codes.")
        columns = list(range(2, max(populated) + 1))
        codes = [str(header.get(column) or "").strip() for column in columns]
        if any(not code for code in codes) or len(set(codes)) != len(codes):
            raise ValueError("Benchmark codes must be nonempty and unique.")
        dates, data = [], []
        for number, cells in sorted(rows.items()):
            if number < 15 or all(value is None for value in cells.values()):
                continue
            if cells.get(1) is None:
                raise ValueError(f"Populated row {number} has no date.")
            if any(
                column > columns[-1] and value is not None
                for column, value in cells.items()
            ):
                raise ValueError(f"Row {number} has a value without a benchmark code.")
            dates.append(self._date(cells[1], epoch1904))
            values = []
            for column in columns:
                value = cells.get(column)
                if value is None:
                    values.append(np.nan)
                    continue
                try:
                    numeric = float(value)
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"Nonnumeric benchmark value at row {number}."
                    ) from error
                if not math.isfinite(numeric):
                    raise ValueError(f"Nonfinite benchmark value at row {number}.")
                values.append(numeric)
            data.append(values)
        index = pd.DatetimeIndex(dates, name="date")
        if not len(index) or index.has_duplicates:
            raise ValueError("Benchmark dates must be nonempty and unique.")
        return pd.DataFrame(data, index=index, columns=codes, dtype=float).sort_index()

    def _value(self, cell, shared):
        kind = cell.get("t", "n")
        value = cell.find("s:v", self.NS)
        formula = cell.find("s:f", self.NS)
        if kind == "e":
            raise ValueError(f'Excel error cell {cell.get("r")}.')
        if formula is not None and (
            value is None or value.text is None or not value.text.strip()
        ):
            raise ValueError(f'Missing cached formula value in {cell.get("r")}.')
        if kind == "inlineStr":
            text = "".join(
                n.text or "" for n in cell.findall("s:is//s:t", self.NS)
            ).strip()
            return text or None
        if value is None or value.text is None or not value.text.strip():
            return None
        text = value.text.strip()
        if kind == "s":
            try:
                position = int(text)
                if position < 0:
                    raise ValueError("Negative shared string index.")
                return shared[position].strip() or None
            except (ValueError, IndexError) as error:
                raise ValueError("Invalid shared string index.") from error
        if kind in ("str", "d"):
            return text
        if kind != "n":
            raise ValueError(f'Unsupported cell type {kind!r} at {cell.get("r")}.')
        try:
            number = float(text)
        except ValueError as error:
            raise ValueError(f'Invalid numeric cell {cell.get("r")}.') from error
        if not math.isfinite(number):
            raise ValueError(f'Nonfinite cell {cell.get("r")}.')
        return number

    @staticmethod
    def _date(value, epoch1904):
        try:
            if isinstance(value, (int, float)):
                if value != int(value) or value < 0 or (not epoch1904 and value == 60):
                    raise ValueError("Invalid Excel day serial.")
                epoch = (
                    "1904-01-01"
                    if epoch1904
                    else ("1899-12-31" if value < 60 else "1899-12-30")
                )
                date = pd.Timestamp(epoch) + pd.Timedelta(days=value)
            else:
                if not re.fullmatch(
                    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[ T]00:00:00(?:\.0+)?)?|\d{8}",
                    str(value),
                ):
                    raise ValueError("Expected a year-first calendar date.")
                date = pd.Timestamp(value)
            if pd.isna(date) or date.tzinfo is not None or date != date.normalize():
                raise ValueError("Expected an unambiguous whole calendar date.")
            return date
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"Invalid benchmark date {value!r}.") from error
