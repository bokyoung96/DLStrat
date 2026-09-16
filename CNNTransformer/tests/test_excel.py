"""Minimal XML fixtures for the observed QW benchmark export layout."""

import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from stock.data.excel import Excel


def workbook(path, rows, *, epoch=False, header="IKS200", code="Code"):
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><workbookPr date1904="{int(epoch)}"/><sheets><sheet name="BM" sheetId="7" r:id="r7"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r7" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/bm.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="{main}"><si><t>{header}</t></si></sst>',
        )
        archive.writestr(
            "xl/worksheets/bm.xml",
            f'<worksheet xmlns="{main}"><sheetData><row r="8"><c r="A8" t="inlineStr"><is><t>{code}</t></is></c><c r="B8" t="s"><v>0</v></c><c r="C8" t="inlineStr"><is><t>IKS500</t></is></c></row><row r="14"><c r="A14" t="inlineStr"><is><t>D A T E</t></is></c></row>{rows}</sheetData></worksheet>',
        )


class ExcelTest(unittest.TestCase):
    def read(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qw_BM.xlsx"
            workbook(path, rows, **kwargs)
            return Excel(path).frame()

    def test_serial_text_shared_inline_and_cached_formula(self):
        result = self.read(
            '<row r="15"><c r="A15"><v>43831</v></c><c r="B15"><f>1+2</f><v>3</v></c></row><row r="16"><c r="A16" t="inlineStr"><is><t>2020-01-02</t></is></c><c r="C16"><v>4.5</v></c></row><row r="17"/>'
        )
        expected = pd.DataFrame(
            {"IKS200": [3.0, np.nan], "IKS500": [np.nan, 4.5]},
            index=pd.DatetimeIndex(["2020-01-01", "2020-01-02"], name="date"),
        )
        pd.testing.assert_frame_equal(result, expected)

    def test_1904_and_early_1900_dates(self):
        result = self.read('<row r="15"><c r="A15"><v>0</v></c></row>', epoch=True)
        self.assertEqual(result.index[0], pd.Timestamp("1904-01-01"))
        result = self.read('<row r="15"><c r="A15"><v>1</v></c></row>')
        self.assertEqual(result.index[0], pd.Timestamp("1900-01-01"))

    def test_invalid_date_and_missing_date(self):
        for cell in [
            '<c r="A15" t="inlineStr"><is><t>bad</t></is></c>',
            '<c r="A15"><v>60</v></c>',
            '<c r="A15"><v>43831.5</v></c>',
            "",
        ]:
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                self.read(f'<row r="15">{cell}<c r="B15"><v>2</v></c></row>')

    def test_error_nonnumeric_and_formula_cache_fail(self):
        for cell in [
            '<c r="B15" t="e"><v>#VALUE!</v></c>',
            '<c r="B15"><f>1+2</f></c>',
            '<c r="B15" t="inlineStr"><is><t>bad</t></is></c>',
            '<c r="B15"><v>inf</v></c>',
        ]:
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                self.read(f'<row r="15"><c r="A15"><v>43831</v></c>{cell}</row>')

    def test_duplicate_dates_and_codes_and_header(self):
        with self.assertRaises(ValueError):
            self.read(
                '<row r="15"><c r="A15"><v>43831</v></c></row><row r="16"><c r="A16"><v>43831</v></c></row>'
            )
        with self.assertRaises(ValueError):
            self.read('<row r="15"><c r="A15"><v>43831</v></c></row>', header="IKS500")
        with self.assertRaises(ValueError):
            self.read('<row r="15"><c r="A15"><v>43831</v></c></row>', code="Wrong")


if __name__ == "__main__":
    unittest.main()
