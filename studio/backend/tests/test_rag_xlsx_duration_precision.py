# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Elapsed-time precision survives spreadsheet extraction for RAG and chat."""

import zipfile

import pytest

from core.rag import parsers


@pytest.mark.parametrize("reader", [parsers.parse, parsers.parse_for_chat])
@pytest.mark.parametrize(
    "seconds, format_code, expected",
    [
        (0.125, "[h]:mm:ss.000", "0:00:00.125"),
        (0.475, "[h]:mm:ss.000", "0:00:00.475"),
        (0.875, "[h]:mm:ss.000", "0:00:00.875"),
        (1, "[h]:mm:ss.000", "0:00:01.000"),
        (36000.125, "[h]:mm:ss.000", "10:00:00.125"),
        (90000.125, "[h]:mm:ss.000", "25:00:00.125"),
        (59.9996, "[h]:mm:ss.000", "0:01:00.000"),
        (-0.125, "[h]:mm:ss.000", "-0:00:00.125"),
        (1.24, "[H]:MM:SS.0", "0:00:01.2"),
        (1.24, "[m]:ss.00", "0:00:01.24"),
        (1.24, "[s].00", "0:00:01.24"),
        (1.24, "[h]:mm:ss", "0:00:01"),
        (90000, "[h]:mm", "25:00:00"),
    ],
)
def test_xlsx_elapsed_time_precision(tmp_path, reader, seconds, format_code, expected):
    path = tmp_path / "duration.xlsx"
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    package_rel = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
    with zipfile.ZipFile(path, "w") as workbook:
        workbook.writestr(
            "xl/workbook.xml",
            f'<workbook {ns} {rel}><sheets><sheet name="Times" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        workbook.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships {package_rel}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        workbook.writestr(
            "xl/styles.xml",
            f'<styleSheet {ns}><numFmts><numFmt numFmtId="164" formatCode="{format_code}"/></numFmts>'
            '<cellXfs><xf numFmtId="164"/></cellXfs></styleSheet>',
        )
        workbook.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet {ns}><sheetData><row r="1"><c r="A1" s="0"><v>{seconds / 86400}</v></c></row></sheetData></worksheet>',
        )
    assert "\n".join(page.text for page in reader(str(path))) == f"Sheet: Times\n{expected}"


def test_chart_elapsed_time_precision():
    from xml.etree import ElementTree as ET

    from core.rag.office_formats import _chart_lines

    root = ET.fromstring(
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:lineChart><c:ser>"
        "<c:cat><c:numRef><c:numCache><c:formatCode>[h]:mm:ss.000</c:formatCode>"
        f'<c:pt idx="0"><c:v>{0.125 / 86400}</c:v></c:pt>'
        '<c:pt idx="1"><c:v>1e304</c:v></c:pt></c:numCache></c:numRef></c:cat>'
        '<c:val><c:numRef><c:numCache><c:pt idx="0"><c:v>7</c:v></c:pt>'
        '<c:pt idx="1"><c:v>8</c:v></c:pt></c:numCache></c:numRef></c:val>'
        "</c:ser></c:lineChart></c:plotArea></c:chart></c:chartSpace>"
    )
    assert _chart_lines(root)[-2:] == ["0:00:00.125 | 7", "1e+304 | 8"]
