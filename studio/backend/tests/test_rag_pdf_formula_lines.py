# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pymupdf4llm")

from core.rag import parsers  # noqa: E402

# One text object, as TeX writes it: a subscript under a superscript goes back to the left.
_FORMULA = b"""BT /helv 11 Tf 72 700 Td (The matrices named alpha W) Tj
/helv 7 Tf 142 5 Td (Query) Tj 0 -8 Td (index) Tj
/helv 11 Tf 22 3 Td (and bravo W) Tj
/helv 7 Tf 62 5 Td (Key) Tj 0 -8 Td (index) Tj
/helv 11 Tf 22 3 Td (and charlie W) Tj
/helv 7 Tf 70 5 Td (Value) Tj 0 -8 Td (index) Tj ET
BT /helv 11 Tf 72 670 Td (A plain closing paragraph.) Tj ET"""


def _pdf(content: bytes) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Heading", fontsize = 11, fontname = "helv")
    xref = page.get_contents()[0]
    doc.update_stream(xref, content)
    return doc.tobytes()


def test_a_formula_line_is_read_once_and_whole():
    pages, total = parsers.parse_pdf_bytes(_pdf(_FORMULA))
    assert total == 1
    text = pages[0].text
    for word in ("alpha", "bravo", "charlie", "Query", "Key", "Value", "closing"):
        assert text.count(word) == 1, (word, text)
    (line,) = (part for part in text.splitlines() if "alpha" in part)
    assert "bravo" in line and "charlie" in line, text


def test_two_columns_stay_two_columns():
    content = b"".join(
        b"%d %d Td (The %s side holds line %d) Tj %d %d Td " % (x, y, side, y, -x, -y)
        for x, side in ((72, b"left"), (330, b"right"))
        for y in (700, 686, 672)
    )
    pages, _total = parsers.parse_pdf_bytes(_pdf(b"BT /helv 11 Tf " + content + b"ET"))
    text = pages[0].text
    assert text.index("left side holds line 672") < text.index("right side holds line 700"), text
