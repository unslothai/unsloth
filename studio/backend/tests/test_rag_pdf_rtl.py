# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Right-to-left PDF pages are indexed in reading order, whichever way the file draws them."""

import re
import time

import pytest

pytest.importorskip("fitz")

import fitz

from core.rag import parsers

SIZE = 10
STEP = 6  # every glyph is 0.6 em wide

HEBREW = "העובדים מקבלים עשרים ימי חופשה בתשלום בכל שנה"


def _pdf(draws: list[tuple[float, float, list[str]]]) -> bytes:
    """Runs of (x, y, glyphs); a leading None draws them leftwards."""
    names = sorted({g for _, _, glyphs in draws for g in glyphs if g})
    codes = {name: 33 + i for i, name in enumerate(names)}
    doc = fitz.open()
    page = doc.new_page()
    chars = "\n".join(f"<{c:02x}> <{n.encode('utf-16-be').hex()}>" for n, c in codes.items())
    cmap = doc.get_new_xref()
    doc.update_object(cmap, "<<>>")
    doc.update_stream(
        cmap,
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def\n"
        "1 begincodespacerange <00> <ff> endcodespacerange\n"
        f"{len(codes)} beginbfchar\n{chars}\nendbfchar endcmap end end".encode(),
    )
    font = doc.get_new_xref()
    doc.update_object(
        font,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 33 /LastChar 255 "
        f"/Widths [{'600 ' * 223}] /ToUnicode {cmap} 0 R >>",
    )
    doc.xref_set_key(page.xref, "Resources", f"<< /Font << /F1 {font} 0 R >> >>")
    content = []
    for x, y, glyphs in draws:
        step = STEP
        if glyphs[0] is None:
            glyphs, step = glyphs[1:], -STEP
        shown = " ".join(
            f"1 0 0 1 {x + i * step:.1f} {y} Tm <{codes[g]:02x}> Tj" for i, g in enumerate(glyphs)
        )
        content.append(f"BT /F1 {SIZE} Tf {shown} ET")
    stream = doc.get_new_xref()
    doc.update_object(stream, "<<>>")
    doc.update_stream(stream, "\n".join(content).encode())
    doc.xref_set_key(page.xref, "Contents", f"{stream} 0 R")
    data = doc.tobytes(garbage = 0)
    doc.close()
    return data


def _glyphs(text: str) -> list[str]:
    return re.findall("ل[اأإآ]|.", text)


def _from_left(
    seen: str,
    x: float = 50,
    y: float = 700,
) -> list:
    draws = []
    for word in re.findall(r"[\u05b0-\u05ea\u0620-\u065f]+|[^\u05b0-\u05ea\u0620-\u065f]+", seen):
        glyphs = _glyphs(word)
        draws.append((x, y, glyphs[::-1] if word[0] >= "\u05b0" and word[0].isalpha() else glyphs))
        x += STEP * len(glyphs)
    return draws


def _text(draws: list) -> str:
    pages, _, _ = parsers._pdf(_pdf(draws), False)
    return pages[0].text.strip()


def _reversed(text: str) -> str:
    return " ".join(reversed(text.split(" ")))


@pytest.mark.parametrize(
    ("drawn", "read"),
    [
        (_reversed(HEBREW), HEBREW),
        (
            ".שלכם במחשב (3 גרסה) Visual Studio Code 2.1 את 31/12/2024 עד הפעילו",
            "הפעילו עד 31/12/2024 את Visual Studio Code 2.1 (גרסה 3) במחשב שלכם.",
        ),
        ("المدفوعة الإجازة خلال", "خلال الإجازة المدفوعة"),
        ("العام %15 ارتفعت 2024-2020 خلال", "خلال 2020-2024 ارتفعت 15% العام"),
        ("ريال ٤٦١٫٨٧٢ المدفوع", "المدفوع ٤٦١٫٨٧٢ ريال"),
    ],
)
def test_a_line_drawn_from_left_to_right_is_read_from_its_right_end(drawn, read):
    assert _text(_from_left(drawn)) == read


def test_a_line_drawn_in_reading_order_stays_as_it_is(monkeypatch):
    monkeypatch.setattr(parsers, "_pdf_markdown", lambda doc, pages = None: [_reversed(HEBREW)])
    assert _text([(500, 700, [None, *HEBREW])]) == HEBREW


def test_the_cells_of_a_row_stay_apart_and_in_order():
    draws = _from_left("כהן דנה", x = 300) + _from_left("20", x = 200) + _from_left("12,500", x = 100)
    assert _text(draws).split("\n") == ["דנה כהן", "20", "12,500"]


def test_left_to_right_lines_of_a_mixed_page_stay_as_they_are():
    lines = {
        700: "Plain English line with 12 words, or 3 (here).",
        680: "The words עולם שלום mean hello, and הימים 12 כל mean all days.",
        660: "1. לכולם שלום",
        640: "before א, ב, ג respectively",
    }
    draws = [d for y, seen in lines.items() for d in _from_left(seen, y = y)]
    assert [line for line in _text(draws).split("\n") if line] == [
        "Plain English line with 12 words, or 3 (here).",
        "The words שלום עולם mean hello, and כל 12 הימים mean all days.",
        "1. שלום לכולם",
        "before א, ב, ג respectively",
    ]


def test_a_long_row_of_dots_is_read_in_linear_time():
    line = [parsers._Glyph(c, i * 5, i * 5 + 5, 10) for i, c in enumerate("א" + "." * 60_000)]
    started = time.monotonic()
    assert parsers._read_run(line, True, False) == "." * 60_000 + "א"
    assert time.monotonic() - started < 30  # rereading the row from every dot took minutes
