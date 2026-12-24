# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Right-to-left PDF pages are indexed in reading order, whichever way the file draws them."""

import re

import pytest

pytest.importorskip("fitz")

import fitz

from core.rag import locators, parsers
from core.rag.chunking import chunk_pages

SIZE = 10
STEP = 6  # every glyph is 0.6 em wide

HEBREW = "העובדים מקבלים עשרים ימי חופשה בתשלום בכל שנה"
ARABIC = "يحصل الموظفون على عشرين يوما من العمل كل عام"


def _pdf(draws: list[tuple[float, float, list[str]]]) -> bytes:
    """A page of runs (x, y, glyphs), each glyph a string of one or more characters. A glyph
    is drawn after the one before it, or before it when the run's glyphs start with None."""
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
    """Draws as Chrome does: the words of ``seen`` stand from left to right, a run for each."""
    draws = []
    for word in re.findall(r"[\u05b0-\u05ea\u0620-\u065f]+|[^\u05b0-\u05ea\u0620-\u065f]+", seen):
        glyphs = _glyphs(word)
        draws.append((x, y, glyphs[::-1] if word[0] >= "\u05b0" and word[0].isalpha() else glyphs))
        x += STEP * len(glyphs)
    return draws


def _from_right(
    text: str,
    x: float = 500,
    y: float = 700,
) -> list:
    """Draws ``text`` in the order it is read, from its right end."""
    return [(x, y, [None, *text])]


def _text(draws: list) -> str:
    pages, _, _ = parsers._pdf(_pdf(draws), False)
    return pages[0].text.strip()


def _reversed(text: str) -> str:
    return " ".join(reversed(text.split(" ")))


@pytest.mark.parametrize("text", [HEBREW, ARABIC])
def test_a_line_drawn_from_left_to_right_is_read_from_its_right_end(text):
    draws = _from_left(_reversed(text))
    with fitz.open("pdf", _pdf(draws)) as doc:
        assert doc[0].get_text().strip() == _reversed(text)
    assert _text(draws) == text


def test_the_letters_of_lam_alef_keep_their_order():
    assert _text(_from_left("المدفوعة الإجازة خلال")) == "خلال الإجازة المدفوعة"


def test_numbers_and_left_to_right_phrases_keep_their_order():
    seen = ".שלכם במחשב (3 גרסה) Visual Studio Code 2.1 את 31/12/2024 עד הפעילו"
    # A bracket is drawn as it looks, and named so in this file.
    assert (
        _text(_from_left(seen))
        == "הפעילו עד 31/12/2024 את Visual Studio Code 2.1 (גרסה 3) במחשב שלכם."
    )


def test_a_bracket_named_as_it_was_typed_is_not_turned_around():
    assert _text(_from_left("שלכם )3 גרסה( במחשב הפעילו")) == "הפעילו במחשב (גרסה 3) שלכם"


def test_a_range_beside_arabic_letters_is_read_from_the_right():
    assert _text(_from_left("العام %15 ارتفعت 2024-2020 خلال")) == "خلال 2020-2024 ارتفعت 15% العام"


def test_an_arabic_indic_number_keeps_its_digits():
    assert _text(_from_left("ريال ٤٦١٫٨٧٢ المدفوع")) == "المدفوع ٤٦١٫٨٧٢ ريال"


def test_vowel_marks_stay_on_their_letters():
    # As MuPDF lists a word printed by Chrome: the glyphs of a letter and its mark have swapped names.
    word = [
        ("\u05b7", 474.0, 481.1),
        ("ה", 474.9, 474.9),
        ("\u05c1", 474.0, 474.0),
        ("\u05bc", 474.0, 474.0),
        ("\u05b8", 464.9, 474.0),
        ("ש", 466.3, 466.3),
        ("\u05b7", 457.6, 464.9),
        ("מ", 459.1, 459.1),
        ("\u05b4", 453.6, 457.6),
        ("י", 453.0, 453.0),
        ("ם", 446.0, 453.6),
    ]
    chars = [{"c": c, "bbox": (x0, 6, x1, 23), "synthetic": False} for c, x0, x1 in word]
    line = {"dir": (1.0, 0.0), "spans": [{"size": 15, "chars": chars}]}
    assert [glyph.text for glyph in parsers._rtl_glyphs(line)] == [
        "ה\u05b7ש\u05b8\u05bc\u05c1מ\u05b7י\u05b4ם"
    ]


@pytest.mark.parametrize("text", [HEBREW, ARABIC])
def test_a_line_drawn_in_reading_order_stays_as_it_is(text):
    draws = _from_right(text)
    data = _pdf(draws)
    with fitz.open("pdf", data) as doc:
        plain = doc[0].get_text()
        assert parsers._rtl_reading_order(doc[0], plain) == plain
    assert _text(draws) == text


def test_markdown_that_reorders_words_drawn_in_reading_order_is_not_used(monkeypatch):
    monkeypatch.setattr(parsers, "_pdf_markdown", lambda doc, pages = None: [_reversed(HEBREW)])
    assert _text(_from_right(HEBREW)) == HEBREW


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


def test_a_mostly_english_line_of_a_right_to_left_paragraph_is_read_from_the_right():
    rows = [
        "ואז מהאתר התוכנה את התקינו",
        "Visual Studio Code Insiders את",
        "שלכם במחשב הפעילו",
    ]
    draws = []
    for i, seen in enumerate(rows):
        draws += _from_left(seen, x = 500 - STEP * len(seen), y = 700 - 14 * i)
    assert _text(draws).split("\n")[1].strip() == "את Visual Studio Code Insiders"


def test_a_left_to_right_document_is_not_measured():
    data = _pdf(_from_left("Plain English line with 12 words, or 3 (here)."))
    with fitz.open("pdf", data) as doc:
        text = doc[0].get_text()
        assert parsers._rtl_reading_order(None, text) is text


def test_a_page_that_cannot_be_measured_keeps_its_text(monkeypatch):
    def broken(page, text):
        raise ValueError("broken")

    monkeypatch.setattr(parsers, "_rtl_reading_order", broken)
    assert "שנה" in _text(_from_left(_reversed(HEBREW)))


def test_highlights_of_a_reordered_page_do_not_fail(tmp_path):
    path = tmp_path / "rtl.pdf"
    path.write_bytes(_pdf(_from_left(_reversed(HEBREW)) + _from_left(_reversed(ARABIC), y = 660)))
    pages = parsers.parse(str(path))
    chunks = chunk_pages(pages, max_tokens = 200, overlap = 0, count = lambda s: len(s.split()))
    assert chunks and HEBREW in chunks[0].text
    regions = locators.pdf_regions_for_chunks(path, pages, chunks)
    assert len(regions) == len(chunks)
