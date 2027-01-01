# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""PDF text extraction: layout-aware Markdown (pymupdf4llm) with plain-text fallback."""

from __future__ import annotations

import re

import pytest


def _shared_setup_1():
    pytest.importorskip("docx")
    import docx

    from core.rag import parsers

    document = docx.Document()
    return document, docx, parsers


pytest.importorskip("pymupdf")


def _table_pdf(path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 550, 70), "Quarterly Results", fontsize = 16)
    rows = [("Quarter", "Revenue", "Growth"), ("Q1", "$1.2M", "12%"), ("Q2", "$1.5M", "25%")]
    y = 90
    for r in rows:
        page.insert_textbox(pymupdf.Rect(40, y, 250, y + 20), r[0], fontsize = 11)
        page.insert_textbox(pymupdf.Rect(250, y, 400, y + 20), r[1], fontsize = 11)
        page.insert_textbox(pymupdf.Rect(400, y, 540, y + 20), r[2], fontsize = 11)
        y += 24
    doc.save(str(path))
    doc.close()


def test_pdf_extracts_markdown_table(tmp_path, monkeypatch):
    pytest.importorskip("pymupdf4llm")
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    text = "\n".join(p.text for p in parsers.parse(str(pdf)))
    assert "Q2" in text and "$1.5M" in text
    assert "#" in text or "|" in text


@pytest.mark.parametrize(
    "gap, left, merged", [(0, 290, False), (20, 290, False), (0, 50, False), (0, 290, True)]
)
def test_invoice_totals_do_not_repeat_the_last_item(monkeypatch, gap, left, merged):
    import pymupdf

    pytest.importorskip("pymupdf4llm")
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    with pymupdf.open() as doc:
        page = doc.new_page()

        def cell(
            x,
            y,
            right,
            value,
            height = 24,
        ):
            page.draw_rect((x, y, right, y + height))
            page.insert_text((x + 5, y + 16), value, fontsize = 10)

        if merged:
            cell(50, 48, 260, "Order")
            cell(260, 48, 510, "Costs")
        for y, row in [
            (72, ("Item", "Qty", "Rate", "Amount")),
            (96, ("Labour", "3", "$30.00", "$90.00")),
            (120, ("Packing", "1", "$24.00", "$24.00")),
        ]:
            for x, right, text in zip((50, 200, 260, 390), (200, 260, 390, 510), row):
                if merged and x == 50 and y > 72:
                    if y == 96:
                        cell(x, y, right, "Service", height = 48)
                else:
                    cell(x, y, right, text)
        for i, (label, amount) in enumerate(
            [("Subtotal", "$114.00"), ("Tax", "$5.00"), ("Total", "$119.00")]
        ):
            y = 144 + gap + i * 24
            cell(left, y, 415, label)
            cell(415, y, 510, amount)
        pdf = doc.tobytes()

    text = parsers.parse_pdf_bytes(pdf)[0][0].text
    assert "|" in text
    if merged:
        assert "Order" in text and "Costs" in text
        assert text.count("Service") == 2
    else:
        assert text.count("Packing") == 1
    assert text.count("$24.00") == 2
    assert text.count("$30.00") == 1
    assert "Subtotal" in text and "$119.00" in text


@pytest.mark.parametrize("full_row", [True, False])
def test_pdf_table_with_a_blank_corner_keeps_merged_cells(monkeypatch, full_row):
    import pymupdf

    pytest.importorskip("pymupdf4llm")
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    with pymupdf.open() as doc:
        page = doc.new_page()
        rows = [("", "Basic", "Plus", "Pro"), ("Support", "Email", None, "Phone")]
        if full_row:
            rows.insert(1, ("Seats", "1", "5", "25"))
        for y, row in enumerate(rows):
            for x, text in enumerate(row):
                if text:
                    wide = x + 1 < 4 and row[x + 1] is None
                    left, top = 50 + x * 100, 72 + y * 24
                    page.draw_rect((left, top, left + (200 if wide else 100), top + 24))
                    page.insert_text((left + 5, top + 16), text, fontsize = 10)
        pdf = doc.tobytes()

    assert "|Support|Email|Email|Phone|" in parsers.parse_pdf_bytes(pdf)[0][0].text


def test_a_box_above_the_last_invoice_column_does_not_repeat_its_prices(monkeypatch):
    import pymupdf

    pytest.importorskip("pymupdf4llm")
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    with pymupdf.open() as doc:
        page = doc.new_page()
        for y, row in enumerate(
            [
                [(410, "No."), (460, "A-118")],
                [(50, "Item"), (200, "Rate"), (410, "Amount")],
                [(50, "Desk"), (200, "$24.00"), (410, "$48.00")],
            ]
        ):
            for (left, text), right in zip(row, [x for x, _ in row[1:]] + [510]):
                page.draw_rect((left, 72 + y * 24, right, 96 + y * 24))
                page.insert_text((left + 5, 88 + y * 24), text, fontsize = 10)
        pdf = doc.tobytes()

    text = parsers.parse_pdf_bytes(pdf)[0][0].text
    assert "Desk" in text and text.count("$48.00") == 1


def test_pdf_markdown_keeps_text_drawn_over_a_picture(tmp_path, monkeypatch):
    pytest.importorskip("pymupdf4llm")
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 300), False)
    pix.set_rect(pix.irect, (40, 70, 120))
    page.insert_image(pymupdf.Rect(0, 0, 170, page.rect.height), pixmap = pix)
    for i, line in enumerate(["jane.doe@example.com", "Kubernetes", "Spanish"]):
        page.insert_text((15, 80 + i * 22), line, fontsize = 11, color = (1, 1, 1))
    page.insert_text((190, 60), "Experience", fontsize = 16)
    for i in range(30):
        page.insert_text((190, 90 + i * 22), f"Led project {i} for customers.", fontsize = 10)
    pdf = tmp_path / "resume.pdf"
    doc.save(str(pdf))
    doc.close()

    text = "\n".join(p.text for p in parsers.parse(str(pdf)))
    assert "# Experience" in text
    assert "Led project 29" in text
    for sidebar in ("jane.doe@example.com", "Kubernetes", "Spanish"):
        assert sidebar in text


_PASSAGE = [
    "The review found that storage costs rose faster than",
    "expected because the northern warehouse was closed for eleven weeks and every",
    "pallet had to be moved by road.",
]


def _page_with_a_marked_passage(mark):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Storage report", fontsize = 18)
    for i in range(18):
        page.insert_text((60, 90 + 15 * i), f"Body line {i} describes the depot network.")
    lines = [
        pymupdf.Rect(60, 392 + 15 * i, 60 + pymupdf.get_text_length(line), 406 + 15 * i)
        for i, line in enumerate(_PASSAGE)
    ]
    if mark:
        mark(page, lines)
    for box, line in zip(lines, _PASSAGE):
        page.insert_text((box.x0, box.y1 - 3), line)
    for i in range(4):
        page.draw_line((60, 500 + 24 * i), (360, 500 + 24 * i))
        page.draw_line((60 + 100 * i, 500), (60 + 100 * i, 572))
        for c in range(3 if i < 3 else 0):
            page.insert_text((66 + 100 * c, 516 + 24 * i), f"cell {i}{c}", fontsize = 9)
    return doc


def _highlight(page, lines):
    page.add_highlight_annot([box.quad for box in lines])


def _drawn_highlight(page, lines):
    for box in lines:
        page.draw_rect(box, color = None, fill = (1, 1, 0))


def _shaded_panel(page, lines):
    page.draw_rect(lines[0] + (-10, -22, 60, 40), color = None, fill = (0.9, 0.94, 1))
    page.draw_rect(lines[0] + (-10, -22, -60, -16), color = None, fill = (0.2, 0.4, 0.8))


@pytest.mark.parametrize("mark", [_highlight, _drawn_highlight, _shaded_panel])
def test_pdf_markdown_keeps_text_under_highlights_and_shaded_boxes(tmp_path, monkeypatch, mark):
    pymupdf4llm = pytest.importorskip("pymupdf4llm")
    if pymupdf4llm.to_markdown.__module__ != "pymupdf4llm.helpers.pymupdf_rag":
        pytest.skip("the layout analyzer reads the page")
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)

    def text(name, mark):
        doc = _page_with_a_marked_passage(mark)
        doc.save(str(tmp_path / name))
        doc.close()
        return parsers.parse(str(tmp_path / name))[0].text

    marked = text("marked.pdf", mark)
    assert marked.split() == text("plain.pdf", None).split()
    assert " ".join(_PASSAGE) in " ".join(marked.split())
    assert "# Storage report" in marked
    assert "|cell 20|cell 21|cell 22|" in marked


@pytest.mark.parametrize("version", ["0.3.4", "0.4.0"])
def test_reading_a_pdf_leaves_pymupdf4llm_as_it_was(tmp_path, monkeypatch, version):
    pymupdf4llm = pytest.importorskip("pymupdf4llm")
    from pymupdf4llm.helpers import pymupdf_rag

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    monkeypatch.setattr(pymupdf4llm, "VERSION", version)
    is_significant, seen = pymupdf_rag.is_significant, []

    def failing(*args, **kwargs):
        seen.append(pymupdf_rag.is_significant)
        raise RuntimeError("damaged page")

    monkeypatch.setattr(pymupdf4llm, "to_markdown", failing)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    assert "Quarter" in parsers.parse(str(pdf))[0].text
    assert (seen[0] is is_significant) == (version == "0.4.0")
    assert pymupdf_rag.is_significant is is_significant


def test_pdf_markdown_does_not_render_scanned_pages(tmp_path, monkeypatch):
    # Scanned pages skip pymupdf4llm's background probe, which starved the event loop (issue 13094).
    pytest.importorskip("pymupdf4llm")
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    doc = pymupdf.open()
    scan = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 1000, 1300), False)
    pix.set_rect(pix.irect, (250, 250, 240))
    scan.insert_image(scan.rect, pixmap = pix, keep_proportion = False)
    scan.insert_text((60, 120), "Chapter one covers shelter.", fontsize = 10)
    text_page = doc.new_page()
    text_page.insert_text((60, 80), "Survival Training", fontsize = 16)
    text_page.insert_text((60, 120), "Chapter two covers water.", fontsize = 10)
    pdf = tmp_path / "scan.pdf"
    doc.save(str(pdf))
    doc.close()

    rendered = []
    real_get_pixmap = pymupdf.Page.get_pixmap

    def recording_get_pixmap(self, *args, **kwargs):
        rendered.append(self.number)
        return real_get_pixmap(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", recording_get_pixmap)
    pages = parsers.parse(str(pdf))
    assert [p.page_number for p in pages] == [1, 2]
    assert "Chapter one covers shelter." in pages[0].text
    assert "Chapter two covers water." in pages[1].text
    assert "# Survival Training" in pages[1].text
    assert 0 not in rendered
    assert 1 in rendered


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_scan_corner_check_follows_page_rotation(rotation):
    import pymupdf

    from core.rag import parsers

    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2000, 500), False)
    pix.set_rect(pix.irect, (250, 250, 240))
    # A strip along the unrotated bottom edge covers two corners at every rotation.
    page.insert_image(pymupdf.Rect(0, 700, 595, 842), pixmap = pix, keep_proportion = False)
    inset = doc.new_page()
    inset.insert_image(pymupdf.Rect(100, 100, 400, 600), pixmap = pix, keep_proportion = False)
    for number in range(2):
        doc[number].set_rotation(rotation)
    assert parsers._image_covers_a_corner(doc, 0)
    assert not parsers._image_covers_a_corner(doc, 1)


def test_scan_corner_check_ignores_small_corner_logos():
    # A logo is cheap to decode, so its page keeps pymupdf4llm's background probe.
    import pymupdf

    from core.rag import parsers

    doc = pymupdf.open()
    page = doc.new_page()
    logo = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
    logo.set_rect(logo.irect, (200, 30, 30))
    page.insert_image(pymupdf.Rect(0, 0, 60, 60), pixmap = logo)
    assert not parsers._image_covers_a_corner(doc, 0)


def test_pdf_markdown_off_uses_plain_text(tmp_path, monkeypatch):
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", False)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    text = "\n".join(p.text for p in parsers.parse(str(pdf)))
    assert "Q2" in text and "$1.5M" in text
    assert "#" not in text and "|" not in text


@pytest.mark.parametrize("markdown", [True, False])
def test_pdf_form_keeps_which_boxes_are_ticked(tmp_path, monkeypatch, markdown):
    if markdown:
        pytest.importorskip("pymupdf4llm")
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", markdown)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((40, 60), "Smoker:")
    for x, answer, ticked in ((120, "Yes", False), (180, "No", True)):
        widget = pymupdf.Widget()
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_CHECKBOX
        widget.field_name = f"smoker_{answer.lower()}"
        widget.field_label = f"Smoker {answer}"
        widget.rect = pymupdf.Rect(x, 50, x + 12, 62)
        widget.field_value = ticked
        page.add_widget(widget)
        page.insert_text((x + 16, 60), answer)
    pdf = tmp_path / "form.pdf"
    doc.save(str(pdf))
    doc.close()

    text = "\n".join(p.text for p in parsers.parse(str(pdf)))
    assert "Smoker No: Yes" in text
    assert "Smoker Yes" not in text


@pytest.mark.parametrize("shared_field", [True, False])
def test_pdf_form_names_the_ticked_box_when_boxes_share_a_name_or_tooltip(tmp_path, shared_field):
    import pymupdf

    from core.rag import parsers

    doc = pymupdf.open()
    page = doc.new_page()
    refs = []
    for x, answer in ((120, "Yes"), (210, "No")):
        widget = pymupdf.Widget()
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_CHECKBOX
        widget.field_name = f"smoker_{answer.lower()}"
        widget.field_label = f"Smoker {answer}" if shared_field else "Smoker"
        widget.field_value = answer == ("Yes" if shared_field else "No")
        widget.rect = pymupdf.Rect(x, 50, x + 12, 62)
        refs.append(page.add_widget(widget).xref)
    if shared_field:
        # One /Btn field, two kids with export values Yes / No; both inherit /V /Yes.
        parent = doc.get_new_xref()
        doc.update_object(
            parent, f"<< /FT /Btn /T (smoker) /V /Yes /Kids [{refs[0]} 0 R {refs[1]} 0 R] >>"
        )
        for ref in refs:
            doc.xref_set_key(ref, "Parent", f"{parent} 0 R")
            for key in ("T", "FT", "V"):
                doc.xref_set_key(ref, key, "null")
        _, on = doc.xref_get_key(refs[1], "AP/N/Yes")
        _, off = doc.xref_get_key(refs[1], "AP/N/Off")
        doc.xref_set_key(refs[1], "AP/N", f"<< /Off {off} /No {on} >>")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm/Fields", f"[{parent} 0 R]")
    pdf = tmp_path / "form.pdf"
    doc.save(str(pdf))
    doc.close()

    with pymupdf.open(str(pdf)) as reopened:
        lines = parsers._pdf_form_field_lines(reopened[0])
    if shared_field:
        # pymupdf 2.x labels the kid with its parent field ("smoker: Yes").
        assert len(lines) == 1 and lines[0].endswith(": Yes") and "No" not in lines[0]
    else:
        assert lines == ["Smoker (smoker_no): Yes"]


@pytest.mark.parametrize("flag", [1, 2, 32])
def test_pdf_form_skips_invisible_hidden_and_noview_fields(tmp_path, flag):
    import pymupdf

    from core.rag import parsers

    doc = pymupdf.open()
    page = doc.new_page()
    for name, y in (("shown", 80), ("masked", 120)):
        widget = pymupdf.Widget()
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        widget.field_name = name
        widget.field_value = f"{name} value"
        widget.rect = pymupdf.Rect(40, y, 240, y + 20)
        xref = page.add_widget(widget).xref
    doc.xref_set_key(xref, "F", str(flag))
    pdf = tmp_path / "form.pdf"
    doc.save(str(pdf))
    doc.close()

    with pymupdf.open(str(pdf)) as reopened:
        assert parsers._pdf_form_field_lines(reopened[0]) == ["shown: shown value"]


# PyMuPDF raises while loading either widget; main never read widgets, so it parsed these.
@pytest.mark.parametrize("key, value", [("DA", "(garbage Tf)"), ("Parent", "self")])
@pytest.mark.parametrize("markdown", [True, False])
def test_pdf_with_a_malformed_form_field_still_reads_its_text(
    tmp_path, monkeypatch, markdown, key, value
):
    if markdown:
        pytest.importorskip("pymupdf4llm")
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", markdown)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((40, 60), "Budget: 4200")
    widget = pymupdf.Widget()
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.field_name = "notes"
    widget.field_value = "x"
    widget.rect = pymupdf.Rect(40, 80, 240, 100)
    xref = page.add_widget(widget).xref
    doc.xref_set_key(xref, key, f"{xref} 0 R" if value == "self" else value)
    pdf = tmp_path / "damaged.pdf"
    doc.save(str(pdf))
    doc.close()

    assert "Budget: 4200" in "\n".join(p.text for p in parsers.parse(str(pdf)))


def test_pdf_bytes_use_same_extraction_path(tmp_path, monkeypatch):
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", False)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    from_file = parsers.parse(str(pdf))
    from_bytes, total_pages = parsers.parse_pdf_bytes(pdf.read_bytes())
    assert [page.text for page in from_bytes] == [page.text for page in from_file]
    assert total_pages == len(from_file)


def test_pdf_bytes_limit_pages_before_extraction(monkeypatch):
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", False)
    doc = pymupdf.open()
    for marker in ("page one", "page two", "page three"):
        page = doc.new_page()
        page.insert_text((40, 40), marker)
    data = doc.tobytes()
    doc.close()

    pages, total_pages = parsers.parse_pdf_bytes(data, max_pages = 2)
    assert len(pages) == 2
    assert "page two" in pages[-1].text
    assert total_pages == 3


def test_pdf_markdown_receives_page_limit(monkeypatch):
    from core.rag import parsers

    captured = {}

    class _FakePymupdf4llm:
        @staticmethod
        def to_markdown(doc, **kwargs):
            captured.update(kwargs)
            return [{"text": "page"} for _ in kwargs["pages"]]

    class _Doc:
        page_count = 100

    monkeypatch.setitem(__import__("sys").modules, "pymupdf4llm", _FakePymupdf4llm)
    assert parsers._pdf_markdown(_Doc(), range(2)) == ["page", "page"]
    assert captured == {
        "page_chunks": True,
        "show_progress": False,
        "ignore_images": True,
        "pages": [0, 1],
    }


def test_pdf_markdown_passes_only_supported_legacy_kwargs(monkeypatch):
    # The pinned PyMuPDF4LLM legacy path ignores unknown kwargs; do not pass layout-only OCR knobs.
    from core.rag import parsers

    captured = {}

    class _FakePymupdf4llm:
        @staticmethod
        def to_markdown(doc, **kwargs):
            captured.update(kwargs)
            return [{"text": "plain markdown"}]

    class _Doc:
        page_count = 1

    monkeypatch.setitem(__import__("sys").modules, "pymupdf4llm", _FakePymupdf4llm)
    assert parsers._pdf_markdown(_Doc()) == ["plain markdown"]
    assert captured == {"page_chunks": True, "show_progress": False, "ignore_images": True}


def test_pdf_markdown_falls_back_when_lib_missing(tmp_path, monkeypatch):
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    monkeypatch.setattr(parsers, "_pdf_markdown", lambda doc: None)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    pages = parsers.parse(str(pdf))
    assert pages and "Quarter" in pages[0].text


def _long_text_pdf(path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    body = "The quick brown fox jumps over the lazy dog. " * 12
    page.insert_textbox(pymupdf.Rect(40, 40, 550, 750), body, fontsize = 11)
    doc.save(str(path))
    doc.close()


def test_pdf_markdown_corruption_falls_back_to_plain(tmp_path, monkeypatch):
    # pymupdf4llm can emit shaped RTL Presentation Forms; the parser uses logical-order text.
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    shaped = "".join(chr(c) for c in range(0xFE8D, 0xFEA0)) * 20
    monkeypatch.setattr(parsers, "_pdf_markdown", lambda doc: [shaped] * doc.page_count)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    text = "\n".join(p.text for p in parsers.parse(str(pdf)))
    assert "Quarter" in text
    assert not parsers._markdown_corrupted(text)


def test_pdf_markdown_incomplete_falls_back_to_plain(tmp_path, monkeypatch):
    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    monkeypatch.setattr(parsers, "_pdf_markdown", lambda doc: ["x"] * doc.page_count)
    pdf = tmp_path / "long.pdf"
    _long_text_pdf(pdf)
    text = "\n".join(p.text for p in parsers.parse(str(pdf)))
    assert "quick brown fox" in text


def _text_of_a_page_with_a_table(tmp_path, monkeypatch, draw):
    pymupdf4llm = pytest.importorskip("pymupdf4llm")
    if pymupdf4llm.to_markdown.__module__ != "pymupdf4llm.helpers.pymupdf_rag":
        pytest.skip("the layout analyzer reads the page")
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Depot price list", fontsize = 18)
    draw(page)
    for i in range(4):
        page.draw_line((320, 170 + 24 * i), (530, 170 + 24 * i))
        page.draw_line((320 + 70 * i, 170), (320 + 70 * i, 242))
        for c in range(3 if i < 3 else 0):
            page.insert_text((326 + 70 * c, 186 + 24 * i), f"cell {i}{c}", fontsize = 9)
    doc.save(str(tmp_path / "prices.pdf"))
    doc.close()
    return parsers.parse(str(tmp_path / "prices.pdf"))[0].text


def _title_over_the_top_edge(page):
    page.insert_text((320, 169), "Prices per box, plus VAT")


def _heading_over_the_bottom_edge(page):
    page.insert_text((320, 253), "Part IV")
    page.insert_text((365, 253), "Your vehicle", fontsize = 8)


def _note_over_the_right_edge(page):
    page.insert_text((490, 187), "Pallets      only", fontsize = 9)


_ROW, _RULE = "|cell 00|cell 01|cell 02|", "|---|---|---|"
_ROWS = ["|cell 10|cell 11|cell 12|", "|cell 20|cell 21|cell 22|"]


@pytest.mark.parametrize(
    "draw, expected",
    [
        (_title_over_the_top_edge, ["Prices per box, plus VAT", _ROW, _RULE, *_ROWS]),
        (_heading_over_the_bottom_edge, [_ROW, _RULE, *_ROWS, "Part IV Your vehicle"]),
        (
            _note_over_the_right_edge,
            ["only", _ROW.replace("02", "02Pallets"), _RULE, *_ROWS],
        ),
    ],
)
def test_pdf_markdown_keeps_a_line_that_touches_a_table(tmp_path, monkeypatch, draw, expected):
    text = _text_of_a_page_with_a_table(tmp_path, monkeypatch, draw).replace("<br>", "")
    lines = [line.strip() for line in text.splitlines() if line]
    assert lines == ["# Depot price list", *expected]


@pytest.mark.parametrize("x, length", [(60, 32), (240, 12), (500, 9), (460, 12)])
def test_pdf_markdown_splits_a_word_at_the_edge_of_a_table(tmp_path, monkeypatch, x, length):
    word = "本合同自双方签字盖章之日起生效并在三年内保持有效除非任何一方提前"[:length]

    def draw(page):
        page.insert_text((x, 211), word, fontsize = 9, fontname = "china-s")

    text = _text_of_a_page_with_a_table(tmp_path, monkeypatch, draw)
    assert sorted(char for char in text if char in word) == sorted(word)
    assert any(line and line in word for line in text.splitlines())


def test_pdf_markdown_keeps_a_paragraph_beside_a_table_whole(tmp_path, monkeypatch):
    lines = ["The first line of the paragraph runs across the whole width of the page here now"]
    lines += [f"Paragraph line {i} beside the table" for i in range(1, 14)]

    def draw(page):
        page.insert_text((60, 120), lines)
        page.insert_text((324, 169), "Prices, plus VAT")

    text = _text_of_a_page_with_a_table(tmp_path, monkeypatch, draw)
    assert [line for line in text.splitlines() if "aragraph" in line] == lines
    assert text.count("Prices, plus VAT") == 1


@pytest.mark.parametrize("version", ["0.3.4", "0.4.0"])
def test_keeping_lines_beside_tables_leaves_pymupdf4llm_as_it_was(tmp_path, monkeypatch, version):
    pymupdf4llm = pytest.importorskip("pymupdf4llm")
    from pymupdf4llm.helpers import pymupdf_rag

    from core.rag import config, parsers

    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    monkeypatch.setattr(pymupdf4llm, "VERSION", version)
    before, during = (pymupdf_rag.Parameters, pymupdf_rag.get_raw_lines), []

    def failing(*args, **kwargs):
        during.append((pymupdf_rag.Parameters, pymupdf_rag.get_raw_lines))
        raise RuntimeError("damaged page")

    monkeypatch.setattr(pymupdf4llm, "to_markdown", failing)
    pdf = tmp_path / "table.pdf"
    _table_pdf(pdf)
    assert "Quarter" in parsers.parse(str(pdf))[0].text
    assert (during == [before]) == (version == "0.4.0")
    assert (pymupdf_rag.Parameters, pymupdf_rag.get_raw_lines) == before


_NAILS = ["Manicure", "Luxury Manicure", "Pedicure", "Luxury Pedicure"]
_NAIL_PRICES = ["$9", "$14", "$10", "$12"]
_FACE = ["Facial", "Hot stone massage", "Waxing", "Eyebrow tint"]
_FACE_PRICES = ["$35", "$60", "$22", "$8"]
_HAIR = ["Cut and wash", "Perm", "Colour", "Blow dry"]
_MIXED_PRICES = [*_NAIL_PRICES[:3], "$12 - $18", *_FACE_PRICES[:3]]


def _page_of_lists(
    tmp_path,
    monkeypatch,
    *columns,
    rules = (),
):
    pymupdf4llm = pytest.importorskip("pymupdf4llm")
    from pymupdf4llm.helpers import pymupdf_rag
    import pymupdf

    from core.rag import config, parsers

    monkeypatch.setattr(pymupdf4llm, "to_markdown", pymupdf_rag.to_markdown)
    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    doc = pymupdf.open()
    page = doc.new_page()
    for rule in rules:
        if rule[3] - rule[1] > 3:
            page.draw_quad(pymupdf.Rect(rule).quad)
        else:
            page.draw_rect(rule, color = None, fill = (0, 0, 0))
    for x, texts, *place in columns:
        top, step = place or (100, 15)
        for i, text in enumerate(texts):
            if text:
                page.insert_text((x, top + step * i), text, fontsize = 10)
    doc.save(str(tmp_path / "prices.pdf"))
    doc.close()
    text = parsers.parse(str(tmp_path / "prices.pdf"))[0].text
    return [line for line in text.splitlines() if line]


@pytest.mark.parametrize(
    "columns, expected",
    [
        (
            [(40, [*_NAILS, *_FACE[:3]]), (300, _MIXED_PRICES)],
            [f"{name} {price}" for name, price in zip(_NAILS + _FACE, _MIXED_PRICES)],
        ),
        (
            [(40, _NAILS), (400, _NAIL_PRICES)],
            ["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
        ),
        (
            [(400, _NAIL_PRICES), (40, _NAILS)],
            ["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
        ),
        (
            [(40, _NAILS), (330, _FACE), (240, _NAIL_PRICES), (500, _FACE_PRICES, 102, 15)],
            [
                *["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
                *["Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8"],
            ],
        ),
        (
            [(40, _NAILS), (300, _NAIL_PRICES), (500, _FACE_PRICES)],
            [
                "Manicure $9 $35",
                "Luxury Manicure $14 $60",
                "Pedicure $10 $22",
                "Luxury Pedicure $12 $8",
            ],
        ),
        (
            [(40, _NAILS), (330, ["31", "33", "34", "38"]), (355, _FACE), (500, _FACE_PRICES)],
            [
                *[*_NAILS, "31", "33", "34", "38"],
                *["Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8"],
            ],
        ),
        (
            [
                *[(40, _FACE), (230, _FACE_PRICES), (255, _HAIR)],
                *[(40, _NAILS, 300, 15), (300, _NAIL_PRICES, 300, 15)],
            ],
            [
                *[*_FACE, "Manicure $9", "Luxury Manicure $14", "Pedicure $10"],
                *["Luxury Pedicure $12", *_FACE_PRICES, *_HAIR],
            ],
        ),
        (
            [
                *[(40, _FACE), (180, _FACE_PRICES), (400, _HAIR)],
                *[(40, _NAILS, 300, 15), (300, _NAIL_PRICES, 300, 15)],
            ],
            [
                *["Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8"],
                *["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
                *_HAIR,
            ],
        ),
        (
            [
                (40, [*_NAILS, "", "", "", *_FACE]),
                (300, [*_NAIL_PRICES, "", "", "", *_FACE_PRICES]),
                (400, ["$12", "$18", "$15", "$16"]),
            ],
            [
                *["Manicure $9 $12", "Luxury Manicure $14 $18", "Pedicure $10 $15"],
                *["Luxury Pedicure $12 $16", "Facial $35", "Hot stone massage $60"],
                *["Waxing $22", "Eyebrow tint $8"],
            ],
        ),
    ],
)
def test_pdf_markdown_keeps_prices_behind_their_names(tmp_path, monkeypatch, columns, expected):
    assert _page_of_lists(tmp_path, monkeypatch, *columns) == expected


@pytest.mark.parametrize(
    "columns",
    [
        [(40, _NAILS), (400, ["10", "5", "0", "\u20135"])],
        [(40, _NAILS), (400, ["2,000", "1,500", "1,000", "500"])],
        [(40, _NAILS), (400, ["2.000", "1.500", "1.000", "500"])],
        [(40, _NAILS), (400, ["1,000", "100", "10", "1"])],
        [
            *[(40, _NAILS), (330, ["Small", *_NAIL_PRICES], 85, 15)],
            (450, ["Large", *_FACE_PRICES], 85, 15),
        ],
        [
            *[(40, _NAILS), (450, ["Large", *_FACE_PRICES], 85, 15)],
            (330, ["Small", *_NAIL_PRICES], 85, 15),
        ],
        [(40, _NAIL_PRICES), (70, _NAILS), (330, _FACE_PRICES), (400, _FACE)],
        [
            (40, [f"{n} {p}" for n, p in zip(_NAILS, _NAIL_PRICES)]),
            (250, _FACE_PRICES),
            (275, _FACE),
            (450, ["Standard", "Extra", "Short", "Long"]),
        ],
        [(40, _NAILS), (330, ["501", "503", "519", "526"]), (355, _FACE)],
        [
            (40, ["The rate rose", "again, while wages", "did not", "follow"]),
            (400, ["31", "8", "55", "12"]),
        ],
        [(40, _NAILS), (400, _NAIL_PRICES, 92, 15)],
        [(40, _NAILS), (400, ["$20", *_NAIL_PRICES], 85, 15)],
        [(40, _NAILS, 100, 30), (40, _FACE, 107, 30), (400, _NAIL_PRICES, 104, 30)],
        [(40, _NAILS), (330, _NAIL_PRICES), (450, ["$8 - $11"], 130, 15)],
        [(40, _NAILS), (330, ["$9", "$14", "$10", "N/A"]), (450, _FACE_PRICES)],
        [(40, _NAILS), (330, _NAIL_PRICES), (450, _FACE_PRICES[:3])],
        [(40, _NAILS), (330, _NAIL_PRICES[:3]), (450, _FACE_PRICES)],
        [(40, _NAILS), (330, _NAIL_PRICES[:3]), (450, ["", "", "", "$8"])],
        [
            (40, [*_NAILS, *_FACE]),
            (330, ["$9", "", "$14", "", "$10", "", "$12"]),
            (450, ["", "$35", "", "$60", "", "$22", "", "$8"]),
        ],
        [(40, _NAILS), (330, [*_NAIL_PRICES[:3], "Free"]), (450, _FACE_PRICES)],
        [
            *[(40, ["Item", *_NAILS], 85, 15), (450, ["Large", *_FACE_PRICES], 85, 15)],
            (330, ["Small", "from 9", *_NAIL_PRICES[1:]], 85, 15),
        ],
        [(40, _NAILS), (400, ["$9", "$14"])],
    ],
    ids = [
        "scale of a chart",
        "scale of a chart in thousands",
        "scale of a chart in thousands with points",
        "logarithmic scale of a chart",
        "the right column of prices read first",
        "the right column of prices read and drawn first",
        "prices before names",
        "prices before names with trailing notes",
        "form numbers",
        "running text",
        "prices between the lines",
        "a price above the first name",
        "between two lines",
        "a price range in one row",
        "a price not given",
        "no last price in the second column",
        "no last price in the first column",
        "a second column with only the price the first lacks",
        "money out and money in",
        "a word as the last price",
        "words between a heading and its prices",
        "two prices alone",
    ],
)
def test_pdf_markdown_leaves_doubtful_numbers_where_they_are(tmp_path, monkeypatch, columns):
    from core.rag import parsers

    lines = _page_of_lists(tmp_path, monkeypatch, *columns)
    monkeypatch.setattr(parsers, "_amounts_beside_names", lambda blocks, is_read: {}, raising = False)
    assert lines == _page_of_lists(tmp_path, monkeypatch, *columns)


def test_pdf_markdown_keeps_the_amounts_of_a_ruled_table_out_of_the_address_beside_it(
    tmp_path, monkeypatch
):
    address = (40, ["Acme Limited", "Rose Street 14", "London", "United Kingdom"])
    table = (306, ["501", "519", "503", "526"]), (406, _NAIL_PRICES)
    headed = (306, ["Item", *table[0][1]], 85, 15), (406, ["Amount", *_NAIL_PRICES], 85, 15)
    lines = _page_of_lists(tmp_path, monkeypatch, address, *headed)
    assert set(lines) >= {*address[1], *table[0][1], *_NAIL_PRICES}
    rules = [(300, 89 + 15 * i, 500, 90 + 15 * i) for i in range(5)]
    rows = [(300, 89 + 15 * i, 500, 104 + 15 * i) for i in range(4)]
    for drawn in (rules, rows):
        lines = _page_of_lists(tmp_path, monkeypatch, address, *table, rules = drawn)
        assert set(lines) >= {*address[1], *_NAIL_PRICES}
    boxes = [(400, top, 500, bottom) for _, top, _, bottom in rules]
    lines = _page_of_lists(tmp_path, monkeypatch, (40, _NAILS), table[1], rules = boxes)
    assert lines == ["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"]


def test_pdf_markdown_keeps_prices_behind_their_names_beside_a_table(tmp_path, monkeypatch):
    def draw(page):
        page.insert_text((60, 300), _NAILS, fontsize = 10, lineheight = 1.5)
        page.insert_text((240, 300), _NAIL_PRICES, fontsize = 10, lineheight = 1.5)

    text = _text_of_a_page_with_a_table(tmp_path, monkeypatch, draw)
    assert "Luxury Manicure $14\n" in text and _ROWS[0] in text.replace("<br>", "")


def _docx_with_table(path):
    import docx

    document = docx.Document()
    document.add_paragraph("Intro before table.")
    table = document.add_table(rows = 2, cols = 2)
    table.cell(0, 0).text = "NAME"
    table.cell(0, 1).text = "SCORE"
    table.cell(1, 0).text = "Alice"
    table.cell(1, 1).text = "97pts"
    document.add_paragraph("Outro after table.")
    document.save(str(path))


def test_docx_extracts_table_cells(tmp_path):
    # document.paragraphs drops tables; cells are pipe-joined, which the preview locator anchors on.
    pytest.importorskip("docx")
    from core.rag import parsers

    docx_path = tmp_path / "t.docx"
    _docx_with_table(docx_path)
    text = "\n".join(p.text for p in parsers.parse(str(docx_path)))
    assert all(v in text for v in ("NAME", "SCORE", "Alice", "97pts"))
    assert "Alice | 97pts" in text
    assert text.index("Intro") < text.index("NAME") < text.index("Outro")


def test_docx_table_keeps_columns_and_collapses_cell_newlines(tmp_path):
    document, docx, parsers = _shared_setup_1()
    table = document.add_table(rows = 2, cols = 3)
    table.cell(0, 0).text = "A"
    table.cell(0, 1).text = ""
    table.cell(0, 2).text = "C"
    multiline = table.cell(1, 0)
    multiline.text = "line1"
    multiline.add_paragraph("line2")
    table.cell(1, 1).text = "mid"
    table.cell(1, 2).text = "end"
    path = tmp_path / "aligned.docx"
    document.save(str(path))

    text = "\n".join(p.text for p in parsers.parse(str(path)))
    assert "A |  | C" in text
    assert "line1 line2 | mid | end" in text


def test_docx_table_merged_cell_keeps_grid_alignment(tmp_path):
    document, docx, parsers = _shared_setup_1()
    table = document.add_table(rows = 2, cols = 3)
    table.cell(0, 0).text = "WIDE"
    table.cell(0, 2).text = "END"
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(1, 0).text = "a"
    table.cell(1, 1).text = "b"
    table.cell(1, 2).text = "c"
    path = tmp_path / "merged.docx"
    document.save(str(path))

    text = "\n".join(p.text for p in parsers.parse(str(path)))
    assert text.count("WIDE") == 1
    assert "WIDE |  | END" in text
    assert "a | b | c" in text


def test_docx_table_pads_omitted_grid_columns(tmp_path):
    pytest.importorskip("docx")
    import docx
    from docx.oxml.ns import qn

    from core.rag import parsers

    document = docx.Document()
    table = document.add_table(rows = 2, cols = 3)
    table.cell(0, 0).text = "H1"
    table.cell(0, 1).text = "H2"
    table.cell(0, 2).text = "H3"
    tr = table.rows[1]._tr
    tr.remove(tr.tc_lst[0])
    trPr = tr.get_or_add_trPr()
    trPr.insert(0, trPr.makeelement(qn("w:gridBefore"), {qn("w:val"): "1"}))
    table.rows[1].cells[0].text = "X"
    path = tmp_path / "gap.docx"
    document.save(str(path))

    text = "\n".join(p.text for p in parsers.parse(str(path)))
    assert " | X | " in text


def test_docx_flattens_nested_table(tmp_path):
    document, docx, parsers = _shared_setup_1()
    outer = document.add_table(rows = 1, cols = 1).cell(0, 0)
    outer.text = "outer"
    nested = outer.add_table(rows = 1, cols = 2)
    nested.cell(0, 0).text = "NESTED-A"
    nested.cell(0, 1).text = "NESTED-B"
    path = tmp_path / "nested.docx"
    document.save(str(path))

    text = "\n".join(p.text for p in parsers.parse(str(path)))
    assert "NESTED-A | NESTED-B" in text


def test_docx_nested_table_keeps_in_cell_order(tmp_path):
    document, docx, parsers = _shared_setup_1()
    cell = document.add_table(rows = 1, cols = 1).cell(0, 0)
    cell.text = "before"
    nested = cell.add_table(rows = 1, cols = 2)
    nested.cell(0, 0).text = "NESTED-A"
    nested.cell(0, 1).text = "NESTED-B"
    cell.add_paragraph("after")
    path = tmp_path / "nested_order.docx"
    document.save(str(path))

    text = "\n".join(p.text for p in parsers.parse(str(path)))
    assert text.index("before") < text.index("NESTED-A") < text.index("after")


def test_docx_table_vertical_merge_emitted_once(tmp_path):
    document, docx, parsers = _shared_setup_1()
    table = document.add_table(rows = 3, cols = 2)
    table.cell(0, 0).merge(table.cell(1, 0)).merge(table.cell(2, 0)).text = "SECTION"
    table.cell(0, 1).text = "r0"
    table.cell(1, 1).text = "r1"
    table.cell(2, 1).text = "r2"
    path = tmp_path / "vmerge.docx"
    document.save(str(path))

    text = "\n".join(p.text for p in parsers.parse(str(path)))
    assert text.count("SECTION") == 1
    assert "SECTION | r0" in text and " | r1" in text and " | r2" in text


_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_DOCX_XMLNS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:v="urn:schemas-microsoft-com:vml" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
)


def _docx_from_xml(tmp_path, *fragments):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml

    section = document.element.body[-1]
    for element in list(parse_xml(f"<w:body {_DOCX_XMLNS}>{''.join(fragments)}</w:body>")):
        section.addprevious(element)
    path = tmp_path / "xml.docx"
    document.save(str(path))
    return "\n".join(p.text for p in parsers.parse(str(path)))


def _r(text):
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def test_docx_reads_tracked_insertions_not_deletions(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        "<w:p>"
        + _r("The fee is ")
        + '<w:del w:id="1" w:author="a"><w:r><w:delText>ten</w:delText><w:tab/></w:r></w:del>'
        + f'<w:ins w:id="2" w:author="a">{_r("twelve")}</w:ins>'
        + f'<w:moveFrom w:id="3" w:author="a">{_r(" moved away")}</w:moveFrom>'
        + _r(" euros.")
        + "</w:p>",
    )
    assert text == "The fee is twelve euros."


def test_docx_skips_explicitly_hidden_runs(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{_r('Launch date: ')}"
        "<w:r><w:rPr><w:vanish/></w:rPr><w:t>April 2</w:t><w:tab/></w:r>"
        '<w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>June 9</w:t></w:r>'
        f"{_r('.')}</w:p>",
        "<w:tbl><w:tr><w:tc><w:p>"
        '<w:r><w:rPr><w:vanish w:val="on"/></w:rPr><w:t>3000</w:t></w:r>'
        f"{_r('5000')}</w:p></w:tc></w:tr></w:tbl>",
    )
    assert text == "Launch date: June 9.\n5000"


def test_docx_reads_content_controls_fields_and_smart_tags(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{_r('Client: ')}<w:sdt><w:sdtPr/><w:sdtContent>{_r('Acme Corp')}</w:sdtContent></w:sdt></w:p>",
        f"<w:sdt><w:sdtPr/><w:sdtContent><w:p>{_r('Block control')}</w:p></w:sdtContent></w:sdt>",
        f'<w:p><w:fldSimple w:instr=" DOCPROPERTY Company ">{_r("Field result")}</w:fldSimple></w:p>',
        f'<w:p><w:smartTag w:uri="urn:x" w:element="place">{_r("Smart tag")}</w:smartTag></w:p>',
        f'<w:customXml w:element="clause"><w:p>{_r("Custom XML")}</w:p></w:customXml>',
    )
    assert text == "Client: Acme Corp\nBlock control\nField result\nSmart tag\nCustom XML"


def test_docx_table_cells_read_content_controls_and_insertions(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        "<w:tbl><w:tr>"
        f"<w:tc><w:p>{_r('Owner')}</w:p></w:tc>"
        f"<w:tc><w:sdt><w:sdtPr/><w:sdtContent><w:p>{_r('Ada')}</w:p></w:sdtContent></w:sdt></w:tc>"
        f'<w:tc><w:p><w:ins w:id="1" w:author="a">{_r("Engineer")}</w:ins></w:p></w:tc>'
        "</w:tr></w:tbl>",
    )
    assert text == "Owner | Ada | Engineer"


def test_docx_reads_text_box_once_after_its_paragraph(tmp_path):
    # Word writes a text box twice: the DrawingML shape and a VML fallback copy.
    box = f"<w:txbxContent><w:p>{_r('Callout')}</w:p></w:txbxContent>"
    text = _docx_from_xml(
        tmp_path,
        "<w:p>"
        + _r("Host line")
        + "<w:r><mc:AlternateContent>"
        + f'<mc:Choice Requires="wps"><w:drawing><wps:wsp><wps:txbx>{box}</wps:txbx></wps:wsp></w:drawing></mc:Choice>'
        + f"<mc:Fallback><w:pict><v:shape><v:textbox>{box}</v:textbox></v:shape></w:pict></mc:Fallback>"
        + "</mc:AlternateContent></w:r></w:p>",
    )
    assert text == "Host line\nCallout"


def test_docx_drops_text_box_inside_tracked_deletion_or_move(tmp_path):
    def box(text):
        shape = f"<w:txbxContent><w:p>{_r(text)}</w:p></w:txbxContent>"
        return f"<w:r><w:pict><v:shape><v:textbox>{shape}</v:textbox></v:shape></w:pict></w:r>"

    text = _docx_from_xml(
        tmp_path,
        "<w:p>"
        + _r("Kept")
        + f'<w:del w:id="1" w:author="a">{box("Deleted box")}</w:del>'
        + f'<w:moveFrom w:id="2" w:author="a">{box("Moved-away box")}</w:moveFrom>'
        + "</w:p>",
    )
    assert text == "Kept"


def test_docx_reads_ruby_base_without_its_guide(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        f"<w:p><w:r><w:ruby><w:rubyPr/><w:rt>{_r('kanji')}</w:rt><w:rubyBase>{_r('漢字')}</w:rubyBase></w:ruby></w:r></w:p>",
    )
    assert text == "漢字"


def test_docx_reads_one_branch_of_alternate_content(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        "<w:p><mc:AlternateContent>"
        f'<mc:Choice Requires="w14">{_r("Preferred")}</mc:Choice>'
        f"<mc:Fallback>{_r('Fallback')}</mc:Fallback>"
        "</mc:AlternateContent></w:p>",
    )
    assert text == "Preferred"


def _legacy_checkbox(state):
    return (
        f'<w:r><w:fldChar w:fldCharType="begin"><w:ffData><w:checkBox><w:sizeAuto/>{state}</w:checkBox>'
        "</w:ffData></w:fldChar></w:r>"
        '<w:r><w:instrText xml:space="preserve"> FORMCHECKBOX </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )


def test_docx_keeps_ticked_state_of_legacy_form_checkboxes(tmp_path):
    ticked = _legacy_checkbox('<w:default w:val="0"/><w:checked/>')
    unticked = _legacy_checkbox('<w:default w:val="0"/>')
    ticked_by_default = _legacy_checkbox("<w:default/>")
    cleared = _legacy_checkbox('<w:default w:val="1"/><w:checked w:val="0"/>')
    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{_r('Smoker: ')}{ticked}{_r(' Yes ')}{unticked}{_r(' No')}</w:p>",
        f"<w:tbl><w:tr><w:tc><w:p>{_r('Allergies')}</w:p></w:tc>"
        f"<w:tc><w:p>{ticked_by_default}{_r(' Yes ')}{cleared}{_r(' No')}</w:p></w:tc></w:tr></w:tbl>",
    )
    assert text == "Smoker: ☒ Yes ☐ No\nAllergies | ☒ Yes ☐ No"


def test_docx_legacy_checkbox_sharing_a_run_with_its_label_stays_in_place(tmp_path):
    def labelled_box(label, state):
        return (
            f'<w:r><w:t xml:space="preserve">{label}</w:t><w:fldChar w:fldCharType="begin">'
            f"<w:ffData><w:checkBox>{state}</w:checkBox></w:ffData></w:fldChar></w:r>"
            '<w:r><w:instrText xml:space="preserve"> FORMCHECKBOX </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        )

    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{labelled_box('Smoker: ', '')}{labelled_box(' Yes ', '<w:checked/>')}{_r(' No')}</w:p>",
    )
    assert text == "Smoker: ☐ Yes ☒ No"


def _sym(font, char):
    return f'<w:sym w:font="{font}" w:char="{char}"/>'


def test_docx_keeps_symbol_font_characters(tmp_path):
    def run(*parts):
        return "<w:r>" + "".join(parts) + "</w:r>"

    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{_r('Smoker: ')}{run(_sym('Wingdings', 'F0FE'))}{_r(' Yes ')}"
        f"{run(_sym('Wingdings', 'F0A8'))}{_r(' No')}</w:p>",
        f"<w:p>{_r('Escalate if temperature ')}{run(_sym('Symbol', 'F0B3'))}{_r(' 38')}"
        f"{run(_sym('SYMBOL', 'B0'))}{_r('C')}</w:p>",
        f"<w:p>{run('<w:t>Dose: 5 mg</w:t><w:tab/>', _sym('Symbol', 'F0B1'), '<w:t>0.5</w:t>')}</w:p>",
        f"<w:p>{run(_sym('Wingdings 2', 'F054'), _sym('Webdings', 'F061'), _sym('Arial', '2713'), _sym('Symbol', '221E'))}"
        f"{run(_sym('Unknown', 'F041'), _sym('Symbol', 'zz'))}</w:p>",
        f"<w:p><m:oMath><m:r><m:t>x</m:t></m:r><m:r>{_sym('Symbol', 'F0B3')}</m:r><m:r><m:t>1</m:t></m:r>"
        f"{run(_sym('Symbol', 'F0B1'))}<m:r><m:t>e</m:t></m:r></m:oMath></w:p>",
    )
    assert (
        text == "Smoker: 🗹 Yes 🞎 No\nEscalate if temperature ≥ 38°C\nDose: 5 mg\t±0.5\n☒✔✓∞\nx≥1±e"
    )


def _m(text):
    return f'<m:r><w:rPr><w:rFonts w:ascii="Cambria Math"/></w:rPr><m:t>{text}</m:t></m:r>'


def test_docx_keeps_equations_where_they_appear(tmp_path):
    half = f"<m:f><m:fPr><m:ctrlPr><w:rPr><w:i/></w:rPr></m:ctrlPr></m:fPr><m:num>{_m('1')}</m:num><m:den>{_m('2')}</m:den></m:f>"
    squared = f"<m:sSup><m:e>{_m('v')}</m:e><m:sup>{_m('2')}</m:sup></m:sSup>"
    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{_r('The kinetic energy is ')}<m:oMath>{_m('E=')}{half}{_m('m')}{squared}</m:oMath>{_r(' joules.')}</w:p>",
        f"<w:p><m:oMathPara><m:oMathParaPr/><m:oMath>{_m('F=ma')}</m:oMath><m:oMath>{_m('p=mv')}</m:oMath></m:oMathPara></w:p>",
    )
    assert text == "The kinetic energy is E=\\frac{1}{2}mv^{2} joules.\nF=ma\np=mv"


def test_docx_table_cells_keep_equations_without_deleted_parts(tmp_path):
    root = f"<m:rad><m:radPr><m:degHide m:val=\"1\"/></m:radPr><m:deg/><m:e>{_m('x')}</m:e></m:rad>"
    text = _docx_from_xml(
        tmp_path,
        "<w:tbl><w:tr>"
        f"<w:tc><w:p>{_r('Work')}</w:p></w:tc>"
        f"<w:tc><w:p><m:oMath>{_m('W=F')}<m:d><m:e>{_m('a+b')}</m:e></m:d>"
        f'<w:del w:id="1" w:author="a">{_m("+c")}</w:del>{root}</m:oMath></w:p></w:tc>'
        "</w:tr></w:tbl>",
    )
    assert text == "Work | W=F(a+b)\\sqrt{x}"


def test_docx_equations_keep_binomials_and_skip_hidden_phantoms(tmp_path):
    binom = f'<m:d><m:e><m:f><m:fPr><m:type m:val="noBar"/></m:fPr><m:num>{_m("n")}</m:num><m:den>{_m("k")}</m:den></m:f></m:e></m:d>'
    phantom = (
        f'<m:phant><m:phantPr><m:show m:val="off"/></m:phantPr><m:e>{_m("xyz")}</m:e></m:phant>'
    )
    text = _docx_from_xml(
        tmp_path, f"<w:p><m:oMath>{binom}{_m('a')}{phantom}{_m('b')}</m:oMath></w:p>"
    )
    assert text == "({n \\atop k})ab"


def test_docx_equations_keep_bars_and_group_characters(tmp_path):
    mean = f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{_m("x")}</m:e></m:bar>'
    brace = f"<m:limLow><m:e><m:groupChr><m:e>{_m('a+b')}</m:e></m:groupChr></m:e><m:lim>{_m('n')}</m:lim></m:limLow>"
    arrow = f'<m:groupChr><m:groupChrPr><m:chr m:val="→"/><m:pos m:val="top"/></m:groupChrPr><m:e>{_m("Δ")}</m:e></m:groupChr>'
    text = _docx_from_xml(
        tmp_path, f"<w:p><m:oMath>{mean}{_m('=')}{brace}{_m(',')}{arrow}</m:oMath></w:p>"
    )
    assert text == "\\overline{x}=\\underbrace{a+b}_{n},\\overset{→}{Δ}"


# Same cases and expected text as the chat attachment reader's test (attachment-preview-text.test.ts).
_OMML_CASES = [
    (
        '<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr><m:sub>{i=1}</m:sub><m:sup>{n}</m:sup><m:e>{i}</m:e></m:nary>',
        "∑_{i=1}^{n}i",
    ),
    ("<m:nary><m:sub>{0}</m:sub><m:sup>{1}</m:sup><m:e>{x}</m:e></m:nary>", "∫_{0}^{1}x"),
    (
        "<m:sSubSup><m:e>{x}</m:e><m:sub>{i}</m:sub><m:sup>{2}</m:sup></m:sSubSup><m:sSub><m:e>{a}</m:e><m:sub>{0}</m:sub></m:sSub>",
        "x_{i}^{2}a_{0}",
    ),
    ("<m:sPre><m:sub>{6}</m:sub><m:sup>{14}</m:sup><m:e>{C}</m:e></m:sPre>", "{}_{6}^{14}C"),
    ("<m:limUpp><m:e>{x}</m:e><m:lim>{def}</m:lim></m:limUpp>", "x^{def}"),
    ("<m:limLow><m:e>{lim}</m:e><m:lim>{n→∞}</m:lim></m:limLow>", "lim_{n→∞}"),
    (
        '<m:f><m:fPr><m:type m:val="noBar"/></m:fPr><m:num>{n}</m:num><m:den>{k}</m:den></m:f>'
        '<m:phant><m:phantPr><m:show m:val="off"/></m:phantPr><m:e>{xyz}</m:e></m:phant>',
        "{n \\atop k}",
    ),
    (
        "<m:acc><m:e>{θ}</m:e></m:acc><m:rad><m:deg>{3}</m:deg><m:e>{y}</m:e></m:rad>",
        "θ̂\\sqrt[3]{y}",
    ),
    (
        '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg>{3}</m:deg><m:e>{x}</m:e></m:rad>'
        '<m:nary><m:naryPr><m:chr m:val="∑"/><m:subHide m:val="0"/><m:supHide/></m:naryPr><m:sub>{k}</m:sub><m:sup>{n}</m:sup><m:e>{a}</m:e></m:nary>',
        "\\sqrt{x}∑_{k}a",
    ),
    ("<m:func><m:fName>{sin}</m:fName><m:e>{x}</m:e></m:func>", "sin x"),
    (
        "<m:m><m:mr><m:e>{a}</m:e><m:e>{b}</m:e></m:mr><m:mr><m:e>{c}</m:e><m:e>{d}</m:e></m:mr></m:m>",
        "a & b \\\\ c & d",
    ),
    ("<m:eqArr><m:e>{x=1}</m:e><m:e>{y=2}</m:e></m:eqArr>", "x=1\ny=2"),
    (
        '<m:d><m:e>{a}</m:e><m:e>{b}</m:e></m:d><m:d><m:dPr><m:begChr m:val="["/><m:endChr m:val=""/></m:dPr><m:e>{c}</m:e></m:d>',
        "(a|b)[c",
    ),
    (
        '<m:bar><m:e>{x}</m:e></m:bar><m:groupChr><m:groupChrPr><m:chr m:val="⏞"/><m:pos m:val="top"/></m:groupChrPr><m:e>{y}</m:e></m:groupChr>'
        '<m:groupChr><m:groupChrPr><m:chr m:val="←"/></m:groupChrPr><m:e>{z}</m:e></m:groupChr>',
        "\\underline{x}\\overbrace{y}\\underset{←}{z}",
    ),
    (
        '{a}<w:r><w:t xml:space="preserve"> if </w:t></w:r>'
        "<w:sdt><w:sdtPr><w:showingPlcHdr/></w:sdtPr><w:sdtContent>{prompt}</w:sdtContent></w:sdt>{b}",
        "a if b",
    ),
]


@pytest.mark.parametrize(("omml", "expected"), _OMML_CASES)
def test_docx_equation_structures(tmp_path, omml, expected):
    filled = re.sub(r"\{([^{}]*)\}", lambda match: _m(match.group(1)), omml)
    text = _docx_from_xml(tmp_path, f"<w:p><m:oMath>{filled}</m:oMath></w:p>")
    assert text == expected


def test_docx_keeps_rows_and_cells_wrapped_in_content_controls(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    ns = nsdecls("w")
    table = document.add_table(rows = 1, cols = 2)
    table.cell(0, 0).text = "Name"
    tr = table.rows[0]._tr
    tc = table.cell(0, 1)._tc
    tr.remove(tc)
    tr.append(
        parse_xml(
            f"<w:sdt {ns}><w:sdtContent><w:tc><w:p><w:r><w:t>CELL-WRAPPED</w:t></w:r></w:p></w:tc>"
            "</w:sdtContent></w:sdt>"
        )
    )
    table._tbl.append(
        parse_xml(
            f"<w:sdt {ns}><w:sdtContent><w:sdt><w:sdtContent><w:tr>"
            "<w:tc><w:p><w:r><w:t>ROW-A</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>ROW-B</w:t></w:r></w:p></w:tc>"
            "</w:tr></w:sdtContent></w:sdt></w:sdtContent></w:sdt>"
        )
    )
    path = tmp_path / "wrapped.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert "Name | CELL-WRAPPED" in text
    assert "ROW-A | ROW-B" in text


def test_docx_skips_placeholder_text_and_keeps_field_and_bidi_runs(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    ns = nsdecls("w")

    def sdt(props, inner):
        return parse_xml(
            f"<w:sdt {ns}><w:sdtPr>{props}</w:sdtPr><w:sdtContent>{inner}</w:sdtContent></w:sdt>"
        )

    body = document.element.body
    body.insert(
        len(body) - 1,
        sdt("<w:showingPlcHdr/>", "<w:p><w:r><w:t>BLOCK-PROMPT</w:t></w:r></w:p>"),
    )
    p = document.add_paragraph("Name: ")._p
    p.append(sdt("<w:showingPlcHdr/>", "<w:r><w:t>Click or tap here to enter text.</w:t></w:r>"))
    p = document.add_paragraph("Client: ")._p
    p.append(sdt('<w:showingPlcHdr w:val="0"/>', "<w:r><w:t>ACME</w:t></w:r>"))
    p = document.add_paragraph("Ref ")._p
    p.append(
        parse_xml(
            f'<w:fldSimple {ns} w:instr=" MERGEFIELD Name "><w:r><w:t>FIELD</w:t></w:r></w:fldSimple>'
        )
    )
    p.append(parse_xml(f'<w:dir {ns} w:val="rtl"><w:r><w:t> RTL</w:t></w:r></w:dir>'))
    table = document.add_table(rows = 1, cols = 2)
    table.cell(0, 0).text = "Owner"
    table.cell(0, 1)._tc.append(
        sdt("<w:showingPlcHdr/>", "<w:p><w:r><w:t>CELL-PROMPT</w:t></w:r></w:p>")
    )
    path = tmp_path / "placeholders.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert "PROMPT" not in text and "Click or tap" not in text
    assert "Client: ACME" in text
    assert "Ref FIELD RTL" in text
    assert "Owner | " in text


def test_docx_skips_placeholder_rows_and_cells_but_keeps_columns(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    ns = nsdecls("w")
    table = document.add_table(rows = 1, cols = 3)
    table.cell(0, 0).text = "Name"
    table.cell(0, 2).text = "END"
    tr = table.rows[0]._tr
    tc = table.cell(0, 1)._tc
    idx = tr.index(tc)
    tr.remove(tc)
    tr.insert(
        idx,
        parse_xml(
            f"<w:sdt {ns}><w:sdtPr><w:showingPlcHdr/></w:sdtPr><w:sdtContent>"
            "<w:tc><w:p><w:r><w:t>CELL-PROMPT</w:t></w:r></w:p></w:tc></w:sdtContent></w:sdt>"
        ),
    )
    table._tbl.append(
        parse_xml(
            f"<w:sdt {ns}><w:sdtPr><w:showingPlcHdr/></w:sdtPr><w:sdtContent><w:tr>"
            "<w:tc><w:p><w:r><w:t>ROW-PROMPT</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p/></w:tc><w:tc><w:p/></w:tc></w:tr></w:sdtContent></w:sdt>"
        )
    )
    path = tmp_path / "placeholder_cells.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert "PROMPT" not in text
    assert "Name |  | END" in text


def test_docx_numbers_visible_note_references_and_marks_the_body(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.opc.constants import CONTENT_TYPE as CT, RELATIONSHIP_TYPE as RT
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part
    from docx.oxml import parse_xml

    def note(kind, note_id, text):
        return f'<w:{kind} w:id="{note_id}"><w:p><w:r><w:{kind}Ref/></w:r>{_r(" " + text)}</w:p></w:{kind}>'

    def notes(kind, body):
        return (
            f"<w:{kind}s {_DOCX_XMLNS}>"
            f'<w:{kind} w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:{kind}>'
            f'<w:{kind} w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:{kind}>'
            f"{body}</w:{kind}s>"
        ).encode()

    def ref(kind, note_id):
        return f'<w:r><w:{kind}Reference w:id="{note_id}"/></w:r>'

    section = document.element.body[-1]
    section.addprevious(
        parse_xml(
            f"<w:p {_DOCX_XMLNS}><w:del w:id=\"9\">{ref('footnote', 4)}</w:del>"
            f'<w:r><w:rPr><w:vanish/></w:rPr><w:footnoteReference w:id="5"/></w:r>'
            f"{_r('First.')}{ref('footnote', 2)}"
            f"{_r(' Second.')}{ref('footnote', 1)}{ref('endnote', 1)}"
            f"{_r(' ' + chr(0xE000) + '7' + chr(0xE001))}</w:p>"
        )
    )
    for kind, content_type, reltype, body in (
        (
            "footnote",
            CT.WML_FOOTNOTES,
            RT.FOOTNOTES,
            note("footnote", 1, "Source: LATER")
            + note("footnote", 2, "Source: EARLIER")
            + note("footnote", 3, "Source: UNREFERENCED")
            + note("footnote", 4, "Source: DELETED")
            + note("footnote", 5, "Source: HIDDEN"),
        ),
        ("endnote", CT.WML_ENDNOTES, RT.ENDNOTES, note("endnote", 1, "Source: ENDNOTEBODY")),
    ):
        part = Part(
            PackURI(f"/word/{kind}s.xml"), content_type, notes(kind, body), document.part.package
        )
        document.part.relate_to(part, reltype)
    path = tmp_path / "notes.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text == (
        "First.[1] Second.[2][i] \ue0007\ue001\n"
        "Footnotes\n[1] Source: EARLIER\n[2] Source: LATER\n[3] Source: UNREFERENCED\n"
        "Endnotes\n[i] Source: ENDNOTEBODY"
    )


def _sup(text):
    return f'<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


def test_docx_keeps_superscript_exponents(tmp_path):
    text = _docx_from_xml(
        tmp_path,
        f"<w:p>{_r('The tank holds 2.5 × 10')}{_sup('6')}{_r(' litres over 40 km')}{_sup('2')}{_r('.')}</w:p>",
        f"<w:p>{_r('Tolerance is 10')}{_sup('-')}{_sup('3')}{_r(' m')}</w:p>",
        f"<w:p>{_r('Due on the 1')}{_sup('st')}{_r(', as noted.')}{_sup('4')}{_r(' H')}"
        f'<w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr><w:t>2</w:t></w:r>{_r("O")}</w:p>',
        f"<w:p>{_r('As the clai')}{_r('m')}{_sup('1,2')}{_r(' states.')}</w:p>",
        f'<w:p>{_r("Line 10")}<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:br/><w:t>6</w:t></w:r>'
        f'{_r(" 10")}<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:tab/><w:t>6</w:t></w:r></w:p>',
    )
    assert text == (
        "The tank holds 2.5 × 10^6 litres over 40 km^2.\nTolerance is 10^-3 m\nDue on the 1st, as noted.4 H2O\n"
        "As the claim1,2 states.\nLine 10\n6 10\t6"
    )


def test_docx_keeps_list_numbers(tmp_path):
    document, docx, parsers = _shared_setup_1()
    document.add_paragraph("Lease terms")
    for clause in ("Rent is due on the first.", "Tenant pays utilities.", "No pets."):
        document.add_paragraph(clause, style = "List Number")
    path = tmp_path / "lease.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text == (
        "Lease terms\n1. Rent is due on the first.\n2. Tenant pays utilities.\n3. No pets."
    )


def test_docx_keeps_multilevel_list_numbers(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml

    levels = (("decimal", "%1."), ("decimal", "%1.%2"), ("lowerLetter", "(%3)"))
    document.part.numbering_part.element.append(
        parse_xml(
            f'<w:abstractNum {_DOCX_XMLNS} w:abstractNumId="90">'
            + "".join(
                f'<w:lvl w:ilvl="{i}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/>'
                f'<w:lvlText w:val="{text}"/></w:lvl>'
                for i, (fmt, text) in enumerate(levels)
            )
            + "</w:abstractNum>"
        )
    )
    document.part.numbering_part.element.append(
        parse_xml(f'<w:num {_DOCX_XMLNS} w:numId="90"><w:abstractNumId w:val="90"/></w:num>')
    )

    def item(level, text):
        return (
            f'<w:p {_DOCX_XMLNS}><w:pPr><w:numPr><w:ilvl w:val="{level}"/>'
            f'<w:numId w:val="90"/></w:numPr></w:pPr>{_r(text)}</w:p>'
        )

    section = document.element.body[-1]
    for level, clause in (
        (0, "Rent"),
        (1, "Amount"),
        (1, "Due date"),
        (2, "Weekdays"),
        (2, "Holidays"),
        (0, "Pets"),
        (1, "Dogs"),
    ):
        section.addprevious(parse_xml(item(level, clause)))
    path = tmp_path / "clauses.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text == (
        "1. Rent\n1.1 Amount\n1.2 Due date\n(a) Weekdays\n(b) Holidays\n2. Pets\n2.1 Dogs"
    )


def test_docx_list_numbers_count_placeholders_and_survive_huge_starts(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml

    numbering = document.part.numbering_part.element
    for num_id, start in ((91, "1"), (92, "9" * 4300)):
        numbering.append(
            parse_xml(
                f'<w:abstractNum {_DOCX_XMLNS} w:abstractNumId="{num_id}"><w:lvl w:ilvl="0">'
                f'<w:start w:val="{start}"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/>'
                "</w:lvl></w:abstractNum>"
            )
        )
        numbering.append(
            parse_xml(
                f'<w:num {_DOCX_XMLNS} w:numId="{num_id}"><w:abstractNumId w:val="{num_id}"/></w:num>'
            )
        )

    def item(num_id, text):
        return f'<w:p><w:pPr><w:numPr><w:numId w:val="{num_id}"/></w:numPr></w:pPr>{_r(text)}</w:p>'

    placeholder = (
        "<w:sdt><w:sdtPr><w:showingPlcHdr/></w:sdtPr>"
        f"<w:sdtContent>{item(91, 'Click here')}</w:sdtContent></w:sdt>"
    )
    body = (
        item(91, "First") + placeholder + item(91, "Third") + item(92, "Big") + item(92, "Bigger")
    )
    section = document.element.body[-1]
    for element in list(parse_xml(f"<w:body {_DOCX_XMLNS}>{body}</w:body>")):
        section.addprevious(element)
    path = tmp_path / "placeholder.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text.splitlines()[:2] == ["1. First", "3. Third"]
    assert text.splitlines()[-1].endswith(" Bigger")


def test_docx_numbers_paragraphs_through_the_default_style(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml

    number_style = document.styles["List Number"].element.find(f"{{{_W_NS}}}pPr/{{{_W_NS}}}numPr")
    normal = document.styles["Normal"].element
    p_pr = normal.find(f"{{{_W_NS}}}pPr")
    if p_pr is None:
        p_pr = parse_xml(f"<w:pPr {_DOCX_XMLNS}/>")
        normal.append(p_pr)
    p_pr.append(parse_xml(number_style.xml))
    document.add_paragraph("Rent")
    document.add_paragraph("Pets", style = "List Number")
    path = tmp_path / "default.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text == "1. Rent\n2. Pets"


def test_docx_style_inherits_its_list_from_the_base_style(tmp_path):
    document, docx, parsers = _shared_setup_1()
    from docx.oxml import parse_xml

    numbering = document.part.numbering_part.element
    numbering.append(
        parse_xml(
            f'<w:abstractNum {_DOCX_XMLNS} w:abstractNumId="93">'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
            '<w:lvlText w:val="%1."/></w:lvl>'
            '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
            '<w:lvlText w:val="%1.%2"/></w:lvl>'
            "</w:abstractNum>"
        )
    )
    numbering.append(
        parse_xml(f'<w:num {_DOCX_XMLNS} w:numId="93"><w:abstractNumId w:val="93"/></w:num>')
    )
    styles = document.styles.element
    for style_id, based_on, num_pr in (
        ("Clause1", "Normal", '<w:numId w:val="93"/>'),
        ("Clause2", "Clause1", '<w:ilvl w:val="1"/>'),
    ):
        styles.append(
            parse_xml(
                f'<w:style {_DOCX_XMLNS} w:type="paragraph" w:styleId="{style_id}">'
                f'<w:name w:val="{style_id}"/><w:basedOn w:val="{based_on}"/>'
                f"<w:pPr><w:numPr>{num_pr}</w:numPr></w:pPr></w:style>"
            )
        )
    for style, text in (
        ("Clause1", "Rent"),
        ("Clause2", "Amount"),
        ("Clause2", "Due date"),
        ("Clause1", "Pets"),
    ):
        document.add_paragraph(text, style = document.styles[style])
    path = tmp_path / "inherited.docx"
    document.save(str(path))

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text == "1. Rent\n1.1 Amount\n1.2 Due date\n2. Pets"


def test_docx_with_unreadable_numbering_still_parses(tmp_path):
    import zipfile

    document, docx, parsers = _shared_setup_1()
    document.add_paragraph("Hello body")
    for clause in ("Rent", "Pets"):
        document.add_paragraph(clause, style = "List Number")
    source = tmp_path / "source.docx"
    document.save(str(source))
    path = tmp_path / "broken.docx"
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(path, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename == "word/numbering.xml":
                data = b"<w:numbering broken"
            elif info.filename == "[Content_Types].xml":
                data = data.replace(
                    b"application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml",
                    b"application/octet-stream",
                )
            dst.writestr(info, data)

    text = "\n".join(pg.text for pg in parsers.parse(str(path)))
    assert text == "Hello body\nRent\nPets"


def _parse_html(tmp_path, body):
    from core.rag import parsers

    path = tmp_path / "page.html"
    path.write_text(f"<html><body>{body}</body></html>", encoding = "utf-8")
    return "\n".join(p.text for p in parsers.parse(str(path)))


def test_html_keeps_japanese_ruby_base_text(tmp_path):
    text = _parse_html(
        tmp_path,
        "まるで<ruby><rb>白銀</rb><rp>（</rp><rt>しろがね</rt><rp>）</rp></ruby>"
        "の鏡を<ruby><rb>磨</rb><rp>（</rp><rt>と</rt><rp>）</rp></ruby>ぎすましたような」<br />",
    )
    assert "まるで白銀の鏡を磨ぎすましたような」" in text
    assert "しろがね" not in text
    assert "と" not in text


def test_html_keeps_inline_elements_in_their_line(tmp_path):
    text = _parse_html(
        tmp_path,
        '<p>The <b>quick</b> brown fox jumps over the <a href="#">lazy</a> dog.</p>'
        "<p>It is un<b>believ</b>able.</p>",
    )
    assert text == "The quick brown fox jumps over the lazy dog.\nIt is unbelievable."


def test_html_keeps_superscript_exponents(tmp_path):
    text = _parse_html(
        tmp_path,
        "<p>Mass is 1.898×10<sup>27</sup> kg; MAX is 2<sup>53</sup> - 1.</p>"
        "<p>Tolerance is 10<sup>-3</sup> m over 40 km<sup>2</sup>.</p>"
        '<p>Held on the 21<sup>st</sup> of June.<sup>4</sup> See Smith<sup class="reference">[2]</sup>'
        ' and Jones<sup class="footnote-ref">3</sup>.</p>'
        "<p>As the clai<span>m</span><sup>1,2</sup> states.</p>",
    )
    assert text == (
        "Mass is 1.898×10^27 kg; MAX is 2^53 - 1.\nTolerance is 10^-3 m over 40 km^2.\n"
        "Held on the 21st of June.4 See Smith[2] and Jones3.\nAs the claim1,2 states."
    )


def test_html_footnote_links_stay_references(tmp_path):
    text = _parse_html(
        tmp_path,
        '<p>Smith<sup id="fnref:1"><a class="footnote-ref" href="#fn:1">1</a></sup>,'
        ' Jones<sup><a href="#user-content-fn-2" data-footnote-ref>2</a></sup> and'
        ' Lee<a href="#fn3" class="footnote-ref"><sup>3</sup></a> cover'
        ' <a href="/area">40 km<sup>2</sup></a>.</p>',
    )
    assert text == "Smith1, Jones2 and Lee3 cover 40 km^2."


def test_html_adjacent_buttons_stay_separate_words(tmp_path):
    text = _parse_html(
        tmp_path, "<p>Click <button>Accept</button><button>Decline</button> to go on.</p>"
    )
    assert text == "Click Accept Decline to go on."


def test_html_block_elements_start_new_lines(tmp_path):
    text = _parse_html(
        tmp_path,
        "<h1>Install <em>guide</em></h1><ul><li>One</li><li>Two <i>items</i></li></ul>"
        "<p>line one<br>line two</p><table><tr><td>cell a</td><td>cell b</td></tr></table>",
    )
    assert text == "Install guide\nOne\nTwo items\nline one\nline two\ncell a | cell b"


def test_html_ordered_lists_keep_their_numbers(tmp_path):
    text = _parse_html(
        tmp_path,
        "<ol><li>Unplug</li><li>Wait<ul><li>Note</li></ul></li></ol><ol start=4><li>Plug in</ol>"
        '<ol type="a"><li>Left<li value=5>Right</ol><ol reversed><li>Three<li>Two<li>One</ol>',
    )
    assert text == (
        "1. Unplug\n2. Wait\nNote\n4. Plug in\na. Left\ne. Right\n3. Three\n2. Two\n1. One"
    )


def test_html_check_boxes_keep_their_ticked_state(tmp_path):
    text = _parse_html(
        tmp_path,
        '<ul><li><input type="checkbox" checked> Ship</li><li><input type="checkbox"> Docs</li></ul>'
        '<ol><li><input type="checkbox" checked disabled />Test</ol>'
        '<p>Smoker:<input type="radio" checked> Yes <input type="radio"> No <input type="text"> Age</p>',
    )
    assert text == "☒ Ship\n☐ Docs\n1. ☒ Test\nSmoker: ☒ Yes ☐ No Age"


def test_html_text_inputs_keep_visible_values(tmp_path):
    text = _parse_html(
        tmp_path,
        '<p>Depot:<input value="Harbor &amp; Main" readonly>Open</p>'
        '<p>Bay:<input type="TEXT" value="B&#10;12" disabled></p>'
        '<p>Search:<input type="search" value="Spare parts"></p>'
        '<p>Contact:<input type="email" value="dispatch@example.invalid"></p>'
        '<p>Empty:<input placeholder="Example only" value=""></p>'
        '<p>Masked:<input type="password" type="text" value="masked-marker"></p>'
        '<p>Hidden:<input type="hidden" value="hidden-marker"></p>'
        '<p><input hidden value="attribute-marker"></p>'
        '<div hidden><input value="ancestor-marker"></div>'
        '<p>First:<input value="first" value="second"></p>',
    )
    assert text == (
        "Depot: Harbor & Main Open\nBay: B12\nSearch: Spare parts\n"
        "Contact: dispatch@example.invalid\nEmpty:\nMasked:\nHidden:\nFirst: first"
    )


def test_html_inputs_with_unknown_type_are_text_fields(tmp_path):
    text = _parse_html(
        tmp_path,
        '<p>Phone:<input type="phone" value="555 0100"></p>'
        '<p>Sent:<input type="datetime" value="Friday"></p>'
        '<p>Go:<input type="submit" value="Send"><input type="range" value="50"></p>',
    )
    assert text == "Phone: 555 0100\nSent: Friday\nGo:"


def test_html_number_and_date_inputs_keep_visible_values(tmp_path):
    shown = [
        ("number", "3"),
        ("number", "-2.5e3"),
        ("number", "-.50"),
        ("DATE", "2026-03-04"),
        ("date", "2000-02-29"),
        ("time", "14:30"),
        ("month", "2026-03"),
        ("week", "2026-W10"),
        ("week", "Week 10"),
        ("datetime-local", "2026-03-04T14:30"),
        ("datetime-local", "2024-02-29 14:30:05.010"),
    ]
    blank = [
        ("number", "1,000"),
        ("number", "3 "),
        ("number", "1e999"),
        ("date", "03/04/2026"),
        ("date", "0000-01-01"),
        ("date", "1900-02-29"),
        ("date", "2026-04-31"),
        ("time", "2:30"),
        ("datetime-local", "2026-02-30T14:30"),
        ("datetime-local", "2026-03-04T14:30Z"),
    ]
    text = _parse_html(
        tmp_path,
        "".join(
            f'<p>Field:<input type="{kind}" value="{value}"></p>' for kind, value in shown + blank
        )
        + '<p>Field:<input type="number" value="7" hidden></p>',
    )
    assert text.split("\n") == [f"Field: {value}" for _, value in shown] + ["Field:"] * (
        len(blank) + 1
    )


def test_html_list_numbers_stay_in_their_cell(tmp_path):
    text = _parse_html(tmp_path, '<table><tr><td><ol><li><img src="x"></td><td>B</td></tr></table>')
    assert text == "1. | B"


def test_html_unclosed_lists_parse_in_linear_time(tmp_path):
    import time

    started = time.perf_counter()
    text = _parse_html(tmp_path, "<ol>" * 20000 + "x" + "</p>" * 20000)
    assert text == "x"
    assert time.perf_counter() - started < 3


def test_html_table_rows_keep_their_columns(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><th>Plan</th><th>Price</th><th>Support</th><th>Seats</th></tr>"
        "<tr><td>Starter</td><td>$9</td><td><p>Email</p><p>Chat</p></td><td>1</td></tr>"
        "<tr><td>Team<td>$49<td><td>10</table><p>After</p>",
    )
    assert text == (
        "Plan | Price | Support | Seats\nStarter | $9 | Email Chat | 1\nTeam | $49 |  | 10\nAfter"
    )


def test_html_table_spans_keep_columns_aligned(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><th>Plan</th><th colspan=2>Price</th></tr>"
        "<tr><td rowspan=2>Pro</td><td>Monthly</td><td>$20</td></tr>"
        "<tr><td>Annual</td><td>$200</td></tr></table>",
    )
    assert text == "Plan | Price | \nPro | Monthly | $20\n | Annual | $200"


def test_html_trailing_rowspan_keeps_columns_aligned(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><td>Item</td><td rowspan=2>Notes</td></tr><tr><td>Next</td></tr></table>",
    )
    assert text == "Item | Notes\nNext | "


def test_html_table_preserves_preformatted_cell_whitespace(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><td><pre>a\n b<br>  c</pre></td><td>d</td></tr></table>",
    )
    assert text == "a\n b\n  c | d"


def test_html_layout_and_nested_tables_keep_their_lines(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><td><h1>Title</h1><p>Intro</p>"
        "<table><tr><td>Name<table><tr><td>x</td><td>y</td></tr></table></td><td>Value</td></tr></table>"
        "<p>Outro</p></td></tr></table>",
    )
    assert text == "Title\nIntro\nName | Value\nx | y\nOutro"


def test_html_text_after_a_nested_table_stays_in_its_parent_cell(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><td>Before<table><tr><td>x</td><td>y</td></tr></table>After</td>"
        "<td>Peer</td></tr></table>",
    )
    assert text == "Before After | Peer\nx | y"


def test_html_table_spans_are_capped_by_the_file_size(tmp_path):
    html = "<table><tr><td colspan=1000 rowspan=65534>x" + "<tr><td>a" * 2000
    text = _parse_html(tmp_path, html)
    assert text.count("a") == 2000 and len(text) < 4 * len(html)


def test_html_empty_rows_spend_the_span_budget(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><tr><td colspan=50 rowspan=65534>x" + "<tr>" * 100 + "<tr><td>a<td>b</table>",
    )
    assert text.splitlines()[-1] == "a | b"


def test_html_rowspan_stops_at_its_row_group(tmp_path):
    text = _parse_html(
        tmp_path,
        "<table><thead><tr><th rowspan=3>Plan</th><th>Price</th></tr></thead>"
        "<tbody><tr><td rowspan=0>Team</td><td>$49</td></tr><tr><td>$490</td></tr></tbody>"
        "<tbody><tr><td>Pro</td><td>$99</td></tr></tbody></table>",
    )
    assert text == "Plan | Price\nTeam | $49\n | $490\nPro | $99"


def test_html_tables_nested_past_the_depth_cap_read_as_blocks(tmp_path):
    text = _parse_html(tmp_path, "<table><tr><td>" * 32 + "<table><tr><td>a<td>b" + "<p>end")
    assert text == "a\nb\nend"


def test_html_stray_cell_end_keeps_words_apart(tmp_path):
    text = _parse_html(tmp_path, "<table><tr><td>Total</td>Note</td>Extra</tr></table>")
    assert text == "Note\nExtra\nTotal"


def test_html_legend_and_options_stay_separate_words(tmp_path):
    text = _parse_html(
        tmp_path,
        "<fieldset><legend>Size</legend>Pick one</fieldset>"
        "<select><option>Small</option><option>Large</option></select>",
    )
    assert text == "Size\nPick one\nSmall\nLarge"


def test_html_keeps_text_after_the_last_block(tmp_path):
    text = _parse_html(tmp_path, "<p>First</p>Trailing <b>text</b>")
    assert text == "First\nTrailing text"


def test_html_pre_keeps_its_layout(tmp_path):
    text = _parse_html(tmp_path, "<p>Code:</p><pre>def f():\n    return 1</pre>")
    assert text == "Code:\ndef f():\n    return 1"


def test_html_textarea_keeps_its_layout_and_svg_labels_stay_apart(tmp_path):
    text = _parse_html(
        tmp_path,
        "<textarea>line one\n    indented</textarea>"
        '<svg><text x="0">Revenue</text><text x="0" y="20">Cost</text></svg>',
    )
    assert text == "line one\n    indented\nRevenue\nCost"


def test_html_positioned_svg_tspans_are_separate_labels(tmp_path):
    text = _parse_html(
        tmp_path,
        '<svg><text><tspan x="0" y="0">Revenue</tspan><tspan x="0" dy="20">Cost</tspan>'
        "</text><text>Bold<tspan>er</tspan></text></svg>",
    )
    assert text == "Revenue\nCost\nBolder"


def test_html_skips_script_style_and_template(tmp_path):
    text = _parse_html(
        tmp_path,
        "<p>Visible</p><script>var x = 1;</script><style>p { color: red }</style>"
        "<template><p>Inert until cloned</p></template>",
    )
    assert text == "Visible"


def test_html_keeps_declarative_shadow_root_text(tmp_path):
    text = _parse_html(
        tmp_path,
        '<my-card><template shadowrootmode="open"><p>Shadow text</p>'
        "<template><p>inert</p></template></template></my-card><p>After</p>",
    )
    assert text == "Shadow text\nAfter"


def test_html_template_blocks_do_not_split_visible_text(tmp_path):
    text = _parse_html(tmp_path, "<p>Hello <template><div>hidden</div></template>world</p>")
    assert text == "Hello world"


@pytest.mark.parametrize(
    "body, expected",
    [
        ('<p>inter<span epub:type="pagebreak" id="p12">12</span>rupted</p>', "interrupted"),
        ('<p>quick<a role="doc-pagebreak"> <b>Page 12</b> </a>brown</p>', "quick brown"),
        ('<p>quick<span role="doc-pagebreak">12 </span>brown</p>', "quick brown"),
        ('<pre>A<span role="doc-pagebreak"> 12\n </span>B</pre>', "A \n B"),
        ('A<div epub:type="pagebreak">13</div>B', "A\nB"),
        ('<ol><li><span epub:type="pagebreak">12</span>Start</li></ol>', "1. Start"),
        (
            '<p>A <span epub:type="pagebreak"><span role="doc-pagebreak">1</span>2</span> B</p>',
            "A B",
        ),
        ('<p>A <span role="doc-pagebreak">Read this</span> B</p>', "A Read this B"),
        ('<p>A <span epub:type="pagebreak">12 B</p>', "A 12 B"),
        ('<p>A <span epub:type="pagebreak">12</p><p>B</p>', "A 12\nB"),
        ('<p role="doc-pagebreak">12<p>B</p>', "12\nB"),
        ('<p role="doc-pagebreak">12<p hidden>Skip</p><p>B</p>', "12\nB"),
        ('<div role="doc-pagebreak"><p>12</p><p>B</p></div>', "12\nB"),
        # a second <a> ends the first in a browser, so the marker's end is unknown
        ('Amount <a role="doc-pagebreak">12<a href="#amount">34</a></a> USD', "Amount 1234 USD"),
        ('Amount <a role="doc-pagebreak">12<a hidden>skip</a>34</a> USD', "Amount 1234 USD"),
        (
            '<p>Total <a href="#t"><span role="doc-pagebreak">12<a href="#x">34</a></span>'
            "</a> due</p>",
            "Total 1234 due",
        ),
        (
            '<p>quick <span epub:type="pagebreak"><a href="#p12">12</a></span>brown</p>',
            "quick brown",
        ),
        (
            "<p>Read <math><semantics><mi>y</mi><annotation>duplicate</annotation></semantics></math> and "
            '<math><semantics><mi>x</mi><annotation><b><span role="doc-pagebreak">12</span>'
            "A</b></annotation></semantics></math> now.</p>",
            "Read y and xA now.",
        ),
    ],
)
def test_html_print_page_markers_preserve_prose_and_spacing(tmp_path, body, expected):
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize("tag", ["textarea", "plaintext"])
def test_html_print_page_markers_keep_literal_text(tmp_path, tag):
    body = f'<{tag}>A<span epub:type="pagebreak">12</span>B</{tag}>'
    assert "12" in _parse_html(tmp_path, body)


@pytest.mark.parametrize(
    "body, expected",
    [
        (
            "<p>Let <math><semantics><mrow><mi>x</mi><mo>+</mo><mn>2</mn></mrow>"
            '<annotation encoding="application/x-tex">x+2</annotation></semantics></math> be.</p>',
            "Let x+2 be.",
        ),
        (
            '<p>Let <math><semantics><mi>y</mi><annotation-xml encoding="text/html">'
            "<p>Copy</p></annotation-xml></semantics></math> be.</p><p>After</p>",
            "Let y be.\nAfter",
        ),
        (
            '<p>Listen.</p><audio src="a.mp3"><track src="a.vtt">'
            "Your browser does not support audio.</audio><p>Next.</p>",
            "Listen.\nNext.",
        ),
        ('<p>A<video src="v.mp4">No video.</video>B</p>', "AB"),
        ("<table><tr><td>One<video>No video.</video></td><td>Two</td></tr></table>", "One | Two"),
        # a <math> inside <mtext> is MathML again
        (
            "<p><math><mtext><math><semantics><mi>x</mi><annotation>y</annotation></semantics>"
            "</math></mtext></math></p>",
            "x",
        ),
    ],
)
def test_html_skips_content_a_browser_never_displays(tmp_path, body, expected):
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize(
    "body, expected",
    [
        # outside <math> these are unknown HTML elements, shown inline
        ("<p>Read <annotation>keep this</annotation> next.</p>", "Read keep this next."),
        (
            "<p><semantics><b>Read</b> <annotation-xml>this</annotation-xml></semantics></p>",
            "Read this",
        ),
        # the first child is the one drawn, once per <semantics>
        (
            "<p><math><semantics><annotation>One</annotation><annotation>Copy</annotation>"
            "</semantics></math> <math><semantics><annotation-xml>Two</annotation-xml>"
            "</semantics></math></p>",
            "One Two",
        ),
        # a closed MathML <semantics> leaves nothing behind at its depth
        (
            "<div><math><semantics><mi>x</mi><annotation>x</annotation></semantics></math></div>"
            "<div><span><semantics><b>A</b><annotation>B</annotation></semantics></span></div>",
            "x\nAB",
        ),
        # an HTML tag in MathML closes the formula, so the annotation is plain HTML again
        (
            "<p><math><semantics><b>A</b><annotation>B</annotation></semantics></math></p>",
            "AB",
        ),
        (
            '<p><math><semantics><mi>x</mi><font color="red">A</font><annotation>B</annotation>'
            "</semantics></math></p>",
            "xAB",
        ),
        # inside <mtext> the HTML tag stays in the inner formula's integration point
        (
            "<p><math><semantics><mi>x</mi><mtext><b>A</b></mtext><annotation>B</annotation>"
            "</semantics></math></p>",
            "xA",
        ),
        # <mtext> holds HTML, so its <semantics> is an unknown HTML element
        (
            "<p><math><mtext><semantics><b>Read</b> <annotation>this</annotation></semantics>"
            "</mtext></math></p>",
            "Read this",
        ),
    ],
)
def test_html_keeps_visible_annotations(tmp_path, body, expected):
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize(
    "body, expected",
    [
        (
            "<math><b>A</b><semantics><mi>B</mi><annotation>C</annotation></semantics></math>",
            "ABC",
        ),
        (
            "<math><semantics><b>A</b></semantics><semantics><mi>B</mi><annotation>C</annotation>"
            "</semantics></math>",
            "ABC",
        ),
        (
            "<math><mrow><math><b>A</b><semantics><mi>B</mi><annotation>C</annotation>"
            "</semantics></math></mrow></math>",
            "ABC",
        ),
        (
            "<math><semantics><mtext><math><b>A</b><semantics><mi>B</mi><annotation>C</annotation>"
            "</semantics></mtext><annotation>Copy</annotation></semantics></math>",
            "ABC",
        ),
        (
            "<math><semantics><mi>A</mi><annotation><b>B</b>C</annotation></semantics></math>",
            "ABC",
        ),
        (
            "<math><b>A</b><math><semantics><mi>B</mi><annotation>Copy</annotation>"
            "</semantics></math>",
            "AB",
        ),
    ],
)
def test_html_mathml_breakouts_end_the_foreign_scope(tmp_path, body, expected):
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize(
    "encoding, expected",
    [
        ("TEXT/HTML", "Read this x"),
        ("application/xhtml+xml", "Read this x"),
        ("application/mathml+xml", "Read x"),
    ],
)
def test_html_annotation_xml_respects_encoding(tmp_path, encoding, expected):
    body = (
        f'<math><semantics><annotation-xml encoding="{encoding}">'
        "<semantics><mi>Read</mi> <annotation>this</annotation></semantics></annotation-xml>"
        "<annotation>Copy</annotation></semantics> "
        "<semantics><mi>x</mi><annotation>Copy</annotation></semantics></math>"
    )
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize(
    "body",
    [
        "<plaintext>Before <video>keep this</video> After",
        "<plaintext>Before <span hidden>keep this</span> After",
    ],
)
def test_html_plaintext_keeps_markup_as_text(tmp_path, body):
    # a browser shows everything after <plaintext> as text; HTMLParser may report the tags or not
    assert "keep this" in _parse_html(tmp_path, body)


def test_html_keeps_canvas_fallback_text(tmp_path):
    # a browser shows it when scripting is off
    text = _parse_html(tmp_path, "<canvas>Monthly sales chart</canvas><p>After</p>")
    assert text == "Monthly sales chart\nAfter"


@pytest.mark.parametrize(
    "body, expected",
    [
        ("<p>Current</p><div hidden><p>Obsolete</p></div><p>After</p>", "Current\nAfter"),
        ('<p>A<span hidden="">obsolete<b>nested</b></span>B</p>', "AB"),
        ('<p>Current</p><div hidden="false">Obsolete</div>', "Current"),
        ('<p>Current</p><div hidden=" until-found ">Obsolete</div>', "Current"),
        ('<div hidden><span style="display:block">Obsolete</span></div><p>After</p>', "After"),
        ('<p>Before<input hidden type="checkbox" checked>After</p>', "BeforeAfter"),
        ('<p>Before<br hidden/><img hidden src="x">After</p>', "BeforeAfter"),
        ("<p>Before<span hidden/>After</p>", "BeforeAfter"),
    ],
)
def test_html_skips_native_hidden_subtrees(tmp_path, body, expected):
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize(
    "body, expected",
    [
        ("<p hidden>Obsolete<p>Current", "Current"),
        ("<p>Before<div hidden>Obsolete</div>After", "Before\nAfter"),
        ("<ul><li hidden>Obsolete<li>Current</ul>", "Current"),
        ("<ul><li hidden>Obsolete<ul><li>Nested</li></ul></li><li>Current</li></ul>", "Current"),
        ("<table><tr><td hidden>Obsolete<td>Current</tr></table>", "Current"),
        ("<table><tr hidden><td>Obsolete<tr><td>Current</table>", "Current"),
        (
            "<table><tr><td>Before<span hidden>Obsolete</td><td>After</td></tr></table>",
            "Before | After",
        ),
        ("<ol><li>Before<span hidden>Obsolete</li><li>After</li></ol>", "1. Before\n2. After"),
        ("<table><caption><p hidden>Obsolete<tr><td>Current</table>", "Current"),
        ("<p>A<textarea hidden><p>Obsolete</p></textarea>B</p>", "AB"),
        ("<p>A<textarea hidden/>B</p>", "AB"),
        (
            "<p>A<span hidden><svg><foreignObject><div>Obsolete</div></foreignObject></svg></span>B</p>",
            "AB",
        ),
    ],
)
def test_html_hidden_scope_releases_visible_siblings(tmp_path, body, expected):
    assert _parse_html(tmp_path, body) == expected


@pytest.mark.parametrize("value", ["until-found", "UNTIL-FOUND"])
def test_html_hidden_until_found_remains_searchable(tmp_path, value):
    text = _parse_html(tmp_path, f'<p>Before</p><div hidden="{value}">Findable</div><p>After</p>')
    assert text == "Before\nFindable\nAfter"


@pytest.mark.parametrize(
    "body",
    [
        "<head hidden><title>Title</title><body>Current",
        "<table><caption hidden>Caption<tr><td>Current</td></tr></table>",
        "<select><optgroup hidden><option>Option<hr><option>Current</select>",
        "<ruby><rt hidden>Ruby<rp>Fallback</ruby>Current",
    ],
)
def test_html_hidden_without_tracked_end_keeps_following_text(tmp_path, body):
    assert _parse_html(tmp_path, body).endswith("Current")


@pytest.mark.parametrize("role", ["tabpanel", "TabPanel", "region tabpanel"])
def test_html_hidden_tab_panels_keep_their_text(tmp_path, role):
    body = (
        '<div role="tablist"><button role="tab">Debian</button><button role="tab">Arch</button></div>'
        f'<div role="{role}"><pre>sudo apt install libwebkit2gtk-4.1-dev</pre></div>'
        f'<div role="{role}" hidden><pre>sudo pacman -S webkit2gtk-4.1</pre></div>'
        "<p>After</p>"
    )
    text = _parse_html(tmp_path, body)
    assert "sudo apt install libwebkit2gtk-4.1-dev" in text
    assert "sudo pacman -S webkit2gtk-4.1" in text
    assert text.endswith("After")


def test_html_hidden_non_tab_panels_stay_hidden(tmp_path):
    body = '<div role="tab" hidden>Obsolete</div><div role="dialog" hidden>Gone</div><p>Current</p>'
    assert _parse_html(tmp_path, body) == "Current"


def test_html_hidden_markup_inside_visible_raw_text_stays_text(tmp_path):
    text = _parse_html(tmp_path, "<textarea><span hidden>Current</span></textarea><p>After</p>")
    assert "Current" in text and text.endswith("After")
