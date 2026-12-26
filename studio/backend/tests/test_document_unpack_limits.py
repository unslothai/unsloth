# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A small document must not unpack, or expand, into gigabytes of memory or minutes of work."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.rag import office_formats, parsers  # noqa: E402

_LINKS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_CELL = "<w:tc><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc>"


def _archive(
    path,
    parts,
    compress = {},
):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, data, compress.get(name))
    return str(path)


def _links(*links):
    return (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="r{i}" Type="{_LINKS}/{kind}" Target="{target}"/>'
            for i, (kind, target) in enumerate(links)
        )
        + "</Relationships>"
    )


def _docx(
    tmp_path,
    body,
    links = (),
    parts = {},
    compress = {},
):
    pytest.importorskip("docx")
    word = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    return _archive(
        tmp_path / "a.docx",
        {
            "[Content_Types].xml": '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
            f'<Override PartName="/word/document.xml" ContentType="{word}.document.main+xml"/></Types>',
            "_rels/.rels": _links(("officeDocument", "word/document.xml")),
            "word/_rels/document.xml.rels": _links(*links),
            "word/document.xml": f"<w:document {_W}><w:body>{body}</w:body></w:document>",
            **parts,
        },
        compress,
    )


def _xlsx(
    tmp_path,
    rows,
    parts = {},
    compress = {},
):
    sheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    return _archive(
        tmp_path / "a.xlsx",
        {
            "xl/workbook.xml": f'<workbook xmlns="{sheet}" xmlns:r="{_LINKS}"><sheets>'
            '<sheet name="S" sheetId="1" r:id="r0"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": _links(("worksheet", "worksheets/sheet1.xml")),
            "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{sheet}"><sheetData>{rows}</sheetData></worksheet>',
            **parts,
        },
        compress,
    )


def _odf(
    tmp_path,
    kind,
    body,
    compress = {},
):
    names = " ".join(
        f'xmlns:{p}="urn:oasis:names:tc:opendocument:xmlns:{p}:1.0"'
        for p in ("office", "text", "table")
    )
    return _archive(
        tmp_path / {"text": "a.odt", "spreadsheet": "a.ods"}[kind],
        {
            "mimetype": f"application/vnd.oasis.opendocument.{kind}",
            "content.xml": f"<office:document-content {names}><office:body><office:{kind}>{body}"
            f"</office:{kind}></office:body></office:document-content>",
        },
        compress,
    )


def _epub(tmp_path, chapter):
    return _archive(
        tmp_path / "a.epub",
        {
            "META-INF/container.xml": '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="c.opf"/></rootfiles></container>',
            "c.opf": '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
            '<item id="a" href="a.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="a"/></spine></package>',
            "a.xhtml": f"<html><body>{chapter}</body></html>",
        },
    )


def _text(path):
    return "\n".join(page.text for page in parsers.parse(path))


def _row(text, before = 0):
    return f'<w:tr><w:trPr><w:gridBefore w:val="{before}"/></w:trPr>{_CELL.format(text)}</w:tr>'


def test_word_reader_leaves_the_parts_it_does_not_need_packed(tmp_path, monkeypatch):
    path = _docx(
        tmp_path,
        "<w:p><w:r><w:t>Hello</w:t></w:r></w:p>",
        [("image", "media/a.png"), ("header", "header1.xml"), ("customXml", "../item.xml")],
        {"word/media/a.png": b"\0" * 100, "word/header1.xml": "<w:hdr/>", "item.xml": "<a/>"},
    )
    opened = []
    real = zipfile.ZipFile.open

    def recording(
        self,
        name,
        mode = "r",
        *args,
        **kwargs,
    ):
        if mode == "r":
            opened.append(getattr(name, "filename", name))
        return real(self, name, mode, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", recording)
    assert _text(path) == "Hello"
    assert opened and not {"word/media/a.png", "word/header1.xml", "item.xml"} & set(opened)


def test_word_file_with_a_link_to_a_missing_picture_is_read(tmp_path):
    path = _docx(tmp_path, "<w:p><w:r><w:t>Hello</w:t></w:r></w:p>", [("image", "NULL")])
    assert _text(path) == "Hello"


def test_word_file_past_the_element_limit_is_refused(tmp_path, monkeypatch):
    path = _docx(tmp_path, "<w:p/>" * 100)
    assert _text(path) == ""
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 90)
    with pytest.raises(ValueError, match = "too large to index"):
        parsers.parse(path)


def test_a_larger_word_file_may_hold_up_to_twice_the_elements(tmp_path, monkeypatch):
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 90)
    photo = {"word/media/a.png": b"\0" * (3 << 20)}
    stored = {"word/media/a.png": zipfile.ZIP_STORED}
    assert _text(_docx(tmp_path, "<w:p/>" * 150, parts = photo, compress = stored)) == ""
    with pytest.raises(ValueError, match = "too large to index"):
        parsers.parse(_docx(tmp_path, "<w:p/>" * 200, parts = photo, compress = stored))


def test_word_parts_share_one_element_limit(tmp_path, monkeypatch):
    styles = f"<w:styles {_W}>" + "<w:style/>" * 60 + "</w:styles>"
    path = _docx(tmp_path, "<w:p/>" * 60, [("styles", "styles.xml")], {"word/styles.xml": styles})
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 100)
    with pytest.raises(ValueError, match = "word/styles.xml is too large to index"):
        parsers.parse(path)


def test_attributes_count_as_elements_do(tmp_path, monkeypatch):
    path = _docx(tmp_path, "<w:p " + " ".join(f'a{i}=""' for i in range(300)) + "/>")
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 100)
    with pytest.raises(ValueError, match = "too large to index"):
        parsers.parse(path)


def test_ebook_chapter_past_the_element_limit_is_refused(tmp_path, monkeypatch):
    path = _epub(tmp_path, "<p>a</p>" * 100)
    assert _text(path).split() == ["a"] * 100
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 90)
    with pytest.raises(ValueError, match = "a.xhtml is too large to index"):
        parsers.parse(path)


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
@pytest.mark.parametrize("kind", ["docx", "xlsx", "odt"])
def test_compression_these_formats_do_not_allow_is_refused(tmp_path, kind, method):
    if kind == "docx":
        path = _docx(tmp_path, "<w:p/>", compress = {"word/document.xml": method})
    elif kind == "xlsx":
        path = _xlsx(tmp_path, "", compress = {"xl/worksheets/sheet1.xml": method})
    else:
        path = _odf(tmp_path, "text", "<text:p>a</text:p>", {"content.xml": method})
    with pytest.raises(ValueError, match = "unsupported archive compression"):
        parsers.parse(path)


@pytest.mark.parametrize("kind", ["docx", "xlsx", "ods"])
def test_wide_rows_of_empty_cells_are_limited(tmp_path, monkeypatch, kind):
    def document(rows):
        if kind == "docx":
            return _docx(tmp_path, f"<w:tbl>{_row('a', 700) * rows}</w:tbl>")
        if kind == "xlsx":
            return _xlsx(tmp_path, '<row><c r="ZZ1"><v>1</v></c></row>' * rows)
        gap = '<table:table-cell table:number-columns-repeated="700"/>'
        row = f"<table:table-row>{gap}<table:table-cell><text:p>a</text:p></table:table-cell></table:table-row>"
        return _odf(
            tmp_path, "spreadsheet", f'<table:table table:name="S">{row * rows}</table:table>'
        )

    monkeypatch.setattr(office_formats, "_MAX_REPEATED_CHARS", 5000)
    assert _text(document(5)).count(" | ") >= 5 * 700
    with pytest.raises(ValueError, match = "too many empty cells"):
        parsers.parse(document(10))


def test_rereading_a_tiny_part_uses_up_the_archive_budget(tmp_path, monkeypatch):
    path = _archive(tmp_path / "a.xlsx", {"a.xml": "<a/>"})
    monkeypatch.setattr(office_formats, "_MAX_TOTAL_BYTES", 5 * 4096)
    with office_formats._Archive(path) as archive:
        for _ in range(5):
            archive.read("a.xml")
        with pytest.raises(ValueError, match = "too large"):
            archive.read("a.xml")


def test_read_member_stops_at_its_limit(tmp_path):
    path = _archive(tmp_path / "a.zip", {"a": b"\0" * 1000})
    with zipfile.ZipFile(path) as archive:
        assert office_formats.read_member(archive, "a", 1000) == b"\0" * 1000
        with pytest.raises(ValueError, match = "too large"):
            office_formats.read_member(archive, "a", 999)


def test_a_cell_merged_over_many_rows_is_read(tmp_path):
    merge = '<w:tc><w:tcPr><w:gridSpan w:val="2"/><w:vMerge{}/></w:tcPr><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc>'
    rows = [merge.format(' w:val="restart"', "Top") + _CELL.format(0)]
    rows += [merge.format("", "hidden") + _CELL.format(i) for i in range(1, 1500)]
    path = _docx(tmp_path, "<w:tbl>" + "".join(f"<w:tr>{row}</w:tr>" for row in rows) + "</w:tbl>")
    assert _text(path).split("\n") == ["Top |  | 0", *(f" |  | {i}" for i in range(1, 1500))]


def test_text_in_nested_boxes_is_read_once(tmp_path):
    body = "<w:p><w:r><w:t>in</w:t></w:r></w:p>"
    for level in range(3):
        body = (
            f"<w:p><w:r><w:t>out{level}</w:t></w:r><w:r><w:txbxContent>{body}</w:txbxContent></w:r>"
            "<w:del><w:r><w:t>gone</w:t></w:r></w:del><w:r><w:t>+</w:t></w:r></w:p>"
        )
    assert _text(_docx(tmp_path, body)) == "out2+\nout1+\nout0+\nin"


def test_a_page_of_any_size_renders_within_the_pixel_limit(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as document:
        document.new_page(width = 14400, height = 7200).insert_text((99, 99), "a", fontsize = 90)
        document.new_page()
        document.save(tmp_path / "a.pdf")
    monkeypatch.setattr(parsers.config, "IMAGE_MAX_PIXELS", 1_100_000, raising = False)
    path = str(tmp_path / "a.pdf")
    pages = parsers.render_pdf_pages(path, [1, 2], dpi = 100)
    sizes = [(pix.width, pix.height) for pix in map(pymupdf.Pixmap, pages.values())]
    assert len(sizes) == 2
    assert 700_000 < sizes[0][0] * sizes[0][1] < 1_200_000
    assert sizes[1] == (827, 1170)
    tiles = parsers.render_pdf_figure_tiles(path, [1], dpi = 100)
    assert len(tiles) == 5
    for tile in tiles:
        pix = pymupdf.Pixmap(tile.image_bytes)
        assert pix.width * pix.height < 1_200_000


def test_connector_file_with_other_compression_is_refused(tmp_path):
    pytest.importorskip("lxml")
    from core.inference import mcp_provider_files

    rows = '<row><c r="A1"><v>1</v></c></row>'
    assert "A1 1" in mcp_provider_files._text(Path(_xlsx(tmp_path, rows)).read_bytes())
    packed = _xlsx(tmp_path, rows, compress = {"xl/worksheets/sheet1.xml": zipfile.ZIP_BZIP2})
    with pytest.raises(ValueError, match = "compression"):
        mcp_provider_files._text(Path(packed).read_bytes())


def test_connector_file_past_the_element_limit_is_refused(tmp_path, monkeypatch):
    pytest.importorskip("lxml")
    from core.inference import mcp_provider_files, tools

    data = Path(_xlsx(tmp_path, '<row><c r="A1"><v>1</v></c></row>' * 40)).read_bytes()
    assert mcp_provider_files._text(data).count("A1 1") == 40
    # The text of a file that was read is kept, so without this the file is not parsed again.
    monkeypatch.setattr(tools, "_WEB_PDF_TEXTS", OrderedDict())
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 100)
    with pytest.raises(ValueError, match = "too large to index"):
        mcp_provider_files._text(data)


def test_character_archive_with_other_compression_is_refused():
    from core.characters.cards import CardError, read_charx
    card = json.dumps({"spec": "chara_card_v3", "data": {"name": "A"}})
    for method, accepted in ((zipfile.ZIP_DEFLATED, True), (zipfile.ZIP_LZMA, False)):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("card.json", card, method)
        if accepted:
            assert read_charx(data.getvalue())[0]["data"]["name"] == "A"
        else:
            with pytest.raises(CardError, match = "stored or deflated"):
                read_charx(data.getvalue())
