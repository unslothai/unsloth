# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""/api/rag/extract-text: the composer's reader for documents the browser cannot open."""

import io
import os

import pytest
from fastapi import HTTPException, UploadFile

from routes import rag as rag_routes
from utils.paths import rag_uploads_root

MHT = (
    "MIME-Version: 1.0\r\n"
    'Content-Type: multipart/related; boundary="b"\r\n\r\n'
    "--b\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
    "<html><body><h1>Quarterly</h1><p>Revenue rose 12%.</p></body></html>\r\n"
    "--b--\r\n"
)


def _upload(name: str, data: bytes) -> UploadFile:
    return UploadFile(file = io.BytesIO(data), filename = name)


def _uploads_left() -> list[str]:
    root = rag_uploads_root()
    return os.listdir(root) if os.path.isdir(root) else []


def test_extracts_text_and_keeps_no_copy(rag_home):
    result = rag_routes.extract_text(_upload("report.mht", MHT.encode()), subject = "owner")
    assert result["filename"] == "report.mht"
    assert "Quarterly" in result["text"] and "Revenue rose 12%." in result["text"]
    assert result["truncated"] is False
    assert _uploads_left() == []


def test_works_without_sqlite_vec(rag_home, monkeypatch):
    from storage import rag_db

    monkeypatch.setattr(rag_db, "rag_available", lambda: False)
    result = rag_routes.extract_text(
        _upload("page.xhtml", b"<html><body><p>hello</p></body></html>"), subject = "owner"
    )
    assert result["text"] == "hello"


@pytest.mark.parametrize(
    "name, text",
    [
        ("export.tsv.txt", "\tName\tCity\n1\tJosé\tParis\n"),
        ("notes.md", "    first\n    second\n"),
    ],
)
def test_a_text_file_keeps_its_boundary_whitespace(rag_home, name, text):
    result = rag_routes.extract_text(_upload(name, text.encode("cp1252")), subject = "owner")
    assert result["text"] == text


def test_unsupported_type_is_refused(rag_home):
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload("model.gguf", b"GGUF"), subject = "owner")
    assert exc.value.status_code == 400
    assert _uploads_left() == []


@pytest.mark.parametrize(
    "name", ["broken.doc", "broken.docm", "broken.epub", "broken.odt", "broken.rtf"]
)
def test_damaged_document_is_422_and_cleaned_up(rag_home, name):
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload(name, b"not a document"), subject = "owner")
    assert exc.value.status_code == 422
    assert name in exc.value.detail
    assert _uploads_left() == []


def test_text_is_capped_on_a_character_boundary(rag_home, monkeypatch):
    monkeypatch.setattr(rag_routes, "_EXTRACT_TEXT_MAX_BYTES", 7)
    html = "<html><body><p>ééééé</p></body></html>".encode()
    result = rag_routes.extract_text(_upload("page.xhtml", html), subject = "owner")
    assert result == {"filename": "page.xhtml", "text": "ééé", "truncated": True}


def test_cap_stops_at_the_page_that_crosses_it(rag_home, monkeypatch):
    from core.rag import parsers

    pages = [parsers._page(text, n) for n, text in enumerate(["first", "  ", "second", "third"], 1)]
    monkeypatch.setattr(parsers, "parse", lambda path: pages)
    monkeypatch.setattr(rag_routes, "_EXTRACT_TEXT_MAX_BYTES", 12)
    result = rag_routes.extract_text(_upload("deck.ppt", b"x"), subject = "owner")
    assert (result["text"], result["truncated"]) == ("first\n\nsecon", True)
    monkeypatch.setattr(rag_routes, "_EXTRACT_TEXT_MAX_BYTES", 1024)
    result = rag_routes.extract_text(_upload("deck.ppt", b"x"), subject = "owner")
    assert (result["text"], result["truncated"]) == ("first\n\nsecond\n\nthird", False)


def _png() -> bytes:
    import pymupdf

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
    pix.clear_with(255)
    return pix.tobytes("png")


def test_an_image_is_read_by_the_vision_model(rag_home, monkeypatch):
    from core.rag import captioner

    seen = []
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: seen.append(pngs) or {1: "Hola mundo"})
    result = rag_routes.extract_text(_upload("sign.png", _png()), subject = "owner")
    assert result == {"filename": "sign.png", "text": "Hola mundo", "truncated": False}
    assert list(seen[0]) == [1] and seen[0][1].startswith(b"\x89PNG")
    assert _uploads_left() == []


def test_an_image_nothing_can_read_is_422_and_cleaned_up(rag_home, monkeypatch):
    from core.rag import captioner, pdf_ocr

    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {})
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, pages: {})
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload("photo.jpg", _png()), subject = "owner")
    assert exc.value.status_code == 422
    assert "vision model" in exc.value.detail
    assert _uploads_left() == []


def _image(fmt: str, size: tuple[int, int], **save) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, fmt, **save)
    return out.getvalue()


@pytest.mark.parametrize(
    "name, data, expected",
    [
        ("shot.webp", _image("WEBP", (40, 30)), (40, 30)),
        ("photo.jpg", _image("JPEG", (40, 30), dpi = (72, 72)), (40, 30)),
        ("scan.tiff", _image("TIFF", (40, 30), dpi = (600, 600)), (40, 30)),
        ("huge.png", _image("PNG", (4000, 3000)), None),
    ],
    ids = ["webp", "72dpi", "600dpi", "over-budget"],
)
def test_an_image_reaches_the_model_at_its_own_pixels(rag_home, monkeypatch, name, data, expected):
    from PIL import Image

    from core.rag import captioner

    seen = []
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: seen.append(pngs[1]) or {1: "ok"})
    assert rag_routes.extract_text(_upload(name, data), subject = "owner")["text"] == "ok"
    size = Image.open(io.BytesIO(seen[0])).size
    if expected:
        assert size == expected
    else:
        assert size[0] * size[1] <= rag_routes._IMAGE_MAX_PIXELS and size[0] / size[
            1
        ] == pytest.approx(4 / 3, 0.01)


def test_a_transparent_image_is_read_on_white(rag_home, monkeypatch):
    from PIL import Image

    from core.rag import captioner

    out = io.BytesIO()
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(out, "PNG")
    seen = []
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: seen.append(pngs[1]) or {1: "ok"})
    rag_routes.extract_text(_upload("logo.png", out.getvalue()), subject = "owner")
    assert Image.open(io.BytesIO(seen[0])).getpixel((0, 0)) == (255, 255, 255)


def test_tesseract_reads_the_image_at_its_own_pixels(rag_home, monkeypatch):
    import pymupdf

    from core.rag import captioner, pdf_ocr

    rendered = []

    def tesseract(path, pages):
        with pymupdf.open(path) as doc:
            pix = doc[0].get_pixmap(dpi = rag_routes.config.OCR_DPI)
        rendered.append((pix.width, pix.height))
        return {1: "Hallo"}

    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {})
    monkeypatch.setattr(pdf_ocr, "ocr_pages", tesseract)
    data = _image("JPEG", (40, 30), dpi = (72, 72))
    assert rag_routes.extract_text(_upload("sign.jpg", data), subject = "owner")["text"] == "Hallo"
    assert rendered == [(40, 30)]
    assert _uploads_left() == []


def test_an_oversized_image_is_refused_before_it_is_decoded(rag_home, monkeypatch):
    from PIL import Image

    from core.rag import captioner

    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {1: "never"})
    data = _image("PNG", (40, 30))
    loads = []
    real_load = Image.Image.load
    monkeypatch.setattr(
        Image.Image, "load", lambda self: loads.append(self.size) or real_load(self)
    )
    monkeypatch.setattr(rag_routes, "_IMAGE_DECODE_MAX_PIXELS", 40 * 30 - 1)
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload("poster.png", data), subject = "owner")
    assert exc.value.status_code == 422 and "too large" in exc.value.detail
    assert loads == []
    assert _uploads_left() == []


def test_an_upright_photo_stays_upright_after_shrinking(rag_home, monkeypatch):
    from PIL import Image

    from core.rag import captioner

    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90 degrees: shown portrait
    out = io.BytesIO()
    Image.new("RGB", (4000, 3000), "white").save(out, "JPEG", exif = exif)
    seen = []
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: seen.append(pngs[1]) or {1: "ok"})
    rag_routes.extract_text(_upload("phone.jpg", out.getvalue()), subject = "owner")
    width, height = Image.open(io.BytesIO(seen[0])).size
    assert height > width and width * height <= rag_routes._IMAGE_MAX_PIXELS


@pytest.mark.parametrize("count", [1, 2])
def test_a_rotated_uncompressed_tiff_stays_upright(rag_home, monkeypatch, count):
    from PIL import Image, ImageDraw

    from core.rag import captioner

    page = Image.new("L", (80, 40), 255)
    ImageDraw.Draw(page).rectangle((0, 0, 19, 19), fill = 0)
    out = io.BytesIO()
    page.save(out, "TIFF", save_all = True, append_images = [page] * (count - 1), tiffinfo = {0x0112: 6})
    seen = {}
    monkeypatch.setattr(
        captioner, "ocr_pages", lambda pngs: seen.update(pngs) or dict.fromkeys(pngs, "ok")
    )
    rag_routes.extract_text(_upload("scan.tif", out.getvalue()), subject = "owner")
    upright = page.transpose(Image.Transpose.ROTATE_270).tobytes()
    pages = [Image.open(io.BytesIO(png)).convert("L").tobytes() for png in seen.values()]
    assert pages == [upright] * count
    assert _uploads_left() == []


def _tiff_pages(
    *shades: int,
    big = (),
    unsupported = (),
    broken_tail = False,
) -> bytes:
    import struct

    from PIL import Image

    pages = [
        Image.new("L", (80, 60) if number in big else (40, 30), shade)
        for number, shade in enumerate(shades, 1)
    ]
    out = io.BytesIO()
    pages[0].save(out, "TIFF", save_all = True, append_images = pages[1:])
    data = bytearray(out.getvalue())
    offset, number = struct.unpack_from("<I", data, 4)[0], 1
    while offset:
        count = struct.unpack_from("<H", data, offset)[0]
        for entry in range(offset + 2, offset + 2 + 12 * count, 12):
            if number in unsupported and struct.unpack_from("<H", data, entry)[0] == 259:
                struct.pack_into("<H", data, entry + 8, 9999)  # a compression Pillow lacks
        link = offset + 2 + 12 * count
        offset, number = struct.unpack_from("<I", data, link)[0], number + 1
        if not offset and broken_tail:
            # Past the end of the file, so walking every page fails.
            struct.pack_into("<I", data, link, len(data) + 4096)
    return bytes(data)


def _shade(png: bytes) -> str:
    from PIL import Image
    return f"shade {Image.open(io.BytesIO(png)).getpixel((0, 0))[0]}"


def test_every_page_of_a_tiff_is_read(rag_home, monkeypatch):
    import tempfile

    from core.rag import captioner

    def no_scratch_dir():
        raise AssertionError("nothing is left for Tesseract")

    monkeypatch.setattr(
        captioner, "ocr_pages", lambda pngs: {n: _shade(png) for n, png in pngs.items()}
    )
    monkeypatch.setattr(tempfile, "TemporaryDirectory", no_scratch_dir)
    result = rag_routes.extract_text(_upload("fax.tif", _tiff_pages(10, 120, 250)), subject = "owner")
    assert result["text"] == "shade 10\n\nshade 120\n\nshade 250"
    assert "warning" not in result
    assert _uploads_left() == []


def test_gif_frames_are_animation_not_pages(rag_home, monkeypatch):
    from PIL import Image

    from core.rag import captioner

    monkeypatch.setattr(
        captioner, "ocr_pages", lambda pngs: {n: _shade(png) for n, png in pngs.items()}
    )
    frames = [Image.new("L", (40, 30), shade) for shade in (10, 120)]
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all = True, append_images = frames[1:])
    result = rag_routes.extract_text(_upload("wave.gif", out.getvalue()), subject = "owner")
    assert result["text"] == "shade 10" and "warning" not in result
    assert _uploads_left() == []


def test_the_tiff_page_cap_is_reported(rag_home, monkeypatch):
    from core.rag import captioner, pdf_ocr

    def tesseract(path, pages):
        with open(path, "rb") as handle:
            return {1: _shade(handle.read())}

    # Vision reads only the middle page, so Tesseract's pages sit on both sides of it.
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {2: _shade(pngs[2])})
    monkeypatch.setattr(pdf_ocr, "ocr_pages", tesseract)
    monkeypatch.setattr(rag_routes.config, "OCR_MAX_PAGES", 3)
    tiff = _tiff_pages(10, 120, 250, 60, unsupported = {4}, broken_tail = True)
    result = rag_routes.extract_text(_upload("scan.tiff", tiff), subject = "owner")
    assert result["text"] == "shade 10\n\nshade 120\n\nshade 250"
    assert result["warning"] == "Only the first 3 pages of scan.tiff were read."
    monkeypatch.setattr(rag_routes.config, "OCR_MAX_PAGES", 0)
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {})
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload("scan.tiff", tiff), subject = "owner")
    assert exc.value.detail == "Only the first 0 pages of scan.tiff were read."
    assert _uploads_left() == []


def test_a_full_disk_costs_only_the_tesseract_pages(rag_home, monkeypatch):
    import tempfile

    from core.rag import captioner

    def full_disk():
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {1: _shade(pngs[1])})
    monkeypatch.setattr(tempfile, "TemporaryDirectory", full_disk)
    result = rag_routes.extract_text(_upload("scan.tif", _tiff_pages(10, 120)), subject = "owner")
    assert result["text"] == "shade 10"
    assert result["warning"] == rag_routes._unread_pages_warning("scan.tif", [2])
    # With nothing read, the disk error is the cause.
    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {})
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload("one.png", _png()), subject = "owner")
    assert exc.value.detail == "one.png could not be read: [Errno 28] No space left on device"
    assert _uploads_left() == []


def test_unreadable_tiff_pages_are_named_and_the_rest_read(rag_home, monkeypatch):
    from core.rag import captioner

    monkeypatch.setattr(
        captioner, "ocr_pages", lambda pngs: {n: _shade(png) for n, png in pngs.items()}
    )
    monkeypatch.setattr(rag_routes, "_IMAGE_DECODE_MAX_PIXELS", 40 * 30)
    tiff = _tiff_pages(10, 120, 200, 250, big = {2}, unsupported = {3})
    result = rag_routes.extract_text(_upload("big.tif", tiff), subject = "owner")
    assert result["text"] == "shade 10\n\nshade 250"
    assert result["warning"] == (
        "Could not read pages 2, 3 of big.tif; page 2: the image is too large (80 x 60 pixels)."
    )
    assert _uploads_left() == []


def test_a_tiff_with_no_text_names_its_unreadable_page(rag_home, monkeypatch):
    from core.rag import captioner, pdf_ocr

    monkeypatch.setattr(captioner, "ocr_pages", lambda pngs: {})
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, pages: {})
    monkeypatch.setattr(rag_routes, "_IMAGE_DECODE_MAX_PIXELS", 40 * 30)
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(
            _upload("blank.tif", _tiff_pages(255, 255, big = {2})), subject = "owner"
        )
    assert exc.value.status_code == 422
    assert exc.value.detail == (
        "Could not read page 2 of blank.tif: the image is too large (80 x 60 pixels). "
        + rag_routes._unread_pages_warning("blank.tif", [1])
    )


def _scan(doc, rect = None):
    import pymupdf

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
    pix.clear_with(200)
    page = doc.new_page()
    page.insert_image(rect or page.rect, pixmap = pix)
    return page


def _typed_and_scanned_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "Typed first page.")
    _scan(doc)
    return doc.tobytes()


def _scanned_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    _scan(doc)
    _scan(doc)
    return doc.tobytes()


def _no_ocr(monkeypatch):
    from core.rag import captioner, pdf_ocr
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, pages: {})


def test_scanned_pdf_pages_are_read(rag_home, monkeypatch):
    from core.rag import captioner, pdf_ocr

    seen = []
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://x", "local"))
    monkeypatch.setattr(
        captioner, "ocr_pages", lambda pngs: seen.append(sorted(pngs)) or {2: "scanned words"}
    )
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, pages: {})
    result = rag_routes.extract_text(
        _upload("contract.pdf", _typed_and_scanned_pdf()), subject = "owner"
    )
    assert result["text"] == "Typed first page.\n\nscanned words"
    assert "warning" not in result
    assert seen == [[2]]
    assert _uploads_left() == []


def test_scanned_pdf_pages_fall_back_to_tesseract(rag_home, monkeypatch):
    from core.rag import captioner, pdf_ocr

    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(
        pdf_ocr, "ocr_pages", lambda path, pages: {n: "tesseract words" for n in pages}
    )
    result = rag_routes.extract_text(_upload("scan.pdf", _scanned_pdf()), subject = "owner")
    assert result["text"] == "tesseract words\n\ntesseract words"


def test_unread_scanned_pages_are_named_beside_the_typed_text(rag_home, monkeypatch):
    _no_ocr(monkeypatch)
    result = rag_routes.extract_text(
        _upload("contract.pdf", _typed_and_scanned_pdf()), subject = "owner"
    )
    assert result["text"] == "Typed first page."
    assert "page 2 of contract.pdf" in result["warning"]
    assert result["unread_pages"] == [2]
    assert _uploads_left() == []


def test_a_figure_page_keeps_its_caption_without_ocr(rag_home, monkeypatch):
    import pymupdf

    _no_ocr(monkeypatch)
    doc = pymupdf.open()
    _scan(doc, pymupdf.Rect(36, 36, 576, 650)).insert_text((72, 700), "Figure 1: Loss curves.")
    result = rag_routes.extract_text(_upload("paper.pdf", doc.tobytes()), subject = "owner")
    assert result["text"] == "Figure 1: Loss curves."
    assert "page 1" in result["warning"]


def test_a_pdf_of_unreadable_scans_is_refused(rag_home, monkeypatch):
    _no_ocr(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(_upload("scan.pdf", _scanned_pdf()), subject = "owner")
    assert exc.value.status_code == 422
    assert "pages 1, 2 of scan.pdf" in exc.value.detail
    assert _uploads_left() == []


def test_pdf_pages_are_numbered_only_when_asked(rag_home, monkeypatch):
    import pymupdf

    _no_ocr(monkeypatch)
    doc = pymupdf.open()
    for text in ("First.", "", "Third."):
        doc.new_page().insert_text((72, 100), text)

    def read(name, data, **asked):
        return rag_routes.extract_text(_upload(name, data), subject = "owner", **asked)["text"]

    numbered = "## Page 1\n\nFirst.\n\n## Page 3\n\nThird."
    assert read("report.pdf", doc.tobytes(), page_numbers = True) == numbered
    assert read("report.pdf", doc.tobytes()) == "First.\n\nThird."
    page = b"<html><body><p>hello</p></body></html>"
    assert read("page.xhtml", page, page_numbers = True) == "hello"


def test_a_scanned_page_is_numbered_and_an_unread_scan_stays_refused(rag_home, monkeypatch):
    from core.rag import pdf_ocr

    _no_ocr(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        rag_routes.extract_text(
            _upload("scan.pdf", _scanned_pdf()), page_numbers = True, subject = "owner"
        )
    assert exc.value.status_code == 422
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, pages: {2: "scanned words"})
    result = rag_routes.extract_text(
        _upload("contract.pdf", _typed_and_scanned_pdf()), page_numbers = True, subject = "owner"
    )
    assert result["text"] == "## Page 1\n\nTyped first page.\n\n## Page 2\n\nscanned words"


def test_text_only_reads_skip_ocr(rag_home, monkeypatch):
    from core.rag import pdf_ocr

    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, pages: pytest.fail("OCR ran"))
    result = rag_routes.extract_text(_upload("report.mht", MHT.encode()), subject = "owner")
    assert "Quarterly" in result["text"]
