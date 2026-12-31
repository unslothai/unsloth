# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A mostly unreadable scan fails before any OCR work; otherwise the readable pages are indexed."""

import json

import pymupdf
import pytest

from core.rag import captioner, config, folder_sync, parsers

from .test_pdf_local_ocr import local_ocr, scanned_pdf  # noqa: F401
from .test_rag_ocr_fallback import _ingest


def test_a_scan_past_the_ocr_cap_fails_without_ocr(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, local_ocr
):
    path = tmp_path / "book.pdf"
    scanned_pdf(path, scans = 5)
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 2)
    result = _ingest(rag_conn, "book", path.name, path)
    assert result["status"] == "failed"
    assert "Could not read scanned PDF pages: 3, 4, 5." in result["error"]
    assert result["num_chunks"] == 0
    assert local_ocr == []


@pytest.mark.parametrize("ocr", [True, False])
def test_unlink_during_parse_cancels_over_limit_scan(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, local_ocr, ocr
):
    path = tmp_path / "unlink.pdf"
    scanned_pdf(path, scans = 2)
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 1)
    monkeypatch.setattr(config, "OCR_SCANNED", ocr)
    monkeypatch.setattr(config, "CAPTION_IMAGES", not ocr)
    monkeypatch.setattr(config, "CAPTION_MAX_PAGES", 1)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://unused", "vision"))
    monkeypatch.setattr(folder_sync._worker_state, "folder_id", "unlink", raising = False)
    parse = parsers.parse

    def unlink(path):
        pages = parse(path)
        folder_sync.request_cancel("unlink")
        return pages

    monkeypatch.setattr(parsers, "parse", unlink)
    try:
        doc = _ingest(rag_conn, "unlink", path.name, path)
    finally:
        folder_sync.clear_cancel("unlink")
    status = rag_conn.execute(
        "SELECT status FROM ingestion_jobs WHERE document_id = ?", (doc["id"],)
    ).fetchone()[0]
    assert status == "cancelled"
    assert local_ocr == []


def test_the_page_left_out_is_not_the_one_captioning_covers(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, local_ocr
):
    path = tmp_path / "figures.pdf"
    with pymupdf.open() as doc:
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 120))
        image.clear_with(220)
        for size in (500, 20, 500):
            doc.new_page().insert_image(pymupdf.Rect(0, 0, size, size), pixmap = image)
        doc.save(str(path))
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 1)
    monkeypatch.setattr(config, "CAPTION_IMAGES", True)
    monkeypatch.setattr(config, "CAPTION_MAX_PAGES", 1)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://unused", "vision"))
    monkeypatch.setattr(captioner, "_ocr_one", lambda *a: "first scan")
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: "third scan")
    result = _ingest(rag_conn, "figures", path.name, path)
    assert result["status"] == "completed", result["error"]
    assert json.loads(result["unread_pages"])["pages"] == [2]


def test_a_scan_within_the_ocr_cap_is_still_read(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, local_ocr
):
    path = tmp_path / "short.pdf"
    scanned_pdf(path, scans = 2)
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 2)
    result = _ingest(rag_conn, "short", path.name, path)
    assert result["status"] == "completed", result["error"]
    assert local_ocr == [1, 2]


def test_captioning_that_could_cover_the_rest_still_runs_ocr(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, local_ocr
):
    path = tmp_path / "captioned.pdf"
    scanned_pdf(path, scans = 3)
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 2)
    monkeypatch.setattr(config, "CAPTION_IMAGES", True)
    monkeypatch.setattr(config, "CAPTION_MAX_PAGES", 4)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://unused", "vision"))
    monkeypatch.setattr(captioner, "_ocr_one", lambda *a: None)
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: None)
    _ingest(rag_conn, "captioned", path.name, path)
    assert local_ocr == [1, 2]
