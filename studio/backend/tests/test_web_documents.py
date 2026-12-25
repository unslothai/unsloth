# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools
import io
import threading
import zipfile

import pytest

from core.inference import tools, web_documents
from core.inference.tools import is_unreadable_page
from core.inference.web_documents import document_text, may_be_document
from . import test_rag_office_formats as files
from .test_web_fetch_binary_guard import _fetch_with

BUILDERS = {
    "docx": files.build_word,
    "xlsx": files.build_xlsx,
    "pptx": files.build_pptx,
    "odt": files.build_odt,
    "ods": files.build_ods,
    "odp": files.build_odp,
    "epub": files.build_epub,
    "rtf": files.build_rtf,
    "doc": files.build_doc,
    "xls": files.build_xls,
    "ppt": files.build_ppt,
}


def _zip(**members):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in members.items():
            archive.writestr(name.replace("__", "/"), body)
    return data.getvalue()


@pytest.mark.parametrize("content_type", ["application/octet-stream", "application/zip", None])
@pytest.mark.parametrize("kind", BUILDERS)
def test_a_document_is_read_whatever_the_server_calls_it(monkeypatch, tmp_path, kind, content_type):
    path = tmp_path / f"a.{kind}"
    BUILDERS[kind](path)
    first = next(line for line in files._text(path).splitlines() if line.strip())
    out = _fetch_with(monkeypatch, path.read_bytes(), content_type)
    assert first in out
    assert not is_unreadable_page(out)


def test_a_document_longer_than_the_first_download_is_read_to_its_end(monkeypatch, tmp_path):
    path = tmp_path / "a.xlsx"
    files.build_xlsx(path)
    with zipfile.ZipFile(path, "a", zipfile.ZIP_STORED) as archive:
        archive.writestr("xl/media/image1.png", bytes(tools._MAX_FETCH_BYTES + 1000))
    out = _fetch_with(monkeypatch, path.read_bytes(), None)
    assert not is_unreadable_page(out)


def test_other_archives_are_still_refused(monkeypatch):
    assert not may_be_document(_zip(**{"setup.py": "x"}))
    looks_alike = _zip(**{"docProps__app.xml": "x", "notes.txt": "x"})
    assert document_text(looks_alike, 1000) is None
    assert "binary content" in _fetch_with(monkeypatch, looks_alike, None)


@pytest.mark.parametrize(
    "data",
    [
        _zip(**{"[Content_Types].xml": "x", "word__document.xml": "x"}),
        _zip(**{"[Content_Types].xml": "x", "word__document.xml": " " * (25 << 20)}),
        _zip(**{"[Content_Types].xml": "x", "word__media__a.png": bytes(129 << 20)}),
        _zip(**{"[Content_Types].xml": "x"})[:60],
    ],
    ids = ["damaged", "too much text", "too much data", "cut"],
)
def test_a_file_that_cannot_be_read_safely_is_named_so(monkeypatch, data):
    out = _fetch_with(monkeypatch, data, "application/octet-stream")
    assert out == "(document could not be read; not readable as text)"
    assert is_unreadable_page(out)


def test_a_long_document_is_cut_and_says_so(tmp_path):
    path = tmp_path / "a.xlsx"
    files.build_xlsx(path)
    text = document_text(path.read_bytes(), 60)
    assert len(text) <= 60 and text.endswith("(document text limited to 60 characters)")


def test_word_files_saved_by_word_on_the_web_are_read(tmp_path):
    path = tmp_path / "a.docx"
    files.build_word(path)
    data = io.BytesIO()
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(data, "w") as new:
        for name in old.namelist():
            body = old.read(name).replace(b"word/document.xml", b"word/document2.xml")
            new.writestr(name.replace("word/document.xml", "word/document2.xml"), body)
    assert document_text(data.getvalue(), 10_000) == document_text(path.read_bytes(), 10_000)


def test_stop_ends_the_reading(monkeypatch, tmp_path):
    path = tmp_path / "a.docx"
    files.build_word(path)
    stop, read = threading.Event(), tools.document_text
    monkeypatch.setattr(tools, "document_text", lambda *args: stop.set() or read(*args))
    fetch = functools.partial(tools._fetch_page_text, cancel_event = stop)
    monkeypatch.setattr(tools, "_fetch_page_text", fetch)
    out = _fetch_with(monkeypatch, path.read_bytes(), None)
    assert out == "Failed to fetch URL: cancelled."


def test_a_reader_that_takes_too_much_memory_is_ended(monkeypatch, tmp_path):
    path = tmp_path / "a.docx"
    files.build_word(path)
    monkeypatch.setattr(web_documents, "_MAX_READER_BYTES", 0)
    with pytest.raises(ValueError):
        document_text(path.read_bytes(), 1000)


@pytest.mark.parametrize("kind", ["docx", "xlsx", "pptx", "odt", "epub"])
def test_the_order_of_the_entries_does_not_matter(monkeypatch, tmp_path, kind):
    path = tmp_path / f"a.{kind}"
    BUILDERS[kind](path)
    data = io.BytesIO()
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(data, "w") as new:
        new.writestr("other/part.xml", "<x/>")
        for name in reversed(old.namelist()):
            new.writestr(name, old.read(name))
    in_order = _fetch_with(monkeypatch, path.read_bytes(), None)
    assert not is_unreadable_page(in_order)
    assert _fetch_with(monkeypatch, data.getvalue(), None) == in_order
