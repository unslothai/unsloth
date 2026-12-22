# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Word, Excel, PowerPoint, OpenDocument, RTF and EPUB files found on the web, read by the parsers
that read uploads. What a file is comes from its bytes: servers often name the wrong type or none."""

from __future__ import annotations

import io
import os
import tempfile
import zipfile

# What the first entry of such an archive is called, whichever program wrote it.
_FIRST_ENTRIES = (
    b"[Content_Types].xml",
    b"_rels/",
    b"customXml/",
    b"docProps/",
    b"mimetype",
    b"ppt/",
    b"word/",
    b"xl/",
)
_MAIN_PARTS = {
    "word/document.xml": ".docx",
    "xl/workbook.xml": ".xlsx",
    "ppt/presentation.xml": ".pptx",
}
_MIMETYPES = {
    b"application/epub+zip": ".epub",
    b"application/vnd.oasis.opendocument.text": ".odt",
    b"application/vnd.oasis.opendocument.spreadsheet": ".ods",
    b"application/vnd.oasis.opendocument.presentation": ".odp",
}
_COMPOUND_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_COMPOUND_STREAMS = {
    "WordDocument": ".doc",
    "Workbook": ".xls",
    "Book": ".xls",
    "PowerPoint Document": ".ppt",
}
# Unpacked sizes: a stranger's file may be packed to exhaust memory.
_MAX_XML_BYTES = 24 * 1024 * 1024
_MAX_UNPACKED_BYTES = 128 * 1024 * 1024


def may_be_document(head: bytes) -> bool:
    """Whether a file that starts like this is worth downloading to its end."""
    if head.startswith(b"PK\x03\x04"):
        return head[30:].startswith(_FIRST_ENTRIES)
    return head.startswith((_COMPOUND_MAGIC, b"{\\rtf"))


def _extension(data: bytes) -> str | None:
    if data.startswith(b"{\\rtf"):
        return ".rtf"
    if data.startswith(_COMPOUND_MAGIC):
        from ..rag.cfb import CompoundFile, CompoundFileError
        try:
            streams = CompoundFile(data)
        except CompoundFileError:
            return None
        return next((ext for name, ext in _COMPOUND_STREAMS.items() if streams.exists(name)), None)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        text = sum(e.file_size for e in entries if e.filename.endswith((".xml", ".rels", "html")))
        if text > _MAX_XML_BYTES or sum(e.file_size for e in entries) > _MAX_UNPACKED_BYTES:
            raise ValueError("unpacks to too much")
        names = {entry.filename for entry in entries}
        if "mimetype" in names:
            return _MIMETYPES.get(archive.read("mimetype")[:64].strip())
        return next((ext for part, ext in _MAIN_PARTS.items() if part in names), None)


def document_text(data: bytes, max_chars: int) -> str | None:
    """The text of a document, or None when ``data`` is some other file. Raises when it is damaged
    or unpacks to too much."""
    from ..rag.parsers import parse

    extension = _extension(data)
    if extension is None:
        return None
    handle, path = tempfile.mkstemp(suffix = extension)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        pages = parse(path)
    finally:
        os.unlink(path)
    text = "\n\n".join(
        page.text.strip()
        if page.page_number is None
        else f"## Page {page.page_number}\n\n{page.text.strip()}"
        for page in pages
        if page.text.strip()
    )
    if len(text) <= max_chars:
        return text
    marker = f"\n\n... (document text limited to {max_chars:,} characters)"
    return text[: max_chars - len(marker)].rstrip() + marker
