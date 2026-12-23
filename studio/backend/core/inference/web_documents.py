# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Word, Excel, PowerPoint, OpenDocument, RTF and EPUB files found on the web, read by the parsers
that read uploads. What a file is comes from its bytes: servers often name the wrong type or none.

Runs as a program too: a crafted file can hold the interpreter or fill memory from inside a parser,
so each file is read in a process of its own, which can be ended."""

from __future__ import annotations

import faulthandler
import io
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Callable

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
# Word on the web writes word/document2.xml.
_MAIN_PART = re.compile(r"(word/document|xl/workbook|ppt/presentation)\d*\.xml")
_MAIN_PARTS = {"word/document": ".docx", "xl/workbook": ".xlsx", "ppt/presentation": ".pptx"}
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
_MAX_READER_BYTES = 1024 * 1024 * 1024
_MAX_READER_SECONDS = 60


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
        names = [entry.filename for entry in entries]
        if "mimetype" in names:
            return _MIMETYPES.get(archive.read("mimetype")[:64].strip())
        part = next(filter(None, map(_MAIN_PART.fullmatch, names)), None)
        return _MAIN_PARTS[part[1]] if part else None


def _read(path: Path, max_chars: int) -> str | None:
    from ..rag.parsers import parse

    extension = _extension(path.read_bytes())
    if extension is None:
        return None
    pages = parse(str(path.rename(path.with_suffix(extension))))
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


def _outgrown(pid: int) -> bool:
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss > _MAX_READER_BYTES
    except Exception:  # noqa: BLE001 -- it has just ended, or psutil is missing
        return False


def document_text(
    data: bytes,
    max_chars: int,
    stopped: Callable[[], object] = lambda: False,
) -> str | None:
    """The text of a document, or None when ``data`` is some other file. Raises when it is damaged,
    takes too much to read, or ``stopped()`` turns true first."""
    from utils.process_lifetime import child_popen_kwargs
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    with tempfile.TemporaryDirectory() as folder:
        source, result = Path(folder, "document"), Path(folder, "text")
        source.write_bytes(data)
        with subprocess.Popen(
            [sys.executable, "-m", "core.inference.web_documents", source, result, str(max_chars)],
            cwd = Path(__file__).parents[2],
            stdin = subprocess.DEVNULL,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            **child_popen_kwargs(),
            **windows_hidden_subprocess_kwargs(),
        ) as reader:
            try:
                while reader.poll() is None:
                    if stopped() or _outgrown(reader.pid):
                        raise ValueError("not read to its end")
                    try:
                        reader.wait(0.1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                reader.kill()
        if reader.returncode:
            raise ValueError("could not be read")
        return result.read_bytes().decode() if result.exists() else None


if __name__ == "__main__":
    # Ends the process even while a parser holds the interpreter.
    faulthandler.dump_traceback_later(_MAX_READER_SECONDS, exit = True)
    text = _read(Path(sys.argv[1]), int(sys.argv[3]))
    if text is not None:
        Path(sys.argv[2]).write_bytes(text.encode("utf-8", "replace"))
