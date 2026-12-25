# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import posixpath
import re
import threading
import zipfile
from collections import OrderedDict
from time import monotonic

_MAX_CHARS = 1_000_000
_PDF_BATCH = 50
# Per PDF: text so far, next page, whether pages remain. Only as much as an offset needs is parsed.
_PDFS: OrderedDict[bytes, tuple[str, int, bool]] = OrderedDict()
_PDFS_LOCK = threading.Lock()
_PDFS_MAX = 8
# Per Word or Excel file: whole text and when to drop it. The hash is of the bytes this call just downloaded, so nobody
# gets the text of a file they could not download. Not in _PDFS, whose lock is held for a whole parse.
_OFFICE: OrderedDict[bytes, tuple[str, float]] = OrderedDict()
_OFFICE_LOCK = threading.Lock()
_OFFICE_MAX = 8
_OFFICE_SECONDS = 600


def _office_text(archive):
    from lxml import etree

    if sum(f.file_size for f in archive.infolist()) > 32 * 1024 * 1024:
        raise ValueError("This document is too large to expand.")

    def xml(path):
        return etree.fromstring(
            archive.read(path), parser = etree.XMLParser(resolve_entities = False, no_network = True)
        )

    if "word/document.xml" in archive.namelist():
        separators = {"tab": "\t", "br": "\n", "cr": "\n"}
        for paragraph in xml("word/document.xml").iter("{*}p"):
            # Tab stop definitions (`w:pPr/w:tabs/w:tab`) are not text.
            yield "".join(
                separators.get(etree.QName(node).localname, node.text or "")
                for node in paragraph.iter("{*}t", "{*}tab", "{*}br", "{*}cr")
                if etree.QName(node.getparent()).localname != "tabs"
            )
        return
    sheets = sorted(
        p for p in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", p)
    )
    if not sheets:
        raise ValueError("Expected an XLSX workbook or DOCX document.")
    strings = []
    if "xl/sharedStrings.xml" in archive.namelist():
        strings = ["".join(s.itertext()) for s in xml("xl/sharedStrings.xml").iter("{*}si")]
    # Use the same Excel display formats as document search, while preserving
    # the connector's cell addresses and missing-formula-result warnings.
    from core.rag.office_formats import _CellNumbers

    workbook = xml("xl/workbook.xml") if "xl/workbook.xml" in archive.namelist() else None
    props = workbook.find("{*}workbookPr") if workbook is not None else None
    number = _CellNumbers(props is not None and props.get("date1904") in ("1", "true"))
    formats = []
    if "xl/styles.xml" in archive.namelist():
        styles = xml("xl/styles.xml")
        codes = {
            fmt.get("numFmtId"): fmt.get("formatCode", "")
            for fmt in styles.findall("{*}numFmts/{*}numFmt")
        }
        for xf in styles.findall("{*}cellXfs/{*}xf"):
            key = xf.get("numFmtId", "0")
            formats.append(
                (int(key), codes.get(key, "")) if key.isdecimal() and len(key) <= 10 else (0, "")
            )

    names = {}
    if workbook is not None and "xl/_rels/workbook.xml.rels" in archive.namelist():
        targets = {
            rel.get("Id"): posixpath.normpath(posixpath.join("xl", rel.get("Target", ""))).lstrip(
                "/"
            )
            for rel in xml("xl/_rels/workbook.xml.rels").iter("{*}Relationship")
        }
        for sheet in workbook.iter("{*}sheet"):
            rid = next((v for k, v in sheet.items() if k.endswith("}id")), None)
            if targets.get(rid) in sheets and sheet.get("name"):
                names[targets[rid]] = sheet.get("name")
    # The workbook defines tab order. Keep unnamed worksheets as a fallback.
    for path in dict.fromkeys([*names, *sheets]):
        yield names.get(path, path.split("/")[-1].removesuffix(".xml"))
        for cell in xml(path).iter("{*}c"):
            value = cell.findtext("{*}v", "")
            if cell.get("t") == "s" and value:
                value = strings[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(t.text or "" for t in cell.iter("{*}t"))
            elif cell.get("t") == "b" and value in ("0", "1", "true", "false"):
                value = "TRUE" if value in ("1", "true") else "FALSE"
            elif value and cell.get("t", "n") == "n" and formats:
                try:
                    style = int(cell.get("s", "0"))
                    if 0 <= style < len(formats) and formats[style] != (0, ""):
                        numeric = float(value)
                        if math.isfinite(numeric):
                            value = number(numeric, *formats[style]) or value
                except (ValueError, OverflowError):
                    pass  # Keep the stored value if the cell or style is malformed.
            formula = cell.find("{*}f")
            # A string formula can deliberately cache the empty string.
            cached_blank = cell.get("t") == "str" and cell.find("{*}v") is not None
            if formula is not None and not value and not cached_blank:
                expression = f"={formula.text}" if formula.text else "Shared formula"
                value = f"{expression} [cached result unavailable]"
            if value:
                yield f"{cell.get('r')} {value}"


def _pdf_text(
    data,
    end,
    stopped = None,
):
    """Text up to at least one character past `end`, or all of it if shorter."""
    from core.rag.parsers import parse_pdf_bytes

    key = hashlib.sha256(data).digest()
    batch = _PDF_BATCH
    while not (stopped and stopped.is_set()):
        with _PDFS_LOCK:
            text, start, more = _PDFS.pop(key, ("", 0, True))
            if more and len(text) <= end:
                pages, total = parse_pdf_bytes(data, first_page = start, max_pages = batch)
                parts = [text] if text else []
                parts += [f"## Page {p.page_number}\n\n{t}" for p in pages if (t := p.text.strip())]
                text, start = "\n\n".join(parts), start + batch
                more = start < total
                # Every parse scans the whole PDF for headings, so fixed batches would be quadratic.
                batch *= 2
                if len(text) > _MAX_CHARS:
                    marker = f"\n\n... (PDF extraction text limited to {_MAX_CHARS:,} characters)"
                    text, more = text[: _MAX_CHARS - len(marker)].rstrip() + marker, False
            _PDFS[key] = text, start, more
            while len(_PDFS) > _PDFS_MAX:
                _PDFS.popitem(last = False)
        if not more or len(text) > end:
            return text or "(PDF contains no extractable text)"
    return ""


def _kept_office_text(key, text = None):
    """Keep `text`, or without one look it up. Each use renews the time, so the first entry is the oldest."""
    with _OFFICE_LOCK:
        now = monotonic()
        while _OFFICE and next(iter(_OFFICE.values()))[1] <= now:
            _OFFICE.popitem(last = False)
        kept = _OFFICE.pop(key, None)
        if text is None and kept:
            text = kept[0]
        if text is not None:
            _OFFICE[key] = text, now + _OFFICE_SECONDS
            if len(_OFFICE) > _OFFICE_MAX:
                _OFFICE.popitem(last = False)
    return text


def _text(
    data,
    end = _MAX_CHARS,
    stopped = None,
):
    if data.startswith(b"%PDF-"):
        return _pdf_text(data, end, stopped)
    if data.startswith(b"PK\x03\x04"):
        key = hashlib.sha256(data).digest()
        text = _kept_office_text(key)
        if text is None:
            result = io.StringIO()
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for line in _office_text(archive):
                    if result.tell() + len(line) > _MAX_CHARS:
                        result.write("[Document preview truncated]")
                        break
                    result.write(line + "\n")
            text = _kept_office_text(key, result.getvalue())
        return text
    if b"\x00" in data:
        raise ValueError("Unsupported binary file.")
    return data.decode("utf-8-sig")


async def extract(data: bytes, offset: int):
    if offset < 0:
        raise ValueError("Offset must be non-negative.")
    end = offset + 16000
    stopped = threading.Event()
    try:
        text = await asyncio.to_thread(_text, data, end, stopped)
    except Exception:
        raise ValueError(
            "Could not read the file. Use UTF-8 text, PDF, DOCX or a small XLSX workbook."
        ) from None
    finally:
        # Cancelling the await does not stop the thread.
        stopped.set()
    return {"text": text[offset:end], "next_offset": end if end < len(text) else None}
