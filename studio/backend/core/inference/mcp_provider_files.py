# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded text previews shared by the read-only file tools."""

from __future__ import annotations

import asyncio
import io
import re
import zipfile


def _office_text(archive, workbook):
    from lxml import etree

    if sum(f.file_size for f in archive.infolist()) > 32 * 1024 * 1024:
        raise ValueError("This document is too large to expand.")

    def xml(path):
        return etree.fromstring(
            archive.read(path), parser = etree.XMLParser(resolve_entities = False, no_network = True)
        )

    if not workbook and "word/document.xml" in archive.namelist():
        for paragraph in xml("word/document.xml").iter("{*}p"):
            yield "".join(t.text or "" for t in paragraph.iter("{*}t"))
        return
    sheets = sorted(p for p in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", p))
    if not sheets:
        raise ValueError("Expected an XLSX workbook or DOCX document.")
    strings = []
    if "xl/sharedStrings.xml" in archive.namelist():
        strings = ["".join(s.itertext()) for s in xml("xl/sharedStrings.xml").iter("{*}si")]
    for path in sheets:
        yield path.split("/")[-1].removesuffix(".xml")
        for cell in xml(path).iter("{*}c"):
            value = cell.findtext("{*}v", "")
            if cell.get("t") == "s":
                value = strings[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(t.text or "" for t in cell.iter("{*}t"))
            if value:
                yield f"{cell.get('r')} {value}"


def _text(data, workbook):
    if workbook and not data.startswith(b"PK\x03\x04"):
        raise ValueError("Expected an Excel workbook.")
    if data.startswith(b"%PDF-"):
        from core.inference.tools import _extract_pdf_text
        return _extract_pdf_text(data, max_chars = 1_000_000)
    if data.startswith(b"PK\x03\x04"):
        result = io.StringIO()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for line in _office_text(archive, workbook):
                if result.tell() + len(line) > 1_000_000:
                    result.write("[Document preview truncated]")
                    break
                result.write(line + "\n")
        return result.getvalue()
    if b"\x00" in data:
        raise ValueError("Unsupported binary file.")
    return data.decode("utf-8-sig")


async def extract(data: bytes, offset: int, *, workbook: bool = False):
    if offset < 0:
        raise ValueError("Offset must be non-negative.")
    try:
        text = await asyncio.to_thread(_text, data, workbook)
    except Exception:
        if workbook:
            raise ValueError("Select an XLSX workbook returned by search_workbooks.") from None
        raise ValueError("Could not read the file. Use UTF-8 text, PDF, DOCX or a small XLSX workbook.") from None
    end = offset + 16000
    return {"text": text[offset:end], "next_offset": end if end < len(text) else None}
