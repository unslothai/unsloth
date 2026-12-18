# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import io
import posixpath
import re
import zipfile


def _office_text(archive):
    from lxml import etree

    if sum(f.file_size for f in archive.infolist()) > 32 * 1024 * 1024:
        raise ValueError("This document is too large to expand.")

    def xml(path):
        return etree.fromstring(
            archive.read(path), parser = etree.XMLParser(resolve_entities = False, no_network = True)
        )

    if "word/document.xml" in archive.namelist():
        for paragraph in xml("word/document.xml").iter("{*}p"):
            yield "".join(t.text or "" for t in paragraph.iter("{*}t"))
        return
    sheets = sorted(
        p for p in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", p)
    )
    if not sheets:
        raise ValueError("Expected an XLSX workbook or DOCX document.")
    strings = []
    if "xl/sharedStrings.xml" in archive.namelist():
        strings = ["".join(s.itertext()) for s in xml("xl/sharedStrings.xml").iter("{*}si")]
    names = {}
    if {"xl/workbook.xml", "xl/_rels/workbook.xml.rels"}.issubset(archive.namelist()):
        targets = {
            rel.get("Id"): posixpath.normpath(posixpath.join("xl", rel.get("Target", ""))).lstrip(
                "/"
            )
            for rel in xml("xl/_rels/workbook.xml.rels").iter("{*}Relationship")
        }
        for sheet in xml("xl/workbook.xml").iter("{*}sheet"):
            rid = next((v for k, v in sheet.items() if k.endswith("}id")), None)
            if targets.get(rid) in sheets and sheet.get("name"):
                names[targets[rid]] = sheet.get("name")
    for path in sheets:
        yield names.get(path, path.split("/")[-1].removesuffix(".xml"))
        for cell in xml(path).iter("{*}c"):
            value = cell.findtext("{*}v", "")
            if cell.get("t") == "s" and value:
                value = strings[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(t.text or "" for t in cell.iter("{*}t"))
            formula = cell.find("{*}f")
            # A string formula can deliberately cache the empty string.
            cached_blank = cell.get("t") == "str" and cell.find("{*}v") is not None
            if formula is not None and not value and not cached_blank:
                expression = f"={formula.text}" if formula.text else "Shared formula"
                value = f"{expression} [cached result unavailable]"
            if value:
                yield f"{cell.get('r')} {value}"


def _text(data):
    if data.startswith(b"%PDF-"):
        from core.inference.tools import _extract_pdf_text
        return _extract_pdf_text(data, max_chars = 1_000_000)
    if data.startswith(b"PK\x03\x04"):
        result = io.StringIO()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for line in _office_text(archive):
                if result.tell() + len(line) > 1_000_000:
                    result.write("[Document preview truncated]")
                    break
                result.write(line + "\n")
        return result.getvalue()
    if b"\x00" in data:
        raise ValueError("Unsupported binary file.")
    return data.decode("utf-8-sig")


async def extract(data: bytes, offset: int):
    if offset < 0:
        raise ValueError("Offset must be non-negative.")
    try:
        text = await asyncio.to_thread(_text, data)
    except Exception:
        raise ValueError(
            "Could not read the file. Use UTF-8 text, PDF, DOCX or a small XLSX workbook."
        ) from None
    end = offset + 16000
    return {"text": text[offset:end], "next_offset": end if end < len(text) else None}
