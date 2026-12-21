# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import io
import math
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


def _text(data):
    if data.startswith(b"%PDF-"):
        from core.inference.tools import _extract_pdf_text
        return (
            _extract_pdf_text(data, max_chars = 1_000_000, max_pages = None)
            or "(PDF contains no extractable text)"
        )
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
