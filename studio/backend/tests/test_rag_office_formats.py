# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Office, OpenDocument, e-book, email and RTF files: parsing, upload and indexing."""

import datetime as dt
import io
import re
import struct
import time
import zipfile
from email.message import EmailMessage
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from pathlib import Path

import pytest
from fastapi import UploadFile

from core.rag import cfb, config, ingestion, office_formats, parsers, store
from routes.rag import _save_upload
from storage import rag_db

from ._compound_file import compound_file

S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
REL = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
ODF = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
    'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"'
)


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def _text(path):
    return "\n".join(page.text for page in parsers.parse(str(path)))


def build_xlsx(path):
    serial = (dt.date(2026, 3, 31) - dt.date(1899, 12, 30)).days
    return _zip(
        path,
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="Revenue" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/sharedStrings.xml": f"<sst {S}><si><t>Region</t></si>"
            "<si><r><t>Zebra</t></r><r><t>marker</t></r><rPh><t>ignored</t></rPh></si></sst>",
            "xl/styles.xml": f'<styleSheet {S}><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>Q1</t></is></c></row>'
            f'<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>1200.5</v></c><c r="C2" s="1"><v>{serial}</v></c>'
            '<c r="D2" t="b"><v>1</v></c><c r="F2" t="str"><v>formula text</v></c></row>'
            "</sheetData></worksheet>",
        },
    )


def build_pptx(path):
    run = lambda text: f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
    return _zip(
        path,
        {
            "ppt/presentation.xml": f'<p:presentation {P}><p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": f'<Relationships {REL}><Relationship Id="rId2" Target="slides/slide1.xml"/></Relationships>',
            "ppt/slides/slide1.xml": f"<p:sld {P}><p:cSld><p:spTree>"
            f"<p:sp><p:txBody>{run('Quarterly review')}</p:txBody></p:sp>"
            "<p:graphicFrame><a:graphic><a:graphicData><a:tbl>"
            f"<a:tr><a:tc><a:txBody>{run('Region')}</a:txBody></a:tc><a:tc><a:txBody>{run('Q1')}</a:txBody></a:tc></a:tr>"
            f"<a:tr><a:tc><a:txBody>{run('North')}</a:txBody></a:tc><a:tc><a:txBody>{run('1200')}</a:txBody></a:tc></a:tr>"
            "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
            f"<p:sp><p:txBody>{run('Revenue increased')}</p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:sld>",
            "ppt/slides/_rels/slide1.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="../notesSlides/notesSlide1.xml"/></Relationships>',
            "ppt/notesSlides/notesSlide1.xml": f"<p:notes {P}><p:cSld><p:spTree>"
            '<p:sp><p:nvSpPr><p:cNvPr id="5" name="Slide Number"/><p:cNvSpPr/><p:nvPr><p:ph type="sldNum" idx="5"/></p:nvPr></p:nvSpPr>'
            '<p:txBody><a:p><a:fld id="{1}" type="slidenum"><a:t>1</a:t></a:fld></a:p></p:txBody></p:sp>'
            f"<p:sp><p:txBody>{run('2026')}{run('Speaker notes zebramarker')}</p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:notes>",
        },
    )


def _odf(path, body):
    suffix = Path(path).suffix
    kind = {".odt": "text", ".ods": "spreadsheet", ".odp": "presentation"}.get(suffix)
    if kind is None:
        kind = {".ott": "text", ".ots": "spreadsheet", ".otp": "presentation"}[suffix] + "-template"
    return _zip(
        path,
        {
            "mimetype": f"application/vnd.oasis.opendocument.{kind}",
            "content.xml": f"<office:document-content {ODF}><office:body>{body}</office:body></office:document-content>",
        },
    )


def build_odt(path):
    return _odf(
        path,
        "<office:text><text:h>Quarterly report</text:h>"
        '<text:p>Revenue<text:s text:c="2"/>increased<text:note><text:note-body><text:p>see appendix</text:p></text:note-body></text:note>.</text:p>'
        "<table:table><table:table-row><table:table-cell><text:p>Zebramarker</text:p></table:table-cell>"
        "<table:table-cell><text:p>1200</text:p></table:table-cell></table:table-row></table:table></office:text>",
    )


def build_ods(path):
    return _odf(
        path,
        '<office:spreadsheet><table:table table:name="Revenue">'
        "<table:table-row><table:table-cell><text:p>Region</text:p></table:table-cell>"
        '<table:table-cell table:number-columns-repeated="2"><text:p>Q</text:p></table:table-cell>'
        '<table:table-cell table:number-columns-repeated="16000"/></table:table-row>'
        '<table:table-row table:number-rows-repeated="1048000"><table:table-cell table:number-columns-repeated="16000"/></table:table-row>'
        "<table:table-row><table:table-cell><text:p>Zebramarker</text:p></table:table-cell></table:table-row>"
        "</table:table></office:spreadsheet>",
    )


def build_odp(path):
    return _odf(
        path,
        "<office:presentation>"
        "<draw:page><draw:frame><draw:text-box><text:p>First slide</text:p></draw:text-box></draw:frame>"
        "<presentation:notes><draw:frame><draw:text-box><text:p>zebramarker notes</text:p></draw:text-box></draw:frame></presentation:notes></draw:page>"
        "<draw:page><draw:frame><draw:text-box><text:p>Second slide revenue</text:p></draw:text-box></draw:frame></draw:page>"
        "</office:presentation>",
    )


def build_epub(path):
    page = (
        lambda title,
        text: f"<html><head><title>{title}</title></head><body><p>{text}</p></body></html>"
    )
    return _zip(
        path,
        {
            "mimetype": "application/epub+zip",
            "META-INF/container.xml": '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
            "OEBPS/content.opf": '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            '<item id="c1" href="text/Chapter%201.xhtml#start" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="text/c2.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest><spine><itemref idref="nav"/><itemref idref="c2"/><itemref idref="c1"/></spine></package>',
            "OEBPS/nav.xhtml": page("Contents", "navmarker"),
            "OEBPS/text/Chapter 1.xhtml": page("One", "Zebramarker ends the book."),
            "OEBPS/text/c2.xhtml": page("Two", "Revenue increased."),
        },
    )


def build_eml(path):
    message = EmailMessage()
    message["From"] = "Ann <ann@example.com>"
    message["To"] = "bob@example.com"
    message["Subject"] = "Q1 numbers résumé"
    message.set_content("Revenue increased.\nZebramarker in the body.", cte = "base64")
    message.add_alternative("<p>html copy</p>", subtype = "html")
    message.add_attachment(b"x,y\n", maintype = "text", subtype = "csv", filename = "data.csv")
    path.write_bytes(bytes(message))
    return path


def build_mhtml(path):
    # As Chrome saves a page: multipart/related, the page plus its resources.
    message = EmailMessage()
    message["From"] = "<Saved by Blink>"
    message["Subject"] = "Quarterly report"
    message.set_content(
        "<html><body><p>Zebramarker on the page.</p><img src='logo.png'></body></html>",
        subtype = "html",
    )
    message.make_related()
    message.add_related(b"\x89PNG\r\n\x1a\n", maintype = "image", subtype = "png", cid = "<logo>")
    path.write_bytes(bytes(message))
    return path


def build_xhtml(path):
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>Report</title><style>p{}</style></head><body><p>Zebramarker résumé</p></body></html>",
        encoding = "utf-8",
    )
    return path


_WORD_TYPES = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
    ".docm": "application/vnd.ms-word.document.macroEnabled.main+xml",
    ".dotx": "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
    ".dotm": "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
}


def build_word(path):
    import docx

    document = docx.Document()
    document.add_paragraph("Quarterly report")
    document.add_table(rows = 1, cols = 2).rows[0].cells[0].text = "Zebramarker"
    buffer = io.BytesIO()
    document.save(buffer)
    with zipfile.ZipFile(buffer) as source, zipfile.ZipFile(path, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == "[Content_Types].xml":
                data = data.replace(
                    _WORD_TYPES[".docx"].encode(), _WORD_TYPES[path.suffix].encode()
                )
            target.writestr(info, data)
    return path


def build_rtf(path):
    path.write_bytes(
        rb"{\rtf1\ansi\ansicpg1252\uc1{\fonttbl{\f0 Arial;}}{\colortbl;\red0\green0\blue0;}"
        rb"{\*\generator Writer;}\f0 Quarterly report\par Caf\'e9 \u8364? revenue increased\par"
        rb"{\field{\*\fldinst HYPERLINK hiddenmarker}{\fldrslt link text}}\par"
        rb"\trowd Zebramarker\cell 1200\cell\row}"
    )
    return path


def build_doc(path, *, encrypted = False):
    compressed = "Quarterly report\r".encode("cp1252")
    wide = ("Café 東京 \x13 HYPERLINK x \x14link\x15 Zebramarker\x071200\x07\x07").encode(
        "utf-16-le"
    )
    word = bytearray(0x1800)
    flags = 0x0200 | (0x0100 if encrypted else 0)
    struct.pack_into("<HH", word, 0, 0xA5EC, 0xC1)
    struct.pack_into("<H", word, 0x0A, flags)
    struct.pack_into("<H", word, 32, 14)  # csw
    struct.pack_into("<H", word, 62, 22)  # cslw
    ccp = len(compressed) + len(wide) // 2
    footnote, endnote, text_box = "\x02 Footnote detail\r", "\x02 Endnote source\r", "Boxed text\r"
    struct.pack_into("<i", word, 64 + 3 * 4, ccp)  # ccpText
    struct.pack_into("<i", word, 64 + 4 * 4, len(footnote))  # ccpFtn
    struct.pack_into("<i", word, 64 + 8 * 4, len(endnote))  # ccpEdn
    struct.pack_into("<i", word, 64 + 9 * 4, len(text_box))  # ccpTxbx
    struct.pack_into("<H", word, 152, 93)  # cbRgFcLcb
    stories = (footnote + endnote + text_box).encode("utf-16-le")
    word[0x1000 : 0x1000 + len(compressed)] = compressed
    word[0x1400 : 0x1400 + len(wide)] = wide
    word[0x1600 : 0x1600 + len(stories)] = stories
    cps = [0, len(compressed), ccp, ccp + len(stories) // 2]
    pcds = [(0x2000 | 0x40000000), 0x1400, 0x1600]
    plc = struct.pack("<4I", *cps) + b"".join(struct.pack("<HIH", 0, fc, 0) for fc in pcds)
    clx = b"\x01" + struct.pack("<H", 2) + b"\0\0" + b"\x02" + struct.pack("<I", len(plc)) + plc
    struct.pack_into("<II", word, 154 + 33 * 8, 0, len(clx))  # fcClx, lcbClx
    path.write_bytes(compound_file({("WordDocument",): bytes(word), ("1Table",): clx}))
    return path


def test_doc_refuses_pieces_that_repeat_one_range(tmp_path):
    word = bytearray(0x1800)
    struct.pack_into("<HH", word, 0, 0xA5EC, 0xC1)
    struct.pack_into("<H", word, 0x0A, 0x0200)
    struct.pack_into("<H", word, 32, 14)  # csw
    struct.pack_into("<H", word, 62, 22)  # cslw
    word[0x1000:0x1040] = b"z" * 64
    n = 400  # 400 pieces of 64 chars, all from the same 64 bytes
    struct.pack_into("<i", word, 64 + 3 * 4, 64 * n)  # ccpText
    struct.pack_into("<H", word, 152, 93)  # cbRgFcLcb
    plc = struct.pack(f"<{n + 1}I", *range(0, 64 * (n + 1), 64))
    plc += struct.pack("<HIH", 0, 0x2000 | 0x40000000, 0) * n
    clx = b"\x02" + struct.pack("<I", len(plc)) + plc
    struct.pack_into("<II", word, 154 + 33 * 8, 0, len(clx))  # fcClx, lcbClx
    path = tmp_path / "pieces.doc"
    path.write_bytes(compound_file({("WordDocument",): bytes(word), ("1Table",): clx}))
    with pytest.raises(ValueError, match = "repeats too much content"):
        parsers.parse(str(path))


def _record(kind, body):
    return struct.pack("<HH", kind, len(body)) + body


def build_xls(path):
    def short(text, size = 1):
        return struct.pack("<B" if size == 1 else "<H", len(text)) + b"\0" + text.encode("latin-1")

    # SST: "Region", then a string whose characters continue, wide, in a CONTINUE record.
    sst = struct.pack("<II", 2, 2) + struct.pack("<HB", 6, 0) + b"Region"
    sst += struct.pack("<HB", 12, 0) + b"Zebra"
    cont = b"\x01" + "marker€".encode("utf-16-le")
    xf = lambda fmt: _record(0x00E0, struct.pack("<HH", 0, fmt) + b"\0" * 16)
    globals_ = (
        _record(0x0809, b"\0" * 16)
        + _record(0x0085, b"\0" * 4 + b"\0\0" + short("Revenue"))
        + _record(0x00FC, sst)
        + _record(0x003C, cont)
        + _record(0x041E, struct.pack("<H", 164) + short("yyyy-mm-dd", 2))
        + xf(0)
        + xf(14)
        + xf(164)
        + _record(0x000A, b"")
    )
    serial = (dt.date(2026, 3, 31) - dt.date(1899, 12, 30)).days
    rk_int = lambda n: ((n << 2) | 2) & 0xFFFFFFFF
    sheet = (
        _record(0x0809, b"\0" * 16)
        + _record(0x00FD, struct.pack("<HHHI", 0, 0, 0, 0))
        + _record(0x0203, struct.pack("<HHHd", 0, 1, 0, 1200.5))
        + _record(0x00FD, struct.pack("<HHHI", 1, 0, 0, 1))
        + _record(0x027E, struct.pack("<HHHI", 1, 1, 0, rk_int(-7)))
        + _record(
            0x00BD,
            struct.pack("<HH", 2, 0)
            + struct.pack("<HI", 0, rk_int(3))
            + struct.pack("<HI", 0, rk_int(4))
            + struct.pack("<H", 1),
        )
        + _record(0x0809, b"\0" * 16)  # embedded chart
        + _record(0x000A, b"")
        + _record(0x0006, struct.pack("<HHH", 3, 0, 0) + b"\0" * 6 + b"\xff\xff" + b"\0" * 6)
        + _record(0x0207, short("formula text", 2))
        + _record(0x0205, struct.pack("<HHHBB", 3, 1, 0, 1, 0))
        + _record(0x0203, struct.pack("<HHHd", 4, 0, 2, serial))
        + _record(0x027E, struct.pack("<HHHI", 4, 1, 1, rk_int(serial + 1)))
        + _record(0x000A, b"")
    )
    stream = bytearray(globals_ + sheet)
    struct.pack_into("<I", stream, 4 + 16 + 4, len(globals_))  # BOUNDSHEET lbPlyPos
    path.write_bytes(compound_file({("Workbook",): bytes(stream)}))
    return path


def _ppt_atom(
    kind,
    body,
    inst = 0,
):
    return struct.pack("<HHI", inst << 4, kind, len(body)) + body


def _ppt_container(
    kind,
    children,
    inst = 0,
):
    body = b"".join(children)
    return struct.pack("<HHI", (inst << 4) | 0xF, kind, len(body)) + body


def build_ppt(path, *, from_slides = False):
    chars = lambda text: _ppt_atom(0x0FA0, text.encode("utf-16-le"))
    persist = _ppt_atom(0x03F3, b"\0" * 20)
    if from_slides:
        slides = [
            _ppt_container(
                0x03EE, [_ppt_container(0x040C, [_ppt_container(0xF00D, [chars(text)])])]
            )
            for text in ("Drawn slide", "Zebramarker drawn")
        ]
        document = _ppt_container(0x03E8, slides)
    else:
        document = _ppt_container(
            0x03E8,
            [
                _ppt_container(
                    0x0FF0,
                    [
                        persist,
                        chars("Quarterly review\rRevenue up"),
                        persist,
                        _ppt_atom(0x0FA8, b"Zebramarker slide"),
                    ],
                    inst = 0,
                ),
                _ppt_container(
                    0x0FF0, [persist, chars("Click to edit Master title style")], inst = 1
                ),
            ],
        )
    path.write_bytes(compound_file({("PowerPoint Document",): document}))
    return path


# PidTagRtfCompressed of "{\\rtf1\\ansi\\ansicpg1252\\pard Zebramarker in the RTF body\\par repeat repeat repeat}".
RTF_COMPRESSED = bytes.fromhex(
    "49000000520000004c5a4675a3e8a93d03000a007263706731323502320af3205a656272612900c0726b04902"
    "00b80207444686507f054462006e064c6790aa30970706561054010cb027d1210"
)


def build_ansi_msg(path):
    """String8 properties in code page 1251 and only a compressed RTF body."""
    props = b"\0" * 32 + struct.pack("<IIQ", 0x3FFD0003, 0, 1251)
    streams = {
        ("__substg1.0_0037001E",): "Привет".encode("cp1251"),
        ("__substg1.0_0C1A001E",): "Иван".encode("cp1251"),
        ("__substg1.0_10090102",): RTF_COMPRESSED,
        ("__properties_version1.0",): props,
    }
    path.write_bytes(compound_file(streams))
    return path


def build_saved_ppt(path, *, broken_link = False):
    """Saved twice: the second save replaces the slide, adds notes and leaves the old slide behind."""
    chars = lambda text: _ppt_atom(0x0FA0, text.encode("utf-16-le"))
    textbox = lambda *atoms: _ppt_container(0xF00D, list(atoms))
    drawing = lambda *boxes: _ppt_container(0x040C, [_ppt_container(0xF002, list(boxes))])
    persist = lambda ref, sheet_id: _ppt_atom(0x03F3, struct.pack("<5I", ref, 0, 1, sheet_id, 0))
    stale = _ppt_container(0x03EE, [drawing(textbox(chars("Stale slide text")))])
    slide = _ppt_container(
        0x03EE,
        [
            drawing(
                textbox(_ppt_atom(0x0F9E, struct.pack("<I", 0))),
                textbox(chars("Text box zebramarker")),
            )
        ],
    )
    notes = _ppt_container(
        0x03F0,
        [
            _ppt_atom(0x03F1, struct.pack("<IHH", 256, 0, 0)),
            drawing(textbox(chars("Speaker notes")), textbox(chars("*"))),
        ],
    )
    document = _ppt_container(
        0x03E8,
        [
            _ppt_container(
                0x0FF0,
                [persist(2, 256), _ppt_atom(0x0F9F, b"\0" * 4), chars("Title from list")],
                inst = 0,
            ),
            _ppt_container(0x0FF0, [persist(3, 257)], inst = 2),
        ],
    )
    stream = bytearray()

    def put(record):
        stream.extend(record)
        return len(stream) - len(record)

    def directory(entries):
        body = b"".join(struct.pack("<II", (1 << 20) | pid, offset) for pid, offset in entries)
        return put(_ppt_atom(0x1772, body))

    def user_edit(last, directory_offset):
        offset = len(stream)
        last = offset if broken_link and last else last
        return put(
            _ppt_atom(0x0FF5, struct.pack("<IHBBIIII", 0, 0, 0, 3, last, directory_offset, 1, 4))
        )

    stale_at, doc_at = put(stale), put(document)
    first = user_edit(0, directory([(1, doc_at), (2, stale_at)]))
    slide_at, notes_at = put(slide), put(notes)
    current = user_edit(first, directory([(2, slide_at), (3, notes_at)]))
    current_user = _ppt_atom(0x0FF6, struct.pack("<III", 20, 0xE391C05F, current))
    path.write_bytes(
        compound_file({("PowerPoint Document",): bytes(stream), ("Current User",): current_user})
    )
    return path


def build_msg(path):
    utf16 = lambda text: text.encode("utf-16-le")
    filetime = int(
        (dt.datetime(2026, 10, 6, 10, 0) - dt.datetime(1601, 1, 1)).total_seconds() * 10**7
    )
    props = b"\0" * 32 + struct.pack("<IIQ", (0x0039 << 16) | 0x0040, 0, filetime)
    streams = {
        ("__substg1.0_0037001F",): utf16("Q1 numbers"),
        ("__substg1.0_0C1A001F",): utf16("Ann"),
        ("__substg1.0_0C1F001F",): utf16("ann@example.com"),
        ("__substg1.0_0E04001F",): utf16("Bob"),
        ("__substg1.0_1000001F",): utf16("Revenue increased.\r\nZebramarker in the body."),
        ("__properties_version1.0",): props,
        ("__attach_version1.0_#00000000", "__substg1.0_3707001F"): utf16("data.csv"),
    }
    path.write_bytes(compound_file(streams))
    return path


BUILDERS = {
    ".doc": build_doc,
    **dict.fromkeys((".xls", ".xlt"), build_xls),
    **dict.fromkeys((".ppt", ".pps"), build_ppt),
    ".msg": build_msg,
    ".eml": build_eml,
    ".rtf": build_rtf,
    ".epub": build_epub,
    **dict.fromkeys((".docm", ".dotx", ".dotm"), build_word),
    **dict.fromkeys((".xlsx", ".xlsm", ".xltx", ".xltm"), build_xlsx),
    **dict.fromkeys((".pptx", ".pptm", ".potx", ".potm", ".ppsx", ".ppsm"), build_pptx),
    **dict.fromkeys((".odt", ".ott"), build_odt),
    **dict.fromkeys((".ods", ".ots"), build_ods),
    **dict.fromkeys((".odp", ".otp"), build_odp),
    **dict.fromkeys((".mht", ".mhtml"), build_mhtml),
    **dict.fromkeys((".xhtml", ".xht"), build_xhtml),
}


def test_every_document_type_has_a_fixture():
    assert set(BUILDERS) == config.DOCUMENT_UPLOAD_EXTS
    assert config.DOCUMENT_UPLOAD_EXTS <= config.UPLOAD_EXTS


def test_document_exts_mirror_the_frontend_accept_list():
    source = (
        Path(__file__).resolve().parents[2] / "frontend/src/features/rag/types/rag.ts"
    ).read_text(encoding = "utf-8")
    accept = re.search(r'RAG_DOCUMENT_UPLOAD_ACCEPT =\s*"([^"]+)"', source).group(1)
    assert set(accept.split(",")) == config.DOCUMENT_UPLOAD_EXTS


def test_xlsx_reads_shared_inline_dates_and_gaps(tmp_path):
    text = _text(build_xlsx(tmp_path / "book.xlsx"))
    assert (
        text
        == "Sheet: Revenue\nRegion | Q1\nZebramarker | 1200.5 | 2026-03-31 | TRUE |  | formula text"
    )


def _xlsx_sheet(
    path,
    row_xml,
    styles_xml = None,
):
    members = {
        "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="Cells" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row r="1">{row_xml}</row></sheetData></worksheet>',
    }
    if styles_xml is not None:
        members["xl/styles.xml"] = styles_xml
    return _zip(path, members)


def test_xlsx_preserves_uncached_numeric_formulas(tmp_path):
    path = _zip(
        tmp_path / "uncached.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="Formulas" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row r="1">'
            '<c r="A1"><f>2+3</f></c><c r="C1" t="n"><f>3+4</f><v/></c></row>'
            '<row r="2"><c r="A2"><f>10+20</f><v>30</v></c>'
            '<c r="B2" t="str"><f>IF(TRUE,"","x")</f><v/></c><c r="C2"><v>11</v></c>'
            "</row></sheetData></worksheet>",
        },
    )
    assert _text(path) == "Sheet: Formulas\n=2+3 |  | =3+4\n30 |  | 11"


def test_xlsx_places_out_of_order_cells_by_column_reference(tmp_path):
    path = _xlsx_sheet(
        tmp_path / "unordered.xlsx",
        '<c r="B1" t="inlineStr"><is><t>second</t></is></c>'
        '<c r="A1" t="inlineStr"><is><t>first</t></is></c>',
    )
    assert office_formats.xlsx(str(path)) == [("Sheet: Cells\nfirst | second", None)]


def test_xlsx_reads_strict_boolean_values(tmp_path):
    path = _xlsx_sheet(
        tmp_path / "bools.xlsx",
        '<c r="A1" t="b"><v>1</v></c>'
        '<c r="B1" t="b"><v>true</v></c>'
        '<c r="C1" t="b"><v>0</v></c>'
        '<c r="D1" t="b"><v>false</v></c>'
        '<c r="E1" t="b"/>',
    )
    assert office_formats.xlsx(str(path)) == [("Sheet: Cells\nTRUE | TRUE | FALSE | FALSE", None)]


def test_xlsx_invalid_style_indexes_do_not_select_the_last_format(tmp_path):
    path = _xlsx_sheet(
        tmp_path / "styles.xlsx",
        '<c r="A1" s="-1"><v>42</v></c><c r="B1" s="bad"><v>42</v></c>',
        f'<styleSheet {S}><numFmts><numFmt numFmtId="164" formatCode="0.00"/></numFmts>'
        '<cellXfs><xf numFmtId="164"/></cellXfs></styleSheet>',
    )
    assert office_formats.xlsx(str(path)) == [("Sheet: Cells\n42 | 42", None)]


def _xlsx_strings(path, runs, cached):
    return _zip(
        path,
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="Text" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/sharedStrings.xml": f"<sst {S}><si>{runs}</si></sst>",
            "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row r="1">'
            '<c r="A1" t="s"><v>0</v></c>'
            f'<c r="B1" t="inlineStr"><is>{runs}</is></c>'
            f'<c r="C1" t="str"><f>A1</f><v>{cached}</v></c>'
            '<c r="D1"><v>42</v></c><c r="E1" t="e"><v>#VALUE!</v></c>'
            "</row></sheetData></worksheet>",
        },
    )


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "encoded, expected",
    [
        ("First_x000D_\nSecond_x0009_End", "First\r\nSecond\tEnd"),
        ("Smile _xD83D__xDE00_", "Smile \U0001f600"),
        ("_x005F_x000D_", "_x000D_"),
        ("_x005f_x005F_x000D_", "_x005F_x000D_"),
        ("&amp;_x0041_ _xZZZZ_", "&A _xZZZZ_"),
        ("_X0000_ _x00aB_ _x005F_x0041_", "_X0000_ \u00ab _x0041_"),
        ("A_xD83D_B_xDE00_C", "A\ufffdB\ufffdC"),
        ("plain text", "plain text"),
    ],
)
def test_xlsx_decodes_escaped_cell_strings(tmp_path, strict, encoded, expected):
    path = _xlsx_strings(tmp_path / "text.xlsx", f"<t>{encoded}</t>", encoded)
    if strict:
        path = _strict(path, tmp_path / "strict.xlsx")
    assert office_formats.xlsx(str(path)) == [
        (f"Sheet: Text\n{expected} | {expected} | {expected} | 42 | #VALUE!", None)
    ]


def test_xlsx_decodes_each_run_before_joining_surrogate_pairs(tmp_path):
    runs = (
        "<r><t>_x00</t></r><r><t>0D_</t></r>"
        "<r><t>_xD83D_</t></r><r><t>_xDE00_</t></r>"
        "<rPh><t>ignored_x0041_</t></rPh>"
    )
    path = _xlsx_strings(tmp_path / "rich.xlsx", runs, "cached")
    assert (
        _text(path) == "Sheet: Text\n_x000D_\U0001f600 | _x000D_\U0001f600 | cached | 42 | #VALUE!"
    )


@pytest.mark.parametrize("extension", [".xlsx", ".xlsm", ".xltx", ".xltm"])
def test_escaped_xlsx_uploads_are_searchable(rag_home, stub_embeddings, tmp_path, extension):
    if not rag_db.rag_available():
        pytest.skip("sqlite-vec unavailable here")
    encoded = "Zebra_x006D_arker _xD83D__xDE00_"
    source = _xlsx_strings(tmp_path / f"escaped{extension}", f"<t>{encoded}</t>", encoded)
    stored, filename, _hash = _save_upload(
        UploadFile(file = io.BytesIO(source.read_bytes()), filename = source.name)
    )
    scope = store.thread_scope("escaped-office")
    doc_id, job = ingestion.start_ingestion(
        scope, None, "escaped-office", filename, stored, background = False
    )
    assert ingestion.get_job_status(job)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id)["status"] == "completed"
        assert store.search_lexical(conn, scope, "zebramarker", 5)
    finally:
        conn.close()


def test_pptx_reads_slides_in_order_with_tables_and_notes(tmp_path):
    pages = parsers.parse(str(build_pptx(tmp_path / "deck.pptx")))
    assert [(p.page_number, p.text) for p in pages] == [
        (
            1,
            "Quarterly review\nRegion | Q1\nNorth | 1200\nRevenue increased\nNotes:\n2026\nSpeaker notes zebramarker",
        )
    ]


@pytest.mark.parametrize("with_notes", [True, False])
def test_pptx_identifies_speaker_notes_by_relationship_type(tmp_path, with_notes):
    with zipfile.ZipFile(build_pptx(tmp_path / "plain.pptx")) as z:
        members = {name: z.read(name) for name in z.namelist()}
    kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    notes = members.pop("ppt/notesSlides/notesSlide1.xml")
    members["ppt/media/notesSlide-preview.png"] = b"\x89PNG\r\n\x1a\n"
    rels = f'<Relationship Id="rId1" Type="{kind}/image" Target="../media/notesSlide-preview.png"/>'
    if with_notes:
        members["ppt/remarks/speaker.xml"] = notes
        rels += (
            f'<Relationship Id="rId2" Type="{kind}/notesSlide" Target="../remarks/speaker.xml"/>'
        )
    members["ppt/slides/_rels/slide1.xml.rels"] = f"<Relationships {REL}>{rels}</Relationships>"
    text = _text(_zip(tmp_path / "deck.pptx", members))
    assert "Quarterly review" in text
    assert ("Speaker notes zebramarker" in text) == with_notes


def _equation_deck(path):
    ns = (
        f'{P} xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
    )
    run = lambda text: f"<a:r><a:t>{text}</a:t></a:r>"
    sp = lambda body: f"<p:sp><p:txBody><a:p>{body}</a:p></p:txBody></p:sp>"
    cell = lambda body: f"<a:tc><a:txBody><a:p>{body}</a:p></a:txBody></a:tc>"
    table = lambda body: (
        "<p:graphicFrame><a:graphic><a:graphicData><a:tbl>"
        f"<a:tr>{cell(run('Speed'))}{cell(body)}</a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    either = lambda choice, fallback: (
        f'<mc:AlternateContent><mc:Choice Requires="a14">{choice}</mc:Choice>'
        f"<mc:Fallback>{fallback}</mc:Fallback></mc:AlternateContent>"
    )
    square = (
        "<m:sSup><m:e><m:r><a:rPr/><m:t>v</m:t></m:r></m:e>"
        "<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>"
    )
    half = "<m:f><m:num><m:r><m:t>1</m:t></m:r></m:num><m:den><m:r><m:t>2</m:t></m:r></m:den></m:f>"
    bracket = f'<m:d><m:dPr><m:begChr m:val="["/><m:endChr m:val="]"/></m:dPr><m:e>{half}</m:e><m:e>{square}</m:e></m:d>'
    math = lambda body: f"<a14:m><m:oMathPara><m:oMath>{body}</m:oMath></m:oMathPara></a14:m>"
    with zipfile.ZipFile(build_pptx(path.with_name("plain.pptx"))) as z:
        members = {name: z.read(name) for name in z.namelist()}
    members["ppt/slides/slide1.xml"] = (
        f"<p:sld {ns}><p:cSld><p:spTree>"
        + either(sp(run("Energy is ") + math(half + square) + run(" at all speeds")), sp(run(" ")))
        + either(table(math(square)), table(run(" ")))
        + either(sp(math(bracket)), sp(run(" ")))
        + "</p:spTree></p:cSld></p:sld>"
    )
    members["ppt/notesSlides/notesSlide1.xml"] = (
        f"<p:notes {ns}><p:cSld><p:spTree>"
        + either(sp(run("Explain ") + math(square)), sp(run(" ")))
        + "</p:spTree></p:cSld></p:notes>"
    )
    return _zip(path, members)


def test_pptx_reads_equations_where_they_sit(tmp_path):
    deck = _equation_deck(tmp_path / "deck.pptx")
    expected = (
        "Energy is \\frac{1}{2}v^{2} at all speeds\nSpeed | v^{2}\n[\\frac{1}{2}|v^{2}]"
        "\nNotes:\nExplain v^{2}"
    )
    assert _text(deck) == expected
    assert _text(_strict(deck, tmp_path / "strict.pptx")) == expected


@pytest.mark.parametrize("up, down", [("30000", "-25000"), ("30%", "-25%")])
def test_pptx_keeps_superscript_exponents(tmp_path, up, down):
    def run(text, baseline = None):
        attr = f' baseline="{baseline}"' if baseline else ""
        return f"<a:r><a:rPr{attr}/><a:t>{text}</a:t></a:r>"

    p = lambda *runs: f"<a:p>{''.join(runs)}</a:p>"
    with zipfile.ZipFile(build_pptx(tmp_path / "plain.pptx")) as z:
        members = {name: z.read(name) for name in z.namelist()}
    members["ppt/slides/slide1.xml"] = (
        f"<p:sld {P}><p:cSld><p:spTree><p:sp><p:txBody>"
        + p(run("2.5 × 10"), run("6", up), run(" litres over 40 km"), run("2", up), run("."))
        + p(run("Tolerance is 10"), run("-", up), run("3", up), run(" m of CO"), run("2", down))
        + p(run("Due on the 1"), run("st", up), run(" as claime"), run("d"), run("1,2", up))
        + p(
            run("Room 10"),
            run(" 6", up),
            run(" and Line 10", "0"),
            run("6", up),
            "<a:br/>",
            run("4", up),
            run("He"),
        )
        + "</p:txBody></p:sp><p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr>"
        + f"<a:tc><a:txBody>{p(run('Sun'))}</a:txBody></a:tc>"
        + f"<a:tc><a:txBody>{p(run('1.99 × 10'), run('30', up), run(' kg'))}</a:txBody></a:tc>"
        + "</a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame></p:spTree></p:cSld></p:sld>"
    )
    members["ppt/notesSlides/notesSlide1.xml"] = (
        f"<p:notes {P}><p:cSld><p:spTree><p:sp><p:txBody>{p(run('Say 10'), run('9', up))}"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:notes>"
    )
    assert _text(_zip(tmp_path / "deck.pptx", members)) == (
        "2.5 × 10^6 litres over 40 km^2.\nTolerance is 10^-3 m of CO2\nDue on the 1st as claimed1,2\n"
        "Room 10 6 and Line 10^6\n4He\nSun | 1.99 × 10^30 kg\nNotes:\nSay 10^9"
    )


def test_odt_skips_inline_image_data_but_keeps_text(tmp_path):
    path = _odf(
        tmp_path / "image.odt",
        "<office:text><text:p>Status: "
        '<draw:frame text:anchor-type="as-char"><draw:image>'
        "<office:binary-data>iVBORw0KGgo=</office:binary-data>"
        "<text:p>Approved</text:p></draw:image></draw:frame>"
        " until March.</text:p></office:text>",
    )
    assert _text(path) == "Status: Approved until March."


def test_odt_keeps_paragraph_boundaries_in_inline_text_boxes(tmp_path):
    path = _odf(
        tmp_path / "estimate.odt",
        "<office:text><text:p>Estimate"
        '<draw:frame text:anchor-type="as-char"><draw:text-box>'
        "<text:p>120</text:p><text:p><text:span>45</text:span>0</text:p>"
        "</draw:text-box></draw:frame>USD</text:p></office:text>",
    )
    assert _text(path) == "Estimate\n120\n450\nUSD"


def test_odt_keeps_ruby_base_and_surrounding_text(tmp_path):
    path = _odf(
        tmp_path / "ruby.odt",
        "<office:text><text:p>Guide: "
        "<text:ruby><text:ruby-base><text:span>東京</text:span></text:ruby-base>"
        "<text:ruby-text>とうきょう</text:ruby-text></text:ruby>"
        "都の交通</text:p></office:text>",
    )
    assert _text(path) == "Guide: 東京都の交通"


def test_odt_reads_paragraphs_spaces_notes_and_tables(tmp_path):
    assert _text(build_odt(tmp_path / "memo.odt")) == (
        "Quarterly report\nRevenue  increased [see appendix].\nZebramarker | 1200"
    )


def test_ods_does_not_expand_empty_repeats(tmp_path):
    assert _text(build_ods(tmp_path / "sheet.ods")) == "Sheet: Revenue\nRegion | Q | Q\nZebramarker"


def test_ots_template_is_streamed_like_ods(tmp_path, monkeypatch):
    calls = []
    real = office_formats._ods_streamed
    monkeypatch.setattr(office_formats, "_ods_streamed", lambda *a: calls.append(1) or real(*a))
    path = _odf(
        tmp_path / "plan.ots",
        '<office:spreadsheet><table:table table:name="S"><table:table-row>'
        "<table:table-cell><text:p>Zebramarker</text:p></table:table-cell>"
        "</table:table-row></table:table></office:spreadsheet>",
    )
    assert "Zebramarker" in _text(path)
    assert calls == [1]


def test_ods_keeps_the_width_of_empty_runs_before_content(tmp_path):
    path = _odf(
        tmp_path / "gaps.ods",
        '<office:spreadsheet><table:table table:name="S"><table:table-row>'
        "<table:table-cell><text:p>A</text:p></table:table-cell>"
        '<table:table-cell table:number-columns-repeated="4"/>'
        "<table:table-cell><text:p>F</text:p></table:table-cell>"
        '<table:table-cell table:number-columns-repeated="16000"/>'
        "</table:table-row></table:table></office:spreadsheet>",
    )
    assert _text(path) == "Sheet: S\nA |  |  |  |  | F"


def test_ods_reads_typed_values_without_text(tmp_path):
    path = _odf(
        tmp_path / "values.ods",
        '<office:spreadsheet><table:table table:name="S"><table:table-row>'
        '<table:table-cell office:value-type="float" office:value="1200"/>'
        '<table:table-cell office:value-type="float" office:value="1234567890123456789"/>'
        '<table:table-cell office:value-type="date" office:date-value="2026-03-31"/>'
        '<table:table-cell office:value-type="boolean" office:boolean-value="true"/>'
        '<table:table-cell office:value-type="string" office:string-value="zebramarker"/>'
        '<table:table-cell office:value-type="float" office:value="7"><text:p>7.00</text:p></table:table-cell>'
        "</table:table-row></table:table></office:spreadsheet>",
    )
    assert _text(path) == (
        "Sheet: S\n1200 | 1234567890123456800 | 2026-03-31 | TRUE | zebramarker | 7.00"
    )


# Dates, times and durations match what openpyxl reads back from the same cells.
@pytest.mark.parametrize(
    "serial, number_format, expected",
    [
        (0.5, "h:mm AM/PM", "12:00:00"),
        (1.5, "[h]:mm:ss", "36:00:00"),
        (1.5, "h:mm", "1900-01-01 12:00:00"),
        (1, "yyyy-mm-dd", "1900-01-01"),
        (59, "yyyy-mm-dd", "1900-02-28"),
        (61, "yyyy-mm-dd", "1900-03-01"),
        (0.25, "mm-dd-yy", "06:00:00"),
        (3, '"day" 0', "day 3"),
        (0.25, "0%", "25%"),
        (0.125, "0.0%", "12.5%"),
        (0.285, "0%", "29%"),
        (123, "000000", "000123"),
        (12345678, "000-00-0000", "012-34-5678"),
        (21341234, "00000-0000", "02134-1234"),
        (2134123.6, "00000-0000", "00213-4124"),
        (2125551234, "(000) 000-0000", "(212) 555-1234"),
        (5551234, "###-####", "555-1234"),
        (12, "###-####", "-12"),
        (12, "(###) ###-####", "() -12"),
        (12, '###"left"###"right"###', "leftright12"),
        (1, "0-##", "1"),
        (5551234, "(000) ###-####", "5551234"),
        (0.5, "# ?/?", "0.5"),
        (1234.5, "0-0.00", "1234.5"),
        (-1234.5, "#,##0.00", "-1,234.50"),
        (-1234.5, "#,##0.00;(#,##0.00)", "(1,234.50)"),
        (0, "0;-0;;@", ""),
        (-5, "0;;", ""),
        (-5, "0;;0", ""),
        (5, "0;;", "5"),
        (0, '0;-0;"a;b";@', "a;b"),
        (-1234.5, '_(* #,##0_);_(* \\(#,##0\\);_(* "-"??_);_(@_)', " (1,235)"),
        (-5, "0.00;[Red]", "5"),
        (-5, "0;[Red]* ", ""),
        (0, "0.00;;@", "0.00"),
        (-5.5, "0.00;;@", ""),
        (-5.5, "0.00;[h]", "-5.5"),
        (0.5, "[$-F400];-0;0;@", "0.5"),
        (0, "0\\;;-0;;@", ""),
        (12345.678, "0.00E+00", "1.23E+04"),
        (12345.678, "##0.0E+0", "12.3E+3"),
        (0.000285, "0.0E+0", "2.9E-4"),
        (1234.5, '"$"#,##0', "$1,235"),
        (1234.5, "[$\u20ac-407]#,##0.00", "\u20ac1,234.50"),
        (0.5, "#.##", ".5"),
        (1.234, "0.0#", "1.23"),
        (1500000, '#,##0,,"M"', "2M"),
        (1234567890, '$#,##0.0,,"M"', "$1,234.6M"),
        (1234567, '#,##0.0,"K"', "1,234.6K"),
        (123456789, "0.00,,", "123.46"),
        (1234.5, "General", "1234.5"),
        ("0.30000000000000004", "General", "0.3"),
        ("110.00000000000001", "General", "110"),
        ("0.99499999999999988", "0.00", "1.00"),
        ("0.90499999999999992", "#,##0.00", "0.91"),
        ("1.2449999999999999", "$#,##0.00", "$1.25"),
        ("0.66666666666666663", "0.0000000000000000", "0.6666666666666670"),
        (1234567890123.125, "0.00", "1234567890123.13"),
        (-1234567890123.125, "General", "-1234567890123.13"),
        ("999999999999999.875", "General", "1000000000000000"),
        ("1e15", "General", "1000000000000000"),
        (1234567890123456, "General", "1234567890123456"),
        (-123456789012345678, "General", "-123456789012345680"),
        (9007199254740992, "General", "9007199254740992"),
        ("999999999999999868928", "General", "999999999999999900000"),
        pytest.param("1e21", "General", "1e+21", id = "upper-long-number-bound"),
        ("1e15", "yyyy-mm-dd", "1000000000000000"),
        (-1234567890123456, "#,##0", "-1,234,567,890,123,456"),
        (1.7976931348623157e308, "General", "1.7976931348623157e+308"),
        (5, "[>100]0;0.0", "5"),
        pytest.param(1234.5, "0" * 5000, "1234.5", id = "oversized-format-left-as-stored"),
    ],
)
def test_xlsx_shows_numbers_as_formatted(tmp_path, serial, number_format, expected):
    path = _zip(
        tmp_path / "times.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="T" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/styles.xml": f'<styleSheet {S}><numFmts><numFmt numFmtId="164" formatCode="{escape(number_format, {chr(34): "&quot;"})}"/></numFmts>'
            '<cellXfs><xf numFmtId="0"/><xf numFmtId="164"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row r="1"><c r="A1" s="1"><v>{serial}</v></c></row></sheetData></worksheet>',
        },
    )
    assert _text(path) == (f"Sheet: T\n{expected}" if expected else "")


def test_xlsx_reads_each_number_format_once_per_workbook(tmp_path, monkeypatch):
    # Styles 1 and 3 share a format; style 2 is a built-in date with no code; style 4 a built-in number.
    styles = (
        f'<styleSheet {S}><numFmts><numFmt numFmtId="164" formatCode="#,##0.00;(#,##0.00);&quot;zero&quot;"/>'
        '<numFmt numFmtId="165" formatCode="0.0%"/></numFmts><cellXfs><xf numFmtId="0"/>'
        '<xf numFmtId="164"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="3"/><xf numFmtId="165"/></cellXfs></styleSheet>'
    )
    money = '#,##0.00;(#,##0.00);"zero"'
    formats = {1: (164, money), 2: (14, ""), 3: (164, money), 4: (3, ""), 5: (165, "0.0%")}
    values = [(1234.5, 1), (-2.25, 3), (0, 1), (46000, 2), (1234567, 4), (0.125, 5), (-0.5, 5)]
    rows = "".join(
        f'<row r="{r}">'
        + "".join(
            f'<c r="{chr(65 + i)}{r}" s="{style}"><v>{value * r}</v></c>'
            for i, (value, style) in enumerate(values)
        )
        + "</row>"
        for r in range(1, 41)
    )
    path = _zip(
        tmp_path / "formats.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="A" sheetId="1" r:id="rId1"/><sheet name="B" sheetId="2" r:id="rId2"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>',
            "xl/styles.xml": styles,
            "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData>{rows}</sheetData></worksheet>",
            "xl/worksheets/sheet2.xml": f"<worksheet {S}><sheetData>{rows}</sheetData></worksheet>",
        },
    )
    tokenized = []
    real_tokens = office_formats._format_tokens
    monkeypatch.setattr(
        office_formats, "_format_tokens", lambda code: tokenized.append(code) or real_tokens(code)
    )
    text = _text(path)
    assert sorted(tokenized) == ["#,##0", money, "0.0%"]
    expected = "\n".join(
        " | ".join(
            office_formats._cell_number(float(value * r), *formats[style], False)
            for value, style in values
        )
        for r in range(1, 41)
    )
    assert text == f"Sheet: A\n{expected}\nSheet: B\n{expected}"
    assert (
        text.splitlines()[1] == "1,234.50 | (2.25) | zero | 2025-12-09 | 1,234,567 | 12.5% | -50.0%"
    )


def test_xlsx_finds_the_workbook_through_package_relationships(tmp_path):
    path = _zip(
        tmp_path / "moved.xlsx",
        {
            "_rels/.rels": f'<Relationships {REL}><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="book/main.xml"/></Relationships>',
            "book/main.xml": f'<workbook {S}><sheets><sheet name="M" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "book/_rels/main.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="sheet.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="strings.xml"/></Relationships>',
            "book/strings.xml": f"<sst {S}><si><t>zebramarker</t></si></sst>",
            "book/sheet.xml": f'<worksheet {S}><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row></sheetData></worksheet>',
        },
    )
    assert _text(path) == "Sheet: M\nzebramarker"


def test_xml_parts_are_bounded_by_element_count(tmp_path):
    row = "<c/>" * 200_001  # one streamed row
    sheet_bomb = _zip(
        tmp_path / "row.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="B" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData><row>{row}</row></sheetData></worksheet>",
        },
    )
    tree_bomb = _zip(
        tmp_path / "tree.xlsx",
        {"xl/workbook.xml": f"<workbook {S}>" + "<x/>" * 2_000_001 + "</workbook>"},
    )
    deep = _zip(
        tmp_path / "deep.ods",
        {
            "mimetype": "application/vnd.oasis.opendocument.spreadsheet",
            "content.xml": "<a>" * 600 + "</a>" * 600,
        },
    )
    for path in (sheet_bomb, tree_bomb, deep):
        with pytest.raises(ValueError, match = "too large to index|nested too deeply"):
            parsers.parse(str(path))


@pytest.mark.parametrize("format_id", [14, 31, 57, 75])
def test_xlsx_builtin_date_formats_include_locale_ids(tmp_path, format_id):
    serial = (dt.date(2026, 3, 31) - dt.date(1899, 12, 30)).days
    path = _zip(
        tmp_path / "dates.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="D" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/styles.xml": f'<styleSheet {S}><cellXfs><xf numFmtId="0"/><xf numFmtId="{format_id}"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row r="1"><c r="A1" s="1"><v>{serial}</v></c></row></sheetData></worksheet>',
        },
    )
    assert _text(path) == "Sheet: D\n2026-03-31"


@pytest.mark.parametrize("cat, val", [("cat", "val"), ("xVal", "yVal")])
def test_pptx_reads_chart_titles_and_cached_data(tmp_path, cat, val):
    C = 'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    pt = lambda i, v: f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>'
    series = lambda name, values: (
        f"<c:ser><c:tx><c:strRef><c:strCache>{pt(0, name)}</c:strCache></c:strRef></c:tx>"
        f"<c:{cat}><c:strRef><c:strCache>{pt(0, 'North')}{pt(1, 'South')}</c:strCache></c:strRef></c:{cat}>"
        f"<c:{val}><c:numRef><c:numCache>{pt(0, values[0])}{pt(1, values[1])}</c:numCache></c:numRef></c:{val}></c:ser>"
    )
    path = _zip(
        tmp_path / "chart.pptx",
        {
            "ppt/presentation.xml": f'<p:presentation {P}><p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": f'<Relationships {REL}><Relationship Id="rId2" Target="slides/slide1.xml"/></Relationships>',
            "ppt/slides/slide1.xml": f"<p:sld {P}><p:cSld><p:spTree><p:graphicFrame><a:graphic><a:graphicData>"
            '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" r:id="rId3"/>'
            "</a:graphicData></a:graphic></p:graphicFrame></p:spTree></p:cSld></p:sld>",
            "ppt/slides/_rels/slide1.xml.rels": f'<Relationships {REL}><Relationship Id="rId3" Target="../charts/chart1.xml"/></Relationships>',
            "ppt/charts/chart1.xml": f"<c:chartSpace {C}><c:chart><c:title><c:tx><c:rich><a:p><a:r><a:t>Sales zebramarker</a:t></a:r></a:p></c:rich></c:tx></c:title>"
            f"<c:plotArea><c:barChart>{series('Q1', (1200, 900))}{series('Q2', (1300, 950))}</c:barChart>"
            "<c:valAx><c:title><c:tx><c:strRef><c:f>Sheet1!$E$2</c:f>"
            f"<c:strCache>{pt(0, 'USD thousands')}</c:strCache></c:strRef></c:tx></c:title></c:valAx>"
            "</c:plotArea></c:chart></c:chartSpace>",
        },
    )
    assert (
        _text(path)
        == "Sales zebramarker\nUSD thousands\nQ1 | Q2\nNorth | 1200 | 1300\nSouth | 900 | 950"
    )


@pytest.mark.parametrize(
    "date_system, field, num_format, serials, expected",
    [
        pytest.param(
            '<c:date1904 val="0"/>',
            "cat",
            r"yyyy\-mm\-dd",
            ("45292", "45444"),
            ("2024-01-01", "2024-06-01"),
            id = "1900",
        ),
        pytest.param(
            "<c:date1904/>",
            "cat",
            r"yyyy\-mm\-dd",
            ("43830", "43982"),
            ("2024-01-01", "2024-06-01"),
            id = "1904",
        ),
        pytest.param(
            '<c:date1904 val="1"/>',
            "cat",
            "m/d/yyyy",
            ("43830", "43982"),
            ("2024-01-01", "2024-06-01"),
            id = "1904-explicit",
        ),
        pytest.param(
            "",
            "xVal",
            "m/d/yyyy h:mm",
            ("45292.75", "45444"),
            ("2024-01-01 18:00:00", "2024-06-01"),
            id = "scatter-x",
        ),
        pytest.param("", "cat", "h:mm", ("0.5", "0.75"), ("12:00:00", "18:00:00"), id = "time"),
        pytest.param("", "cat", "[h]:mm", ("1.5", "1e304"), ("36:00:00", "1e+304"), id = "duration"),
        pytest.param(
            "", "cat", "[H]:MM", ("1.5", "2.25"), ("36:00:00", "54:00:00"), id = "duration-upper"
        ),
        pytest.param(
            "", "cat", "General", ("45292", "45444"), ("45292", "45444"), id = "numeric-category"
        ),
        pytest.param(
            "",
            "cat",
            "[" * 2000 + "d",
            ("45292", "45444"),
            ("45292", "45444"),
            id = "oversized-format",
        ),
        pytest.param("", "cat", '0.0" [h]"', ("1.5", "12"), ("1.5", "12"), id = "quoted-duration"),
        pytest.param(
            "", "cat", '0.0" (h; est)"', ("1.5", "12"), ("1.5", "12"), id = "quoted-semicolon"
        ),
        pytest.param("", "cat", r'0.0\" "ID"', ("1.5", "12"), ("1.5", "12"), id = "escaped-quote"),
        pytest.param(
            "",
            "cat",
            r"\"[h]:mm\"",
            ("1.5", "2.25"),
            ("36:00:00", "54:00:00"),
            id = "escaped-duration",
        ),
        pytest.param(
            "", "val", "m/d/yyyy", ("45292", "45444"), ("45292", "45444"), id = "values-stay-raw"
        ),
        pytest.param("", "yVal", "[h]:mm", ("1.5", "2"), ("1.5", "2"), id = "scatter-y-stays-raw"),
    ],
)
def test_chart_formats_date_marked_numeric_categories(
    date_system, field, num_format, serials, expected
):
    scatter = field in ("xVal", "yVal")
    category, value = ("xVal", "yVal") if scatter else ("cat", "val")
    chart = "scatterChart" if scatter else "lineChart"
    # Scatter X uses a literal cache, the others a worksheet-backed one.
    open_, close = (
        ("<c:numLit>", "</c:numLit>")
        if scatter
        else ("<c:numRef><c:numCache>", "</c:numCache></c:numRef>")
    )
    codes, numbers, rows = [num_format, "General"], [serials, ("7", "8")], [expected, ("7", "8")]
    if field in ("val", "yVal"):
        codes, numbers, rows = codes[::-1], numbers[::-1], rows[::-1]

    def cache(code, items):
        points = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(items))
        return f"{open_}<c:formatCode>{code}</c:formatCode>{points}{close}"

    root = ET.fromstring(
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        f"{date_system}<c:chart><c:plotArea><c:{chart}><c:ser>"
        f"<c:{category}>{cache(codes[0], numbers[0])}</c:{category}>"
        f"<c:{value}>{cache(codes[1], numbers[1])}</c:{value}>"
        f"</c:ser></c:{chart}></c:plotArea></c:chart></c:chartSpace>"
    )
    assert office_formats._chart_lines(root) == [f"{a} | {b}" for a, b in zip(*rows)]


def test_bubble_sizes_stay_with_their_series_and_point_index():
    C = 'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
    pt = lambda i, v: f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>'
    series = lambda name, sizes: (
        f"<c:ser><c:tx><c:v>{name}</c:v></c:tx>"
        f"<c:xVal><c:numLit>{pt(0, 10)}{pt(1, 20)}</c:numLit></c:xVal>"
        f"<c:yVal><c:numLit>{pt(0, 6)}{pt(1, 8)}</c:numLit></c:yVal>"
        f"<c:bubbleSize>{sizes}</c:bubbleSize></c:ser>"
    )
    east = f"<c:numRef><c:numCache>{pt(1, 42)}</c:numCache></c:numRef>"
    west = f"<c:numLit>{pt(0, 0)}{pt(1, 17)}</c:numLit>"
    root = ET.fromstring(
        f"<c:bubbleChart {C}>{series('East', east)}{series('West', west)}</c:bubbleChart>"
    )
    assert office_formats._chart_lines(root) == [
        "East",
        "X | Y | Bubble size",
        "10 | 6",
        "20 | 8 | 42",
        "West",
        "X | Y | Bubble size",
        "10 | 6 | 0",
        "20 | 8 | 17",
    ]


def test_scatter_series_keep_their_own_x_values():
    C = 'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
    pt = lambda i, v: f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>'
    series = lambda name, xs, ys: (
        f"<c:ser><c:tx><c:strRef><c:strCache>{pt(0, name)}</c:strCache></c:strRef></c:tx>"
        f"<c:xVal><c:numRef><c:numCache>{pt(0, xs[0])}{pt(1, xs[1])}</c:numCache></c:numRef></c:xVal>"
        f"<c:yVal><c:numRef><c:numCache>{pt(0, ys[0])}{pt(1, ys[1])}</c:numCache></c:numRef></c:yVal></c:ser>"
    )
    root = ET.fromstring(
        f"<c:chartSpace {C}><c:chart><c:plotArea><c:scatterChart>"
        f"{series('A', (1, 2), (10, 20))}{series('B', (5, 6), (50, 60))}"
        "</c:scatterChart></c:plotArea></c:chart></c:chartSpace>"
    )
    assert office_formats._chart_lines(root) == ["A", "1 | 10", "2 | 20", "B", "5 | 50", "6 | 60"]


@pytest.mark.parametrize(
    "first, second, expected",
    [
        pytest.param(
            ("[ss]", (0, 1.25 / 86400)),
            ("[ss]", (0, 1.4 / 86400)),
            ["0:00:00 | 10", "0:00:01 | 11", "0:00:00 | 20", "0:00:01 | 21"],
            id = "distinct-x-same-label",
        ),
        pytest.param(
            ("m/d/yyyy", (45292, 45444)),
            ("General", (45292, 45444)),
            ["2024-01-01 | 10 | 20", "2024-06-01 | 11 | 21"],
            id = "same-x-other-format",
        ),
        pytest.param(
            ("General", (45292, 45444)),
            ("m/d/yyyy", (45292, 45444)),
            ["2024-01-01 | 10 | 20", "2024-06-01 | 11 | 21"],
            id = "same-x-formatted-second",
        ),
    ],
)
def test_scatter_series_group_on_stored_x_values_not_labels(first, second, expected):
    C = 'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
    pts = lambda vs: "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vs))
    series = lambda x, y: (
        f"<c:ser><c:xVal><c:numLit><c:formatCode>{x[0]}</c:formatCode>{pts(x[1])}</c:numLit></c:xVal>"
        f"<c:yVal><c:numLit>{pts((y, y + 1))}</c:numLit></c:yVal></c:ser>"
    )
    root = ET.fromstring(
        f"<c:chartSpace {C}><c:chart><c:plotArea><c:scatterChart>"
        f"{series(first, 10)}{series(second, 20)}"
        "</c:scatterChart></c:plotArea></c:chart></c:chartSpace>"
    )
    assert office_formats._chart_lines(root) == expected


def test_chart_keeps_every_level_of_multi_level_categories():
    C = 'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
    pts = lambda items: "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in items)
    root = ET.fromstring(
        f"<c:chartSpace {C}><c:chart><c:plotArea><c:barChart><c:ser>"
        "<c:cat><c:multiLvlStrRef><c:multiLvlStrCache>"
        f"<c:lvl>{pts(enumerate(['Q1', 'Q2', 'Q1', 'Q2']))}</c:lvl>"
        f"<c:lvl>{pts([(0, '2023'), (2, '2024')])}</c:lvl>"
        "</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>"
        f"<c:val><c:numRef><c:numCache>{pts(enumerate([10, 20, 30, 40]))}</c:numCache></c:numRef></c:val>"
        "</c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    assert office_formats._chart_lines(root) == [
        "2023 Q1 | 10",
        "Q2 | 20",
        "2024 Q1 | 30",
        "Q2 | 40",
    ]


def test_odp_reads_one_page_per_slide(tmp_path):
    pages = parsers.parse(str(build_odp(tmp_path / "slides.odp")))
    assert [(p.page_number, p.text) for p in pages] == [
        (1, "First slide\nNotes:\nzebramarker notes"),
        (2, "Second slide revenue"),
    ]


def test_epub_follows_the_spine_and_skips_navigation(tmp_path):
    text = _text(build_epub(tmp_path / "book.epub"))
    assert "navmarker" not in text
    assert text.index("Revenue increased") < text.index("Zebramarker ends the book")


@pytest.mark.parametrize("extension", [".xhtml", ".epub"])
def test_print_page_markers_stay_out_of_document_text(tmp_path, extension):
    chapter = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<body><p>The quick <span epub:type="pagebreak">12</span>brown fox.</p>'
        '<p>inter<span role="doc-pagebreak">13</span>rupted</p></body></html>'
    )
    path = tmp_path / ("chapter" + extension)
    if extension == ".epub":
        with zipfile.ZipFile(build_epub(tmp_path / "original.epub")) as book:
            members = {name: book.read(name) for name in book.namelist()}
        members["OEBPS/text/c2.xhtml"] = chapter
        _zip(path, members)
    else:
        path.write_text(chapter, encoding = "utf-8")
    assert "The quick brown fox.\ninterrupted" in _text(path)


def test_epub_uses_the_html_fallback_for_unsupported_spine_items(tmp_path):
    with zipfile.ZipFile(build_epub(tmp_path / "plain.epub")) as z:
        members = {name: z.read(name) for name in z.namelist()}
    opf = members["OEBPS/content.opf"]
    chapter = b'<itemref idref="c1"/>'
    # The chapter twice under two ids, so the reference shares no fallback resolution.
    reference = opf.replace(chapter, chapter + b'<itemref idref="c1b"/>').replace(
        b"</manifest>",
        b'<item id="c1b" href="text/Chapter%201.xhtml" media-type="application/xhtml+xml"/></manifest>',
    )
    # scan and diagram (already resolved through scan) both reach c1; loop never does.
    fallback = opf.replace(
        b"</manifest>",
        b'<item id="scan" href="scan.gif" media-type="image/gif" fallback="diagram"/>'
        b'<item id="diagram" href="diagram.svg" media-type="image/svg+xml" fallback="c1"/>'
        b'<item id="loop" href="loop.gif" media-type="image/gif" fallback="loop"/>'
        b"</manifest>",
    ).replace(chapter, b'<itemref idref="loop"/><itemref idref="scan"/><itemref idref="diagram"/>')
    members["OEBPS/scan.gif"] = bytes.fromhex(
        "47494638396101000100800000ffffff00000021f90401000000002c00000000010001000002024401003b"
    )
    members["OEBPS/diagram.svg"] = (
        b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><rect width="1" height="1"/></svg>'
    )
    book = _zip(tmp_path / "fallback.epub", {**members, "OEBPS/content.opf": fallback})

    assert _text(book) == _text(
        _zip(tmp_path / "reference.epub", {**members, "OEBPS/content.opf": reference})
    )


def test_epub_package_path_is_a_url(tmp_path):
    with zipfile.ZipFile(build_epub(tmp_path / "plain.epub")) as z:
        members = {name: z.read(name) for name in z.namelist()}
    members["OEBPS/My Book.opf"] = members.pop("OEBPS/content.opf")
    members["META-INF/container.xml"] = members["META-INF/container.xml"].replace(
        b"OEBPS/content.opf", b"OEBPS/My%20Book.opf"
    )
    book = tmp_path / "book.epub"
    with zipfile.ZipFile(book, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    assert "Zebramarker ends the book" in _text(book)


@pytest.mark.parametrize(
    "uri, protected", [("OEBPS/text/Chapter%201.xhtml", True), ("OEBPS/fonts/a.otf", False)]
)
def test_epub_with_encrypted_chapters_is_refused(tmp_path, uri, protected):
    book = build_epub(tmp_path / "book.epub")
    with zipfile.ZipFile(book, "a") as z:
        z.writestr(
            "META-INF/encryption.xml",
            '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
            'xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>'
            f'<enc:CipherData><enc:CipherReference URI="{uri}"/></enc:CipherData>'
            "</enc:EncryptedData></encryption>",
        )
    if protected:
        with pytest.raises(ValueError, match = "DRM protected"):
            parsers.parse(str(book))
    else:  # obfuscated fonts are listed too, and never block reading
        assert "Zebramarker" in _text(book)


def test_eml_decodes_headers_and_body(tmp_path):
    text = _text(build_eml(tmp_path / "mail.eml"))
    assert "Subject: Q1 numbers résumé" in text
    assert "From: Ann <ann@example.com>" in text
    assert "Attachments: data.csv" in text
    assert "Zebramarker in the body." in text
    assert "html copy" not in text


@pytest.mark.parametrize("extension", [".docx", ".docm", ".dotx", ".dotm"])
def test_word_macro_and_template_files_read_like_docx(tmp_path, extension):
    text = _text(build_word(tmp_path / f"report{extension}"))
    assert "Quarterly report" in text and "Zebramarker" in text


def test_word_extension_on_another_package_is_refused(tmp_path):
    workbook = build_word(tmp_path / "report.docx").read_bytes()
    with zipfile.ZipFile(io.BytesIO(workbook)) as source:
        types = source.read("[Content_Types].xml").replace(
            _WORD_TYPES[".docx"].encode(),
            b"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        )
        with zipfile.ZipFile(tmp_path / "sheet.docm", "w") as target:
            for info in source.infolist():
                target.writestr(
                    info, types if info.filename == "[Content_Types].xml" else source.read(info)
                )
    with pytest.raises(ValueError, match = "not a Word file"):
        parsers.parse(str(tmp_path / "sheet.docm"))


def test_mhtml_reads_the_page_and_skips_resources(tmp_path):
    text = _text(build_mhtml(tmp_path / "page.mhtml"))
    assert "Zebramarker on the page." in text
    assert "PNG" not in text


def test_mhtml_saved_by_chrome_keeps_non_ascii_text(tmp_path):
    path = tmp_path / "page.mhtml"
    path.write_bytes(
        b"From: <Saved by Blink>\r\n"
        b"Subject: Cafe\r\n"
        b"MIME-Version: 1.0\r\n"
        b'Content-Type: multipart/related;\r\n\ttype="text/html";\r\n\tboundary="----MultipartBoundary--x----"\r\n'
        b"\r\n------MultipartBoundary--x----\r\n"
        b"Content-Type: text/html\r\n"
        b"Content-ID: <frame-1@mhtml.blink>\r\n"
        b"Content-Transfer-Encoding: quoted-printable\r\n\r\n"
        b"<html><body><p>Caf=C3=A9 =E6=9D=B1=E4=BA=AC =E2=80=9Cquoted=E2=80=9D</p></body></html>\r\n"
        b"------MultipartBoundary--x------\r\n"
    )
    assert "Café 東京 “quoted”" in _text(path)


@pytest.mark.parametrize(
    "content_type, body, expected",
    [
        (b"text/plain", "Café 東京".encode(), "Café 東京"),
        (b"text/plain", "Café résumé naïve".encode("cp1252"), "Café résumé naïve"),
        (b"text/plain; charset=x-bogus", "Café 東京".encode(), "Café 東京"),
        (b"text/html; charset=x-bogus", "<p>Café 東京</p>".encode(), "Café 東京"),
    ],
)
def test_eml_without_a_usable_charset_sniffs_the_bytes(tmp_path, content_type, body, expected):
    path = tmp_path / "mail.eml"
    path.write_bytes(
        b"Subject: Hi\r\nMIME-Version: 1.0\r\nContent-Type: "
        + content_type
        + b"\r\nContent-Transfer-Encoding: 8bit\r\n\r\n"
        + body
        + b"\r\n"
    )
    assert expected in _text(path)


def test_xhtml_reads_visible_text(tmp_path):
    text = _text(build_xhtml(tmp_path / "page.xhtml"))
    assert "Zebramarker résumé" in text and "p{}" not in text


def test_rtf_keeps_text_and_drops_control_groups(tmp_path):
    assert _text(build_rtf(tmp_path / "memo.rtf")) == (
        "Quarterly report\nCafé € revenue increased\nlink text\nZebramarker | 1200"
    )


def test_doc_reads_compressed_and_unicode_pieces_and_note_stories(tmp_path):
    assert _text(build_doc(tmp_path / "memo.doc")) == (
        "Quarterly report\nCafé 東京 link Zebramarker | 1200\n\nBoxed text"
        "\n\nFootnotes:\nFootnote detail\n\nEndnotes:\nEndnote source"
    )


def test_doc_repairs_a_surrogate_pair_split_across_pieces(tmp_path):
    word = bytearray(0x1800)
    struct.pack_into("<HH", word, 0, 0xA5EC, 0xC1)
    struct.pack_into("<H", word, 0x0A, 0x0200)
    struct.pack_into("<H", word, 32, 14)  # csw
    struct.pack_into("<H", word, 62, 22)  # cslw
    struct.pack_into("<i", word, 64 + 3 * 4, 4)  # ccpText
    struct.pack_into("<H", word, 152, 93)  # cbRgFcLcb
    word[0x1400:0x1404] = "A\ud83d".encode("utf-16-le", "surrogatepass")
    word[0x1410:0x1414] = "\ude00B".encode("utf-16-le", "surrogatepass")
    cps = [0, 2, 4]
    pcds = [0x1400, 0x1410]
    plc = struct.pack("<3I", *cps) + b"".join(struct.pack("<HIH", 0, fc, 0) for fc in pcds)
    clx = b"\x02" + struct.pack("<I", len(plc)) + plc
    struct.pack_into("<II", word, 154 + 33 * 8, 0, len(clx))  # fcClx, lcbClx
    path = tmp_path / "split.doc"
    path.write_bytes(compound_file({("WordDocument",): bytes(word), ("1Table",): clx}))
    assert _text(path) == "A\U0001f600B"


def test_doc_leaves_one_replacement_char_when_a_piece_ends_mid_character(tmp_path):
    word = bytearray(0x1800)
    struct.pack_into("<HH", word, 0, 0xA5EC, 0xC1)
    struct.pack_into("<H", word, 0x0A, 0x0200)
    struct.pack_into("<H", word, 32, 14)  # csw
    struct.pack_into("<H", word, 62, 22)  # cslw
    struct.pack_into("<i", word, 64 + 3 * 4, 2)  # ccpText
    struct.pack_into("<H", word, 152, 93)  # cbRgFcLcb
    word[0x17FD:0x1800] = b"A\x00B"
    cps = [0, 2]
    pcds = [0x17FD]
    plc = struct.pack("<2I", *cps) + b"".join(struct.pack("<HIH", 0, fc, 0) for fc in pcds)
    clx = b"\x02" + struct.pack("<I", len(plc)) + plc
    struct.pack_into("<II", word, 154 + 33 * 8, 0, len(clx))  # fcClx, lcbClx
    path = tmp_path / "clipped.doc"
    path.write_bytes(compound_file({("WordDocument",): bytes(word), ("1Table",): clx}))
    assert _text(path) == "A\ufffd"


def test_xls_reads_errors_and_continued_formula_strings(tmp_path):
    long_text = "A" * 8000 + "Ж" * 300
    string = struct.pack("<HB", len(long_text), 0) + b"A" * 8000
    sheet = (
        _record(0x0809, b"\0" * 16)
        + _record(0x0205, struct.pack("<HHHBB", 0, 0, 0, 0x07, 1))  # BOOLERR #DIV/0!
        + _record(0x0006, struct.pack("<HHH", 0, 1, 0) + b"\x02\0\x2a\0\0\0\xff\xff" + b"\0" * 6)
        + _record(0x0006, struct.pack("<HHH", 1, 0, 0) + b"\0" * 6 + b"\xff\xff" + b"\0" * 6)
        + _record(0x0207, string)
        + _record(0x003C, b"\x01" + "Ж".encode("utf-16-le") * 300)
        + _record(0x000A, b"")
    )
    globals_ = (
        _record(0x0809, b"\0" * 16)
        + _record(0x0085, b"\0" * 4 + b"\0\0" + struct.pack("<B", 1) + b"\0S")
        + _record(0x000A, b"")
    )
    stream = bytearray(globals_ + sheet)
    struct.pack_into("<I", stream, 4 + 16 + 4, len(globals_))
    path = tmp_path / "errors.xls"
    path.write_bytes(compound_file({("Workbook",): bytes(stream)}))
    assert _text(path) == f"Sheet: S\n#DIV/0! | #N/A\n{long_text}"


def test_xls_reads_continued_strings_numbers_formulas_and_dates(tmp_path):
    assert _text(build_xls(tmp_path / "book.xls")) == (
        "Sheet: Revenue\nRegion | 1200.5\nZebramarker€ | -7\n3 | 4\nformula text | TRUE"
        "\n2026-03-31 | 2026-04-01"
    )


def test_xls_shows_long_whole_numbers_as_digits(tmp_path):
    path = build_xls(tmp_path / "book.xls")
    data = path.read_bytes()
    path.write_bytes(
        data.replace(struct.pack("<d", 1200.5), struct.pack("<d", 1234567890123456789.0))
    )
    assert "Region | 1234567890123456800\n" in _text(path)


def _xls_continued_cell(
    path,
    fragments,
    *,
    formula = False,
):
    count = sum(len(raw) // (2 if wide else 1) for wide, raw in fragments)
    first = struct.pack("<HB", count, fragments[0][0]) + fragments[0][1]
    continued = b"".join(_record(0x003C, bytes([wide]) + raw) for wide, raw in fragments[1:])
    bof = _record(0x0809, struct.pack("<HH", 0x0600, 0x0005) + b"\0" * 12)
    boundsheet = _record(0x0085, b"\0" * 6 + b"\x04\0Text")
    strings = b"" if formula else _record(0x00FC, struct.pack("<II", 1, 1) + first) + continued
    globals_ = bof + boundsheet + strings + _record(0x000A, b"")
    if formula:
        reference = b"\x44" + struct.pack("<HH", 1, 0)
        cell = _record(
            0x0006,
            struct.pack("<HHH", 0, 0, 0)
            + b"\0" * 6
            + b"\xff\xff"
            + b"\0" * 6
            + struct.pack("<H", len(reference))
            + reference,
        )
        cell += _record(0x0207, first) + continued
    else:
        cell = _record(0x00FD, struct.pack("<HHHI", 0, 0, 0, 0))
    sheet = _record(0x0809, struct.pack("<HH", 0x0600, 0x0010) + b"\0" * 12)
    stream = bytearray(globals_ + sheet + cell + _record(0x000A, b""))
    struct.pack_into("<I", stream, len(bof) + 4, len(globals_))
    path.write_bytes(compound_file({("Workbook",): bytes(stream)}))
    return path


@pytest.mark.parametrize("formula", [False, True], ids = ["shared", "formula"])
@pytest.mark.parametrize(
    "fragments, expected",
    [
        ([(1, b"A\0=\xd8"), (1, b"\0\xdeB\0")], "A\U0001f600B"),
        ([(1, b"A\0\x42\xd8"), (1, b"\xb7\xdf\xce\x91")], "A\U00020bb7\u91ce"),
        (
            [(0, b"Before "), (1, b"=\xd8"), (1, b"\0\xde"), (0, b" caf\xe9")],
            "Before \U0001f600 caf\u00e9",
        ),
        ([(0, b"A"), (1, "\u6771\u4eac".encode("utf-16-le")), (0, b"B")], "A\u6771\u4eacB"),
        ([(0, b"A"), (1, b"=\xd8")], "A\ufffd"),
        ([(1, b"\0\xde"), (0, b"B")], "\ufffdB"),
    ],
    ids = ["emoji", "cjk", "width-switch", "bmp", "trailing-high", "leading-low"],
)
def test_xls_preserves_unicode_across_continuations(tmp_path, formula, fragments, expected):
    path = _xls_continued_cell(tmp_path / "unicode.xls", fragments, formula = formula)
    assert _text(path) == f"Sheet: Text\n{expected}"


@pytest.mark.parametrize("formula", [False, True], ids = ["shared", "formula"])
def test_xls_preserves_surrogates_at_the_full_record_boundary(tmp_path, formula):
    prefix = 4109 if formula else 4105
    text = "A" * prefix + "\U0001f600tail"
    raw = text.encode("utf-16-le")
    split = (prefix + 1) * 2
    path = _xls_continued_cell(
        tmp_path / "long.xls", [(1, raw[:split]), (1, raw[split:])], formula = formula
    )
    assert _text(path) == f"Sheet: Text\n{text}"


def test_xls_does_not_pair_surrogates_from_separate_strings():
    data = struct.pack("<HB", 2, 1) + b"A\0=\xd8"
    data += struct.pack("<HB", 1, 1) + b"\0\xde"
    first, seg, pos = office_formats._xls_string([data], 0, 0)
    second, seg, pos = office_formats._xls_string([data], seg, pos)
    assert (first, second, seg, pos) == ("A\ufffd", "\ufffd", 0, len(data))


def test_xls_string_metadata_can_continue_without_a_width_flag():
    first = struct.pack("<HBH", 1, 0x09, 1) + b"A\0"
    second = struct.pack("<HH", 0, 0) + struct.pack("<HB", 1, 0) + b"B"
    text, seg, pos = office_formats._xls_string([first, second], 0, 0)
    following, seg, pos = office_formats._xls_string([first, second], seg, pos)
    assert (text, following, seg, pos) == ("A", "B", 1, len(second))


def test_xls_string_realigns_after_a_record_ends_mid_character():
    first = struct.pack("<HB", 4, 1) + b"A\0B"
    second = b"\x01" + "CD".encode("utf-16-le")
    text, seg, pos = office_formats._xls_string([first, second], 0, 0)
    assert (text, seg, pos) == ("A\ufffdCD", 1, len(second))


@pytest.mark.parametrize("formula", [False, True], ids = ["shared", "formula"])
def test_continued_xls_uploads_preserve_searchable_names(
    rag_home, stub_embeddings, tmp_path, formula
):
    if not rag_db.rag_available():
        pytest.skip("sqlite-vec unavailable here")
    name = "\U00020bb7\u91ce"
    fragments = [(1, "Person ".encode("utf-16-le") + b"\x42\xd8"), (1, b"\xb7\xdf\xce\x91")]
    source = _xls_continued_cell(tmp_path / "names.xls", fragments, formula = formula)
    stored, filename, _hash = _save_upload(
        UploadFile(file = io.BytesIO(source.read_bytes()), filename = source.name)
    )
    scope = store.thread_scope("unicode-office")
    doc_id, job = ingestion.start_ingestion(
        scope, None, "unicode-office", filename, stored, background = False
    )
    assert ingestion.get_job_status(job)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id)["status"] == "completed"
        assert store.search_lexical(conn, scope, name, 5)
    finally:
        conn.close()


def test_xls_refuses_a_workbook_past_the_cell_ceiling(tmp_path, monkeypatch):
    monkeypatch.setattr(office_formats, "_MAX_XML_ELEMENTS", 3)
    with pytest.raises(ValueError, match = "too many cells"):
        parsers.parse(str(build_xls(tmp_path / "book.xls")))


def test_xls_refuses_wide_rows_of_empty_cells(tmp_path, monkeypatch):
    source = str(build_xls(tmp_path / "book.xls"))
    monkeypatch.setattr(office_formats, "_MAX_REPEATED_CHARS", 3)
    with pytest.raises(ValueError, match = "too many empty cells"):
        parsers.parse(source)


# A .msg looks up properties per attachment; rebuilding the root map each time was quadratic.
def test_compound_file_walks_each_storage_once(tmp_path):
    reader = cfb.CompoundFile(build_msg(tmp_path / "mail.msg").read_bytes())
    first = reader._children(0)
    assert reader._children(0) is first
    assert reader.exists(*next(iter(first)).split("/"))


def test_xls_reads_excel_95_byte_strings(tmp_path):
    def text(value, size):
        raw = value.encode("cp1251")
        return struct.pack("<B" if size == 1 else "<H", len(raw)) + raw

    bof = _record(0x0809, struct.pack("<HH", 0x0500, 0x0005) + b"\0" * 4)
    globals_ = lambda offset: (
        bof
        + _record(0x0042, struct.pack("<H", 1251))  # CODEPAGE
        + _record(0x0085, struct.pack("<IBB", offset, 0, 0) + text("Выручка", 1))
        + _record(0x000A, b"")
    )
    sheet = (
        bof
        + _record(0x0204, struct.pack("<HHH", 0, 0, 0) + text("Zebramarker", 2))
        + _record(0x0204, struct.pack("<HHH", 0, 1, 0) + text("Привет", 2))
        + _record(0x0006, struct.pack("<HHH", 1, 0, 0) + b"\0" * 6 + b"\xff\xff" + b"\0" * 6)
        + _record(0x0207, text("formula text", 2))
        + _record(0x000A, b"")
    )
    path = tmp_path / "excel95.xls"
    path.write_bytes(compound_file({("Book",): globals_(len(globals_(0))) + sheet}))
    assert _text(path) == "Sheet: Выручка\nZebramarker | Привет\nformula text"


def test_ppt_reads_slide_text_and_skips_masters(tmp_path):
    pages = parsers.parse(str(build_ppt(tmp_path / "deck.ppt")))
    assert [(p.page_number, p.text) for p in pages] == [
        (1, "Quarterly review\nRevenue up"),
        (2, "Zebramarker slide"),
    ]


@pytest.mark.parametrize("broken_link", [False, True])
def test_ppt_reads_the_latest_save_with_text_boxes_and_notes(tmp_path, broken_link):
    pages = parsers.parse(str(build_saved_ppt(tmp_path / "saved.ppt", broken_link = broken_link)))
    assert [(p.page_number, p.text) for p in pages] == [
        (1, "Title from list\nText box zebramarker\nNotes:\nSpeaker notes")
    ]


def test_ppt_falls_back_to_slide_drawings(tmp_path):
    pages = parsers.parse(str(build_ppt(tmp_path / "deck.ppt", from_slides = True)))
    assert [p.text for p in pages] == ["Drawn slide", "Zebramarker drawn"]


def test_msg_reads_headers_body_and_attachment_names(tmp_path):
    assert _text(build_msg(tmp_path / "mail.msg")) == (
        "From: Ann <ann@example.com>\nTo: Bob\nDate: 2026-10-06 10:00 UTC\nSubject: Q1 numbers\n"
        "Attachments: data.csv\n\nRevenue increased.\nZebramarker in the body."
    )


def test_msg_uses_the_smtp_address_for_exchange_senders(tmp_path):
    utf16 = lambda text: text.encode("utf-16-le")
    path = tmp_path / "exchange.msg"
    path.write_bytes(
        compound_file(
            {
                ("__substg1.0_0C1A001F",): utf16("Ann"),
                ("__substg1.0_0C1F001F",): utf16("/O=EXAMPLE/OU=EXCHANGE/CN=RECIPIENTS/CN=ANN"),
                ("__substg1.0_5D01001F",): utf16("ann@example.com"),
                ("__substg1.0_1000001F",): utf16("Body zebramarker"),
            }
        )
    )
    assert _text(path) == "From: Ann <ann@example.com>\n\nBody zebramarker"


@pytest.mark.parametrize("plain", [None, "\r\n \r\n"])
def test_msg_reads_a_string_html_body(tmp_path, plain):
    path = tmp_path / "html.msg"
    html = '<html><head><meta charset="windows-1252"></head><body><p>Café zebramarker</p></body></html>'
    streams = {("__substg1.0_1013001F",): html.encode("utf-16-le")}
    if plain is not None:  # a blank plain body must not hide the HTML one
        streams[("__substg1.0_1000001F",)] = plain.encode("utf-16-le")
    path.write_bytes(compound_file(streams))
    assert _text(path).strip() == "Café zebramarker"


def test_pptx_lists_keep_their_numbers_and_letters(tmp_path):
    def p(
        text,
        bullet = "",
        level = 0,
    ):
        run = f"<a:r><a:t>{text}</a:t></a:r>" if text else ""
        return f'<a:p><a:pPr lvl="{level}">{bullet}</a:pPr>{run}</a:p>'

    def auto(kind = "arabicPeriod", start = None):
        return f'<a:buAutoNum type="{kind}"' + (f' startAt="{start}"/>' if start else "/>")

    box = lambda *paragraphs: f"<p:sp><p:txBody>{''.join(paragraphs)}</p:txBody></p:sp>"
    cell = lambda *paragraphs: f"<a:tc><a:txBody>{''.join(paragraphs)}</a:txBody></a:tc>"
    dash = '<a:buChar char="-"/>'
    slide = (
        box(p("Goals"), p("five", auto(start = 5)), p("six", auto(start = 5)))
        + box(p("yes", auto("alphaUcParenR")), p("no", auto("alphaUcParenR")))
        + box(
            p("one", auto()),
            p("deeper", dash, 1),
            p("inner", auto("alphaLcPeriod"), 1),
            p(""),
            p("two", auto()),
            p("inner again", auto("alphaLcPeriod"), 1),
            p("a plain line"),
            p("one again", auto()),
        )
        + box(
            *(p(text, auto("romanLcParenBoth")) for text in ("x", "y")), p("z", auto("arabicPlain"))
        )
        + "<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr>"
        + cell(p("first", auto()), p("second", auto()))
        + cell(p("other", auto()))
        + "</a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    with zipfile.ZipFile(build_pptx(tmp_path / "plain.pptx")) as z:
        members = {name: z.read(name) for name in z.namelist()}
    members["ppt/slides/slide1.xml"] = (
        f"<p:sld {P}><p:cSld><p:spTree>{slide}</p:spTree></p:cSld></p:sld>"
    )
    notes = box(p("say", auto("arabicParenR", 3)), p("then", auto("arabicParenR", 3)))
    members["ppt/notesSlides/notesSlide1.xml"] = (
        f"<p:notes {P}><p:cSld><p:spTree>{notes}</p:spTree></p:cSld></p:notes>"
    )
    assert _text(_zip(tmp_path / "lists.pptx", members)).split("\n") == [
        "Goals",
        "5. five",
        "6. six",
        "A) yes",
        "B) no",
        "1. one",
        "deeper",
        "a. inner",
        "2. two",
        "a. inner again",
        "a plain line",
        "1. one again",
        "(i) x",
        "(ii) y",
        "1 z",
        "1. first 2. second | 1. other",
        "Notes:",
        "3) say",
        "4) then",
    ]


def test_pptx_reads_smartart_labels(tmp_path):
    members = {}
    with zipfile.ZipFile(build_pptx(tmp_path / "plain.pptx")) as z:
        members = {name: z.read(name) for name in z.namelist()}
    dgm = 'xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram"'
    members["ppt/slides/slide1.xml"] = members["ppt/slides/slide1.xml"].replace(
        b"</p:spTree>",
        f'<p:graphicFrame><a:graphic><a:graphicData><dgm:relIds {dgm} r:dm="rId2"/>'
        "</a:graphicData></a:graphic></p:graphicFrame></p:spTree>".encode(),
    )
    members["ppt/slides/_rels/slide1.xml.rels"] = members[
        "ppt/slides/_rels/slide1.xml.rels"
    ].replace(
        b"</Relationships>",
        b'<Relationship Id="rId2" Target="../diagrams/data1.xml"/></Relationships>',
    )
    members["ppt/diagrams/data1.xml"] = (
        f"<dgm:dataModel {dgm} {P}><dgm:ptLst>"
        "<dgm:pt><dgm:t><a:p><a:r><a:t>Plan</a:t></a:r></a:p></dgm:t></dgm:pt>"
        "<dgm:pt><dgm:t><a:p><a:r><a:t>Ship zebramarker</a:t></a:r></a:p></dgm:t></dgm:pt>"
        "</dgm:ptLst></dgm:dataModel>"
    )
    text = _text(_zip(tmp_path / "smartart.pptx", members))
    assert "Revenue increased\nPlan\nShip zebramarker\nNotes:" in text


def test_xlsx_refuses_one_shared_string_filling_every_cell(tmp_path):
    cells = "".join(f'<c r="{chr(65 + i)}1" t="s"><v>0</v></c>' for i in range(26))
    rows = "".join(
        f'<row r="{n}">{cells.replace("1" + chr(34), str(n) + chr(34))}</row>' for n in range(1, 60)
    )
    path = _zip(
        tmp_path / "bomb.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {REL}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/sharedStrings.xml": f"<sst {S}><si><t>{'x' * 25_000}</t></si></sst>",
            "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData>{rows}</sheetData></worksheet>",
        },
    )
    with pytest.raises(ValueError, match = "repeats too much content"):
        parsers.parse(str(path))


def test_eml_reads_every_inline_part(tmp_path):
    message = EmailMessage()
    message["Subject"] = "Two parts"
    message.set_content("first part")
    message.make_mixed()
    inline = EmailMessage()
    inline.set_content("second zebramarker")
    inline["Content-Disposition"] = "inline"
    message.attach(inline)
    message.add_attachment(b"x,y\n", maintype = "text", subtype = "csv", filename = "data.csv")
    path = tmp_path / "mixed.eml"
    path.write_bytes(bytes(message))
    text = _text(path)
    assert text.endswith("first part\n\nsecond zebramarker")
    assert "x,y" not in text


def test_eml_falls_back_to_html_when_plain_is_empty(tmp_path):
    message = EmailMessage()
    message["Subject"] = "HTML only"
    message.set_content("   \n")
    message.add_alternative("<p>zebramarker in html</p>", subtype = "html")
    path = tmp_path / "html.eml"
    path.write_bytes(bytes(message))
    assert _text(path).endswith("zebramarker in html")


def test_msg_decodes_ansi_properties_and_compressed_rtf_body(tmp_path):
    assert _text(build_ansi_msg(tmp_path / "ansi.msg")) == (
        "From: Иван\nSubject: Привет\n\nZebramarker in the RTF body\nrepeat repeat repeat"
    )


def _strict(source, target):
    """Rewrite a Transitional OOXML package with the Strict namespaces."""
    pairs = [
        (
            b"http://schemas.openxmlformats.org/spreadsheetml/2006/main",
            b"http://purl.oclc.org/ooxml/spreadsheetml/main",
        ),
        (
            b"http://schemas.openxmlformats.org/presentationml/2006/main",
            b"http://purl.oclc.org/ooxml/presentationml/main",
        ),
        (
            b"http://schemas.openxmlformats.org/drawingml/2006/main",
            b"http://purl.oclc.org/ooxml/drawingml/main",
        ),
        (
            b"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
            b"http://purl.oclc.org/ooxml/officeDocument/relationships",
        ),
        (
            b"http://schemas.openxmlformats.org/officeDocument/2006/math",
            b"http://purl.oclc.org/ooxml/officeDocument/math",
        ),
    ]
    with zipfile.ZipFile(source) as z:
        members = {name: z.read(name) for name in z.namelist()}
    for name, data in members.items():
        for old, new in pairs:
            data = data.replace(old, new)
        members[name] = data
    return _zip(target, members)


@pytest.mark.parametrize("builder, extension", [(build_xlsx, ".xlsx"), (build_pptx, ".pptx")])
def test_strict_ooxml_reads_like_transitional(tmp_path, builder, extension):
    transitional = builder(tmp_path / f"transitional{extension}")
    strict = _strict(transitional, tmp_path / f"strict{extension}")
    with zipfile.ZipFile(strict) as z:
        assert all(b"2006/main" not in z.read(name) for name in z.namelist())
    assert _text(strict) == _text(transitional) != ""


@pytest.mark.parametrize("strict", [False, True])
def test_namespace_urls_are_preserved_in_spreadsheet_text(tmp_path, strict):
    value = (
        "http://purl.oclc.org/ooxml/spreadsheetml/main "
        "http://purl.oclc.org/ooxml/presentationml/main "
        "http://purl.oclc.org/ooxml/drawingml/main "
        "http://purl.oclc.org/ooxml/drawingml/chart "
        "http://purl.oclc.org/ooxml/drawingml/diagram "
        'xmlns:r="http://purl.oclc.org/ooxml/officeDocument/relationships"'
    )
    source = _xlsx_strings(tmp_path / "urls.xlsx", f"<t>{escape(value)}</t>", escape(value))
    if strict:
        source = _strict(source, tmp_path / "strict-urls.xlsx")
    assert office_formats.xlsx(str(source)) == [
        (f"Sheet: Text\n{value} | {value} | {value} | 42 | #VALUE!", None)
    ]


def test_namespace_url_in_an_odt_paragraph_is_not_rewritten(tmp_path):
    value = "http://purl.oclc.org/ooxml/spreadsheetml/main"
    source = _odf(
        tmp_path / "namespace.odt", f"<office:text><text:p>{value}</text:p></office:text>"
    )
    assert _text(source) == value


def _utf16_xml_package(source, target, codec):
    import codecs

    bom = codecs.BOM_UTF16_LE if codec == "utf-16-le" else codecs.BOM_UTF16_BE
    with zipfile.ZipFile(source) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    for name, data in members.items():
        if name.endswith((".xml", ".rels")):
            xml = ET.tostring(ET.fromstring(data), encoding = "unicode")
            members[name] = bom + ('<?xml version="1.0" encoding="utf-16"?>' + xml).encode(codec)
    return _zip(target, members)


@pytest.mark.parametrize("builder, extension", [(build_xlsx, ".xlsx"), (build_pptx, ".pptx")])
@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("strict", [False, True])
def test_ooxml_namespace_handling_is_independent_of_xml_encoding(
    tmp_path, builder, extension, codec, strict
):
    source = builder(tmp_path / f"source{extension}")
    expected = _text(source)
    if strict:
        source = _strict(source, tmp_path / f"strict{extension}")
    wide = _utf16_xml_package(source, tmp_path / f"wide{extension}", codec)
    assert _text(wide) == expected != ""


def test_strict_namespace_declaration_can_use_an_xml_character_reference(tmp_path):
    source = _strict(build_xlsx(tmp_path / "plain.xlsx"), tmp_path / "strict.xlsx")
    with zipfile.ZipFile(source) as archive:
        members = {
            name: archive.read(name).replace(b"spreadsheetml/main", b"spreadsheetml/m&#x61;in")
            for name in archive.namelist()
        }
    escaped = _zip(tmp_path / "escaped.xlsx", members)
    assert _text(escaped) == _text(source) != ""


@pytest.mark.parametrize("codec", ["utf-8", "utf-16-le"])
def test_strict_xml_names_survive_incremental_parser_feeds(tmp_path, codec):
    value = "zebramarker " + "x" * (1 << 20) + " end"
    source = _xlsx_strings(tmp_path / "large.xlsx", f"<t>{value}</t>", value)
    source = _strict(source, tmp_path / "strict-large.xlsx")
    if codec != "utf-8":
        source = _utf16_xml_package(source, tmp_path / "wide-large.xlsx", codec)
    sections = office_formats.xlsx(str(source))
    assert len(sections) == 1
    assert sections[0] == (f"Sheet: Text\n{value} | {value} | {value} | 42 | #VALUE!", None)


def test_utf16_strict_workbook_is_searchable_after_upload(rag_home, stub_embeddings, tmp_path):
    if not rag_db.rag_available():
        pytest.skip("sqlite-vec unavailable here")
    source = _strict(build_xlsx(tmp_path / "plain.xlsx"), tmp_path / "strict.xlsx")
    source = _utf16_xml_package(source, tmp_path / "upload.xlsx", "utf-16-be")
    stored, filename, _ = _save_upload(
        UploadFile(file = io.BytesIO(source.read_bytes()), filename = source.name)
    )
    scope = store.thread_scope("strict-namespace")
    _, job = ingestion.start_ingestion(
        scope, None, "strict-namespace", filename, stored, background = False
    )
    assert ingestion.get_job_status(job)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        assert store.search_lexical(conn, scope, "zebramarker", 5)
    finally:
        conn.close()


def test_odt_drops_only_the_sections_and_paragraphs_that_are_hidden(tmp_path):
    # As LibreOffice saves them: is-hidden is written only while the condition hides the content.
    condition = 'text:condition="ooow:draft==1"'
    path = _odf(
        tmp_path / "policy.odt",
        '<office:text><text:section text:display="none"><text:p>Old limit</text:p></text:section>'
        f'<text:section text:display="condition" {condition} text:is-hidden="true">'
        "<text:p>Draft limit</text:p></text:section>"
        f'<text:section text:display="condition" {condition}><text:p>Limit: $120</text:p></text:section>'
        f'<text:p><text:hidden-paragraph {condition} text:is-hidden="true"/>Internal</text:p>'
        f"<text:p><text:hidden-paragraph {condition}/>Travel</text:p>"
        f'<text:p><text:hidden-paragraph {condition} text:is-hidden="true"/>'
        f"<text:hidden-paragraph {condition}/>Meals</text:p></office:text>",
    )
    assert _text(path) == "Limit: $120\nTravel\nMeals"


@pytest.mark.parametrize(
    "nested, expected",
    [
        (
            "<text:note><text:note-citation>1</text:note-citation>"
            "<text:note-body>{hidden}</text:note-body></text:note>",
            "Total is 500 due",
        ),
        (
            "<text:note><text:note-citation>1</text:note-citation>"
            "<text:note-body>{hidden}<text:p>net</text:p></text:note-body></text:note>",
            "Total is 500 [net] due",
        ),
        ("<draw:frame><draw:text-box>{hidden}</draw:text-box></draw:frame>", "Total is 500 due"),
        (
            '<draw:frame><draw:text-box><text:section text:display="none"><text:p>draft</text:p>'
            "</text:section></draw:text-box></draw:frame>",
            "Total is 500 due",
        ),
        ("<text:span>{field}</text:span>", ""),
    ],
    ids = ["footnote", "footnote-part", "text-frame", "section-in-frame", "own-field-in-span"],
)
def test_odt_nested_hidden_content_does_not_hide_the_paragraph_around_it(
    tmp_path, nested, expected
):
    field = '<text:hidden-paragraph text:condition="ooow:draft==1" text:is-hidden="true"/>'
    nested = nested.format(field = field, hidden = f"<text:p>{field}draft</text:p>")
    path = _odf(
        tmp_path / "nested.odt",
        f"<office:text><text:p>Total is 500{nested} due</text:p></office:text>",
    )
    assert _text(path) == expected


def test_odt_reads_hidden_text_fields_only_while_they_are_shown(tmp_path):
    # LibreOffice keeps the text in a hidden field, and may save a shown one with only its string-value.
    path = _odf(
        tmp_path / "fields.odt",
        '<office:text><text:p>Limit<text:hidden-text text:condition="ooow:1==1" text:is-hidden="true"'
        ' text:string-value=" $90">$90</text:hidden-text> applies</text:p>'
        '<text:p>Approved<text:hidden-text text:condition="ooow:1==2" text:string-value=" $120"/></text:p>'
        "<text:p>Paid<text:hidden-text> $70</text:hidden-text></text:p></office:text>",
    )
    assert _text(path) == "Limit applies\nApproved $120\nPaid $70"


def test_ods_keeps_filtered_rows_hidden_columns_and_hidden_sheets(tmp_path):
    def row(attributes, *cells):
        cells = "".join(
            f'<table:table-cell office:value-type="string"><text:p>{cell}</text:p></table:table-cell>'
            for cell in cells
        )
        return f"<table:table-row {attributes}>{cells}</table:table-row>"

    path = _odf(
        tmp_path / "sales.ods",
        '<office:spreadsheet><table:table table:name="Sales">'
        '<table:table-column/><table:table-column/><table:table-column table:visibility="collapse"/>'
        + row("", "Region", "Q3", "Margin")
        + row("", "North", "100", "0.2")
        + row('table:visibility="filter"', "West", "300", "0.3")
        + row('table:visibility="collapse"', "East", "50", "0.1")
        + '<table:table-row-group table:display="false">'
        + row("", "South", "75", "0.4")
        + "</table:table-row-group></table:table>"
        + '<table:table table:name="Old" table:display="false">'
        + row("", "Archived")
        + "</table:table></office:spreadsheet>",
    )
    assert _text(path) == (
        "Sheet: Sales\nRegion | Q3 | Margin\nNorth | 100 | 0.2\nWest | 300 | 0.3\n"
        "East | 50 | 0.1\nSouth | 75 | 0.4\nSheet: Old\nArchived"
    )


@pytest.mark.parametrize("unit", [b'full-path="content.xml" ', b"<", b"<a", b"<x:encryption-data "])
def test_odf_encryption_check_takes_linear_time(unit):
    started = time.perf_counter()
    assert not office_formats._odf_encrypted(b"<!-- " + unit * (4_000_000 // len(unit)) + b" -->")
    assert time.perf_counter() - started < 5


def test_ods_leaves_out_what_a_merged_cell_covers(tmp_path):
    path = _odf(
        tmp_path / "merged.ods",
        '<office:spreadsheet><table:table table:name="S"><table:table-row>'
        '<table:table-cell table:number-columns-spanned="2"><text:p>Total 100</text:p></table:table-cell>'
        "<table:covered-table-cell><text:p>Old total 900</text:p></table:covered-table-cell>"
        "<table:table-cell><text:p>2026</text:p></table:table-cell>"
        "</table:table-row></table:table></office:spreadsheet>",
    )
    assert _text(path) == "Sheet: S\nTotal 100 |  | 2026"


def test_ods_cell_skips_inline_image_data_but_keeps_its_caption(tmp_path):
    path = _odf(
        tmp_path / "status.ods",
        '<office:spreadsheet><table:table table:name="Sales"><table:table-row><table:table-cell>'
        '<text:p>Status: <draw:frame text:anchor-type="as-char"><draw:image>'
        "<office:binary-data>iVBORw0KGgo=</office:binary-data><text:p>Approved</text:p>"
        "</draw:image></draw:frame> until March.</text:p>"
        "</table:table-cell></table:table-row></table:table></office:spreadsheet>",
    )
    assert _text(path) == "Sheet: Sales\nStatus: Approved until March."


def test_odt_skips_tracked_deletions_and_reads_nested_tables_once(tmp_path):
    path = _odf(
        tmp_path / "changes.odt",
        "<office:text><text:tracked-changes><text:changed-region>"
        "<text:deletion><text:p>deletedmarker</text:p></text:deletion>"
        "</text:changed-region></text:tracked-changes>"
        '<text:p>See <text:bookmark-ref text:ref-name="b">Chapter 2</text:bookmark-ref>.</text:p>'
        "<table:table><table:table-header-rows><table:table-row>"
        "<table:table-cell><text:p>Head</text:p></table:table-cell>"
        "</table:table-row></table:table-header-rows><table:table-row><table:table-cell>"
        "<table:table><table:table-row><table:table-cell><text:p>inner</text:p></table:table-cell>"
        "<table:table-cell><text:p>cell</text:p></table:table-cell></table:table-row></table:table>"
        "</table:table-cell><table:table-cell><text:p>outer</text:p></table:table-cell>"
        "</table:table-row></table:table></office:text>",
    )
    assert _text(path) == "See Chapter 2.\nHead\ninner | cell | outer"


def test_rtf_decodes_literal_bytes_in_the_document_code_page(tmp_path):
    path = tmp_path / "ru.rtf"
    path.write_bytes(b"{\\rtf1\\ansi\\ansicpg1251 " + "Привет".encode("cp1251") + b" \\'80}")
    assert _text(path) == "Привет Ђ"


@pytest.mark.parametrize(
    "header, encoded",
    [
        (b"\\mac", "Café".encode("mac_roman")),
        (b"\\pc", "Café".encode("cp437")),
        (b"\\pca", "Café".encode("cp850")),
        # Word for Mac writes Mac Roman as \ansicpg10000, which Python names mac_roman.
        (b"\\mac\\ansicpg10000", "Café".encode("mac_roman")),
    ],
)
def test_rtf_decodes_the_mac_and_pc_document_character_sets(tmp_path, header, encoded):
    path = tmp_path / "legacy.rtf"
    path.write_bytes(
        b"{\\rtf1" + header + b"\\deff0{\\fonttbl{\\f0\\fcharset256 Times;}}\\f0 " + encoded + b"}"
    )
    assert _text(path) == "Café"


def test_compound_file_reads_mini_and_regular_streams():
    small, large = b"a" * 100, bytes(range(256)) * 40
    reader = cfb.CompoundFile(compound_file({("small",): small, ("dir", "large"): large}))
    assert reader.read("small") == small
    assert reader.read("DIR", "Large") == large
    assert sorted(reader.listdir()) == ["dir", "small"]


def test_compound_file_reads_each_fat_sector_once_per_file_sector():
    # Every DIFAT slot names the same FAT sector: the FAT must stay the size of the file.
    data = bytearray(compound_file({("small",): b"a" * 100}))
    n_difat = 64
    first = len(data) // 512 - 1
    data += b"".join(
        struct.pack("<128I", *([0] * 127 + [first + i + 1 if i + 1 < n_difat else 0xFFFFFFFE]))
        for i in range(n_difat)
    )
    struct.pack_into("<I", data, 0x2C, 0)  # no FAT sector count to trim by
    struct.pack_into("<II", data, 0x44, first, n_difat)
    reader = cfb.CompoundFile(bytes(data))
    assert len(reader._fat) <= len(data) // 4
    assert reader.read("small") == b"a" * 100


def test_encrypted_doc_is_refused(tmp_path):
    with pytest.raises(ValueError, match = "password"):
        parsers.parse(str(build_doc(tmp_path / "secret.doc", encrypted = True)))


@pytest.mark.parametrize("extension", [".doc", ".xls", ".ppt", ".msg"])
def test_non_compound_file_is_refused(tmp_path, extension):
    path = tmp_path / f"fake{extension}"
    path.write_bytes(b"not a compound file" * 50)
    with pytest.raises(ValueError):
        parsers.parse(str(path))


@pytest.mark.parametrize("extension", [".xlsx", ".pptx", ".odt", ".epub"])
def test_damaged_archive_is_refused(tmp_path, extension):
    path = tmp_path / f"broken{extension}"
    path.write_bytes(b"PK\x03\x04 truncated")
    with pytest.raises(ValueError):
        parsers.parse(str(path))


def test_rtf_pairs_surrogates_and_skips_tracked_deletions(tmp_path):
    path = tmp_path / "changes.rtf"
    # As macOS textutil writes an emoji; the deletion as Word writes a tracked change.
    path.write_bytes(
        rb"{\rtf1\ansi Party \uc0\u55356 \u57225  kept{\deleted\revauthdel1 removedmarker \u8364?}"
        rb" end\deleted gone\deleted0  back\plain}"
    )
    assert _text(path) == "Party \U0001f389 kept end back"


def test_compressed_rtf_stops_at_the_declared_size():
    # One literal, then back-references that would expand to ~5 MB.
    body = b"\x00A" + (b"\xff" + b"\x00\x0f" * 8) * 40_000
    data = struct.pack("<IIII", len(body) + 12, 1000, 0x75465A4C, 0) + body
    assert len(office_formats._decompress_rtf(data)) == 1000
    with pytest.raises(ValueError, match = "too large"):
        office_formats._decompress_rtf(struct.pack("<IIII", 16, 2**31, 0x75465A4C, 0))


def test_rtf_decodes_bytes_with_the_font_charset(tmp_path):
    path = tmp_path / "fonts.rtf"
    path.write_bytes(
        rb"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0\fswiss\fcharset0 Arial;}"
        rb"{\f1\froman\fcharset204 Times New Roman Cyr;}{\f2\fnil\cpg1253 Greek;}}"
        rb"\f0 Hello {\f1 \'cf\'f0\'e8\'e2\'e5\'f2} back {\f2 \'e1} \plain\'e9\par}"
    )
    assert _text(path) == "Hello Привет back α é"


def test_rtf_font_table_may_follow_a_line_break(tmp_path):
    path = tmp_path / "wrapped.rtf"
    path.write_bytes(
        b"{\\rtf1\\ansi\\ansicpg1252{\r\n\\fonttbl{\\f0\\fcharset204 Arial;}}\\f0 \\'cf\\'f0\\'e8}"
    )
    assert _text(path) == "При"


def test_rtf_ansi_font_is_cp1252_under_another_document_code_page(tmp_path):
    """As TextEdit saves on a Chinese system."""
    path = tmp_path / "textedit.rtf"
    path.write_bytes(
        b"{\\rtf1\\ansi\\ansicpg936\\cocoartf2870\n{\\fonttbl\\f0\\fswiss\\fcharset0 Helvetica;}\n"
        b"{\\colortbl;\\red255\\green255\\blue255;}\n{\\*\\expandedcolortbl;;}\n"
        b"\\f0\\fs24 \\cf0 H\\'e9llo \\'93world\\'94\\\n\\\n"
        b"Tab\there \\uc0\\u26085 \\u26412 \\\n}"
    )
    assert _text(path) == "Héllo “world”\n\nTab\there 日本"


def test_rtf_reads_word_fields_tables_and_double_byte_fonts(tmp_path):
    path = tmp_path / "word.rtf"
    path.write_bytes(
        rb"{\rtf1\ansi\ansicpg1252\deff0\uc1{\fonttbl{\f0\fnil\fcharset134 SimSun;}"
        rb"{\f1\fcharset0 Arial;}{\f2\fcharset128 MS Mincho;}{\f3\fcharset204 Arial;}}"
        rb"{\header Page header\par}{\info{\title Secret title}}"
        rb"\pard \'c4\'e3\'ba\'c3 \f1 caf\'e9\emdash\u8364?\u-10179?\u-8704?\{x\}\par"
        rb'{\field{\*\fldinst{HYPERLINK "https://x.test"}}{\fldrslt link}}\par{\pict\bin4 }{\}}'
        rb"\trowd\cellx100\cellx200\pard\intbl first\par second\par\cell b\cell\row"
        # The second byte of the last character is an escaped backslash.
        rb"\pard after\par more \f2\'83e\'83X\'83g\'83\\ \f3\'cf\plain\'c4\'e3\par}"
    )
    assert _text(path) == (
        "你好 café\u2014€\U0001f600{x}\nlink\nfirst second | b\nafter\nmore テストソ П你"
    )


def test_rtf_lists_footnotes_after_the_text(tmp_path):
    path = tmp_path / "brief.rtf"
    path.write_bytes(
        rb"{\rtf1\ansi\deff0{\fonttbl{\f0 Times;}}\pard The court held the clause void."
        rb"{\cs15\super\chftn}{\footnote\pard\plain{\cs15\super\chftn} See Smith v. Jones, 512 U.S. 1 (1994).}\par"
        rb" Second paragraph.{\super\chftn{\footnote{\super\chftn} Another note.}}\par"
        # Starred, as LibreOffice and Pandoc write it.
        rb" Third.{\super\chftn}{\*\footnote\chftn\~\plain\pard Starred note.}{\header{\footnote Header note.}}\par"
        rb" Empty.{\super\chftn}{\footnote{\super\chftn}}\par}"
    )
    assert _text(path) == (
        "The court held the clause void.[1]\nSecond paragraph.[2]\nThird.[3]\nEmpty.\n\n"
        "Footnotes\n[1] See Smith v. Jones, 512 U.S. 1 (1994).\n[2] Another note.\n[3] Starred note."
    )


@pytest.mark.parametrize(
    "body, expected",
    [
        (rb"2024\u8211\endash 2026", "2024\u20132026"),
        (rb"\u8364{\b 5000}", "\u20ac5000"),
        (rb"\u8364\bin3 {x}5000", "\u20ac5000"),
        (rb"Send to {\v Oldport or }{\v0 Pinehaven}", "Send to Pinehaven"),
        (rb"A\v1 x\'e9\u233?\~\emdash{\v0 B}y\plain C", "ABC"),
        (rb"A{\deleted\v0 x}{\v\deleted0 y{\chftn}{\footnote\plain Draft}}B", "AB"),
        (
            rb"A{\chftn}{\footnote First}B{\v{\v0\chftn}{\footnote Secret}}"
            rb"C{\deleted{\deleted0\chftn}{\*\footnote Gone}}D{\chftn}{\footnote Last}",
            "A[1]BCD[2]\n\nFootnotes\n[1] First\n[2] Last",
        ),
        (rb"Index{\xe apple}{\tc Chapter 1}", "Index"),
        (rb"{\pard\intbl a\nestcell b\nestcell}", "a | b |"),
        (
            rb"Kept{\deleted{\super\chftn}{\*\footnote\pard\plain Secret}}{\chftn}{\footnote\plain Note}",
            "Kept[1]\n\nFootnotes\n[1] Note",
        ),
    ],
    ids = [
        "control-word-fallback",
        "fallback-ends-at-group",
        "binary-fallback",
        "hidden-run",
        "hidden-nested-reset",
        "hidden-and-deleted",
        "skipped-footnote-references",
        "index-entries",
        "nested-cells",
        "deleted-footnote",
    ],
)
def test_rtf_control_words_leave_the_text_intact(tmp_path, body, expected):
    path = tmp_path / "words.rtf"
    path.write_bytes(rb"{\rtf1\ansi\uc1 " + body + b"}")
    assert _text(path) == expected


def test_rtf_prefers_the_unicode_branch_of_upr(tmp_path):
    path = tmp_path / "upr.rtf"
    path.write_bytes(rb"{\rtf1\ansi \upr{?}{\*\ud{\u1040?}} end}")
    assert _text(path) == "\u0410 end"


def test_rtf_refuses_runaway_nesting(tmp_path):
    path = tmp_path / "deep.rtf"
    path.write_bytes(b"{\\rtf1 " + b"{" * 5000)
    with pytest.raises(ValueError, match = "nested too deeply"):
        parsers.parse(str(path))


@pytest.mark.parametrize(
    ("run", "kept"),
    [(b" " * 200_000, " " * 200_000), (rb"\cell" * 40_000 + b" ", " | " * 40_000)],
    ids = ["spaces", "cells"],
)
def test_rtf_cleans_up_a_long_run_in_linear_time(tmp_path, run, kept):
    """Every position of the run used to scan to its end: minutes with the whole server waiting."""
    path = tmp_path / "run.rtf"
    path.write_bytes(rb"{\rtf1\ansi a" + run + rb"b\par c" + run + rb"\par d}")
    started = time.perf_counter()
    text = _text(path)
    assert time.perf_counter() - started < 10
    assert text == f"a{kept}b\nc\nd"


def test_text_named_rtf_is_refused(tmp_path):
    path = tmp_path / "plain.rtf"
    path.write_bytes(b"plain text")
    with pytest.raises(ValueError, match = "not RTF"):
        parsers.parse(str(path))


def test_rtf_negative_binary_length_is_ignored(tmp_path):
    path = tmp_path / "bin.rtf"
    path.write_bytes(rb"{\rtf1\ansi before \bin-999999999 after}")
    assert _text(path) == "before after"


def test_ods_refuses_runaway_repeats(tmp_path):
    cell = "x" * 100_000
    path = _odf(
        tmp_path / "repeats.ods",
        '<office:spreadsheet><table:table table:name="S">'
        '<table:table-row table:number-rows-repeated="1000">'
        f'<table:table-cell table:number-columns-repeated="1000"><text:p>{cell}</text:p></table:table-cell>'
        "</table:table-row></table:table></office:spreadsheet>",
    )
    with pytest.raises(ValueError, match = "repeats too much"):
        parsers.parse(str(path))


def test_ods_keeps_values_past_the_last_expanded_column(tmp_path):
    cells = "".join(
        f'<table:table-cell table:number-columns-repeated="{repeat}">{text}</table:table-cell>'
        for repeat, text in [(1999, ""), (1, "<text:p>1</text:p>"), (9, "<text:p>2</text:p>")]
    )
    path = _odf(
        tmp_path / "wide.ods",
        f'<office:spreadsheet><table:table table:name="S"><table:table-row>{cells}</table:table-row></table:table></office:spreadsheet>',
    )
    assert _text(path).split(" | ")[-2:] == ["1", "2"]


@pytest.mark.parametrize(
    "entry, encrypted",
    [("Basic/Lib/Module1.xml", False), ("content.xml", True), ("encrypted-package", True)],
)
def test_ods_with_a_password_on_its_macros_only_is_read(tmp_path, entry, encrypted):
    path = build_ods(tmp_path / "macros.ods")
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr(
            "META-INF/manifest.xml",
            f'<manifest:manifest><manifest:file-entry manifest:full-path="{entry}" manifest:size="9">\n'
            "  <manifest:encryption-data/></manifest:file-entry></manifest:manifest>",
        )
    if encrypted:
        with pytest.raises(ValueError, match = "password protected"):
            parsers.parse(str(path))
    else:
        assert "Zebramarker" in _text(path)


@pytest.mark.parametrize("codec", ["utf-8", "utf-16-le", "utf-16-be"])
def test_xml_entities_are_refused(tmp_path, codec):
    xml = '<!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>'
    if codec != "utf-8":
        bom = "\ufeff".encode(codec)
        xml = bom + ('<?xml version="1.0" encoding="utf-16"?>' + xml).encode(codec)
    path = _zip(tmp_path / "bomb.odt", {"content.xml": xml})
    with pytest.raises(ValueError, match = "entity declarations"):
        parsers.parse(str(path))


@pytest.mark.parametrize("extension", sorted(BUILDERS))
def test_documents_upload_index_and_stay_searchable(rag_home, stub_embeddings, tmp_path, extension):
    if not rag_db.rag_available():  # vec0 will not load on some macOS Pythons
        pytest.skip("sqlite-vec unavailable here")
    source = BUILDERS[extension](tmp_path / f"report{extension}")
    stored, filename, _hash = _save_upload(
        UploadFile(file = io.BytesIO(source.read_bytes()), filename = source.name)
    )
    assert filename == source.name
    scope = store.thread_scope("office")
    doc_id, job = ingestion.start_ingestion(
        scope, None, "office", filename, stored, background = False
    )
    assert ingestion.get_job_status(job)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id)["status"] == "completed"
        assert store.search_lexical(conn, scope, "zebramarker", 5)
    finally:
        conn.close()


def test_binary_dot_and_pot_parse_as_office_templates_and_text_ones_stay_text(tmp_path):
    assert "Zebramarker" in _text(build_doc(tmp_path / "letter.dot"))
    assert "Zebramarker" in _text(build_ppt(tmp_path / "deck.pot"))
    graph = tmp_path / "graph.dot"
    graph.write_text("digraph { a -> b }", encoding = "utf-8")
    assert _text(graph) == "digraph { a -> b }"
    catalog = tmp_path / "messages.pot"
    catalog.write_text('msgid "hi"\nmsgstr ""\n', encoding = "utf-8")
    assert _text(catalog).startswith('msgid "hi"')
