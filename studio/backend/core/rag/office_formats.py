# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stdlib readers for Office, OpenDocument, e-book, email and RTF; (text, page_number) per slide,
unnumbered per sheet or chapter; table rows joined by ' | '."""

from __future__ import annotations

import codecs
import datetime as dt
import decimal
import email
import email.policy
import math
import os
import posixpath
import re
import struct
import zipfile
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from . import parsers
from .cfb import CompoundFile, CompoundFileError
from .parsers import _docx_math_text

Section = tuple[str, "int | None"]

_MAX_MEMBER_BYTES = 128 * 1024 * 1024
_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_MIN_READ_COST = 4096  # what a read takes of the total at least: opening a tiny part is not free
_MAX_COLUMNS = 1024
_MAX_REPEAT = 1024
# Parsed XML costs about 100-300 bytes per element, far more than its compressed size.
_MAX_XML_ELEMENTS = 2_000_000
_MAX_UNIT_ELEMENTS = 200_000  # one streamed row or string
_MAX_XML_DEPTH = 512
# Text a document may add by repeating cells and rows.
_MAX_REPEATED_CHARS = 32 * 1024 * 1024

_NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "dgm": "http://schemas.openxmlformats.org/drawingml/2006/diagram",
    "a14": "http://schemas.microsoft.com/office/drawing/2010/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "presentation": "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0",
    "container": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
}
# ISO Strict OOXML names the same schemas with other URIs.
_STRICT_NS = {
    f"http://purl.oclc.org/ooxml/{strict}": _NS[prefix]
    for strict, prefix in (
        ("spreadsheetml/main", "s"),
        ("presentationml/main", "p"),
        ("drawingml/main", "a"),
        ("drawingml/chart", "c"),
        ("drawingml/diagram", "dgm"),
        ("officeDocument/relationships", "r"),
        ("officeDocument/math", "m"),
    )
}


# expat also reads UTF-16, where an ASCII search for the declaration finds nothing.
_ENTITY_DECLS = tuple("<!ENTITY".encode(codec) for codec in ("utf-8", "utf-16-le", "utf-16-be"))


def _transitional_name(name: str) -> str:
    namespace, separator, local = name.partition("}")
    mapped = _STRICT_NS.get(namespace[1:]) if separator else None
    return f"{{{mapped}}}{local}" if mapped else name


def _q(prefix: str, tag: str) -> str:
    return f"{{{_NS[prefix]}}}{tag}"


def _row(cells: list[str], budget: _Budget | None = None) -> str:
    while cells and not cells[-1].strip():
        cells.pop()
    if budget is not None:
        budget.widen(len(cells))
    return " | ".join(cells) if any(c.strip() for c in cells) else ""


def _number(value: float) -> str:
    if math.isfinite(value) and value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(value)


def read_member(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    """ZipFile.read, but no more than ``limit`` bytes are ever unpacked, whatever size the file states."""
    info = archive.getinfo(name)
    if info.flag_bits & 0x1:
        raise ValueError("file is password protected")
    # These formats allow no others, and the bzip2 and LZMA decoders do not stop at a limit.
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("unsupported archive compression")
    with archive.open(info) as member:
        data = member.read(limit + 1)
    if len(data) > limit:
        raise ValueError("archive member is too large")
    return data


def spend_markup(
    data: bytes,
    name: str,
    budget: _Budget | None = None,
) -> bytes:
    """``data``, for a parser that cannot be stopped at _MAX_XML_ELEMENTS: its tags are counted first."""
    # A parsed attribute costs about twice an element, and real markup has about one for each.
    tags = data.count(b"<") - data.count(b"</")
    budget = budget or _Budget(_MAX_XML_ELEMENTS)
    budget.spend(max(tags, data.count(b"=") // 2), f"{name} is too large to index")
    return data


class _Archive:
    def __init__(self, path: str):
        try:
            self._zip = zipfile.ZipFile(path)
        except zipfile.BadZipFile as exc:
            raise ValueError("file is not a valid archive") from exc
        self._names = {name.lower(): name for name in self._zip.namelist()}
        self._budget = _MAX_TOTAL_BYTES
        # Real files, up to 2.6 million elements, hold about one per packed byte; prepared ones far more.
        packed_mb = os.path.getsize(path) / 2**20
        self._markup = _Budget(int(_MAX_XML_ELEMENTS * min(max(packed_mb, 1), 2)))

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._zip.close()

    def has(self, name: str) -> bool:
        return name.lower() in self._names

    def read(self, name: str) -> bytes:
        real = self._names.get(name.lower())
        if real is None:
            raise ValueError(f"missing archive member: {name}")
        data = read_member(self._zip, real, max(min(_MAX_MEMBER_BYTES, self._budget), 0))
        self._budget -= max(len(data), _MIN_READ_COST)
        return data

    def markup(self, name: str) -> bytes:
        """A part for another parser; all of them together stay within one limit."""
        return spend_markup(self.read(name), name, self._markup)

    def _xml_events(self, name: str, events: tuple[str, ...]):
        data = self.read(name)
        # Office XML never declares entities; refusing them rules out expansion attacks.
        if any(decl in data for decl in _ENTITY_DECLS):
            raise ValueError("XML entity declarations are not supported")
        parser = ET.XMLPullParser((*events, "start-ns"))
        strict = False

        def read_events():
            nonlocal strict
            for event, element in parser.read_events():
                if event == "start-ns":
                    strict = strict or element[1] in _STRICT_NS
                    continue
                if strict and event == "start":
                    # Expanded names identify namespaces in every XML encoding; values are data.
                    element.tag = _transitional_name(element.tag)
                    if element.attrib:
                        element.attrib = {
                            _transitional_name(key): value for key, value in element.attrib.items()
                        }
                yield event, element

        try:
            for start in range(0, len(data), 1 << 20):
                parser.feed(data[start : start + (1 << 20)])
                yield from read_events()
            parser.close()
            yield from read_events()
        except ET.ParseError as exc:
            raise ValueError(f"malformed XML in {name}") from exc

    def xml(self, name: str) -> ET.Element:
        root, count = None, 0
        for _event, element in self._xml_events(name, ("start",)):
            root = element if root is None else root
            count += 1
            if count > _MAX_XML_ELEMENTS:
                raise ValueError(f"{name} is too large to index")
        if root is None:
            raise ValueError(f"malformed XML in {name}")
        return root

    def stream(self, name: str, units: frozenset[str]):
        """("start", element) outside units and ("unit", element) once a unit is complete.

        Handled elements are dropped, so memory holds one unit rather than the whole part.
        """
        stack: list[ET.Element] = []
        unit, count = None, 0
        for event, element in self._xml_events(name, ("start", "end")):
            if event == "start":
                stack.append(element)
                if len(stack) > _MAX_XML_DEPTH:
                    raise ValueError(f"{name} is nested too deeply")
                if unit is not None:
                    count += 1
                    if count > _MAX_UNIT_ELEMENTS:
                        raise ValueError(f"{name} is too large to index")
                elif element.tag in units:
                    unit, count = element, 0
                else:
                    yield "start", element
                continue
            stack.pop()
            if unit is not None and element is not unit:
                continue
            if element is unit:
                unit = None
                yield "unit", element
            if stack:
                # Earlier siblings are gone already, so this is the parent's first child.
                stack[-1].remove(element)

    def relationships(self, part: str) -> list[tuple[str, str, str]]:
        """(id, type, member name) of an OOXML part's relationships; "" for the package."""
        folder, base = posixpath.split(part)
        rels_name = posixpath.join(folder, "_rels", base + ".rels")
        if not self.has(rels_name):
            return []
        out = []
        for rel in self.xml(rels_name).iter(_q("rel", "Relationship")):
            target = rel.get("Target", "")
            if rel.get("TargetMode") == "External" or not target:
                continue
            path = target.lstrip("/") if target.startswith("/") else posixpath.join(folder, target)
            out.append((rel.get("Id", ""), rel.get("Type", ""), posixpath.normpath(path)))
        return out

    def rels(self, part: str) -> dict[str, str]:
        """Relationship id -> member name for an OOXML part."""
        return {rel_id: target for rel_id, _type, target in self.relationships(part)}

    def related(self, part: str, kind: str, default: str) -> str | None:
        """The part's first ``kind`` relationship target, else ``default`` if present."""
        for _id, rel_type, target in self.relationships(part):
            if rel_type.endswith("/" + kind) and self.has(target):
                return target
        return default if self.has(default) else None


# Built-in date and time format IDs, including the CJK (27-36, 50-58) and Thai (71-81) ones.
_BUILTIN_DATE_FORMATS = {
    *range(14, 23),
    *range(27, 37),
    *range(45, 48),
    *range(50, 59),
    *range(71, 82),
}


_BUILTIN_DURATION_FORMATS = {46}  # [h]:mm:ss
_BLANK_LINE_RUN = re.compile(r"\n\n\n+")
# Classified as openpyxl does: literals, quoted text and locale tags aside, any date or time token.
_FORMAT_STRIP = re.compile(r'[\\_*].|".*?"|\[(?!hh?\]|mm?\]|ss?\])[^\]]*\]', re.I)
_FORMAT_DURATION = re.compile(
    r"\[hh?\](:mm(:ss(\.0*)?)?)?|\[mm?\](:ss(\.0*)?)?|\[ss?\](\.0*)?", re.I
)


def _format_kind(format_id: int, code: str) -> str | None:
    """ "date" for dates and times of day, "duration" for elapsed time, else None."""
    if not code:
        if format_id in _BUILTIN_DURATION_FORMATS:
            return "duration"
        return "date" if format_id in _BUILTIN_DATE_FORMATS else None
    code = _FORMAT_STRIP.sub("", code).split(";")[0]
    if _FORMAT_DURATION.search(code):
        return "duration"
    return "date" if re.search(r"(?<![_\\])[dmhysDMHYS]", code) else None


def _serial_text(serial: float, kind: str, date1904: bool) -> str:
    if kind == "duration":
        try:
            seconds = round(serial * 86_400)
        except OverflowError:
            return _number(serial)
        hours, rest = divmod(abs(seconds), 3600)
        return f"{'-' if seconds < 0 else ''}{hours}:{rest // 60:02}:{rest % 60:02}"
    day, fraction = divmod(serial, 1)
    clock = dt.timedelta(milliseconds = round(fraction * 86_400_000))
    if 0 <= serial < 1 and clock.days == 0:
        return (dt.datetime.min + clock).time().isoformat()
    if not date1904 and 0 < serial < 60:
        day += 1  # Excel counts a 29 February 1900 that never was.
    base = dt.datetime(1904, 1, 1) if date1904 else dt.datetime(1899, 12, 30)
    try:
        moment = base + dt.timedelta(days = day) + clock
    except (OverflowError, ValueError):
        return _number(serial)
    return moment.date().isoformat() if moment.time() == dt.time() else moment.isoformat(" ")


# Built-in numeric formats ([ECMA-376] 18.8.30); fractions and text are left as stored.
_BUILTIN_NUMBER_FORMATS = {
    1: "0",
    2: "0.00",
    3: "#,##0",
    4: "#,##0.00",
    9: "0%",
    10: "0.00%",
    11: "0.00E+00",
    37: "#,##0 ;(#,##0)",
    38: "#,##0 ;[Red](#,##0)",
    39: "#,##0.00;(#,##0.00)",
    40: "#,##0.00;[Red](#,##0.00)",
    48: "##0.0E+0",
}
_MAX_FORMAT_CHARS = 1024
_FORMAT_LITERALS = frozenset(" $-+/():!^&'~{}<>=\u20ac\u00a3\u00a5")
_FORMAT_COLOR = re.compile(r"black|blue|cyan|green|magenta|red|white|yellow|color\d+", re.I)
_FORMAT_SYSTEM_DATE = re.compile(r"-(f400|f800|x-sys)", re.I)  # long date and time of the OS


def _format_tokens(code: str) -> list[tuple[str, str]] | None:
    """("lit" | "ph" | "exp" | "sep" | "color" | "fill", text) tokens of a number format, or None if unsupported."""
    tokens, i, separators = [], 0, 0
    while i < len(code):
        ch = code[i]
        if ch == '"':
            end = code.find('"', i + 1)
            end = len(code) if end < 0 else end
            tokens.append(("lit", code[i + 1 : end]))
            i = end + 1
        elif ch == "\\" and i + 1 < len(code):
            tokens.append(("lit", code[i + 1]))
            i += 2
        elif ch == "[":
            end = code.find("]", i)
            inner = code[i + 1 : end] if end > 0 else ""
            if inner.startswith("$"):  # currency and locale, such as [$EUR-407]
                if _FORMAT_SYSTEM_DATE.search(inner):
                    return None
                tokens.append(("lit", inner[1:].split("-")[0]))
            elif _FORMAT_COLOR.fullmatch(inner):
                tokens.append(("color", inner))
            else:  # conditions such as [>100], elapsed time
                return None
            i = end + 1
        elif ch == "_":  # space the width of the next character
            tokens.append(("lit", " "))
            i += 2
        elif ch == "*":  # fill with the next character
            tokens.append(("fill", code[i + 1 : i + 2]))
            i += 2
        elif ch in "0#?.,%":
            tokens.append(("ph", ch))
            i += 1
        elif ch in "Ee" and code[i + 1 : i + 2] in ("+", "-"):
            tokens.append(("exp", code[i + 1]))
            i += 2
        elif ch == ";":
            separators += 1
            if separators == 3:  # the fourth section formats text, not numbers
                break
            tokens.append(("sep", ";"))
            i += 1
        elif ch == "@":  # a section holding @ formats text too, wherever it sits
            while tokens and tokens.pop()[0] != "sep":
                pass
            break
        elif ch in _FORMAT_LITERALS:
            tokens.append(("lit", ch))
            i += 1
        else:
            return None
    return tokens


def _shift(value: float, places: int) -> float:
    if not places:
        return value
    return float(decimal.Decimal(repr(value)).scaleb(places))


def _round(value: float, places: int) -> str:
    # Excel rounds halves away from zero.
    quantum = decimal.Decimal(1).scaleb(-places)
    return format(decimal.Decimal(repr(value)).quantize(quantum, decimal.ROUND_HALF_UP), "f")


def _group(digits: str) -> str:
    head = len(digits) % 3 or 3
    return ",".join([digits[:head]] + [digits[i : i + 3] for i in range(head, len(digits), 3)])


def _section_plan(tokens: list[tuple[str, str]]):
    """The value-independent reading of one format section: its literal text when it shows no
    digits, None when unsupported, else the layout ``_apply_section`` fills in."""
    if not any(kind == "ph" and ch in "0#?" for kind, ch in tokens):
        return "".join(text for kind, text in tokens if kind == "lit")
    marks = [i for i, (kind, _) in enumerate(tokens) if kind in ("ph", "exp")]
    first, last = marks[0], marks[-1]
    inserts: list[tuple[int, str]] = []
    if any(kind == "lit" for kind, _ in tokens[first:last]):
        # Only 000-00-0000 style: fractions, decimals, grouping, exponents and a # right of a 0
        # (0-## would pad globally and show 1 as -1) stay unsupported.
        span = tokens[first : last + 1]
        if any(ch not in "0#" if kind == "ph" else kind != "lit" or "/" in ch for kind, ch in span):
            return None
        if "".join(ch for kind, ch in span if kind == "ph").lstrip("#").strip("0"):
            return None
        digits = 0
        for kind, text in reversed(span):
            if kind == "ph":
                digits += 1
            elif inserts and inserts[-1][0] == digits:
                inserts[-1] = (digits, text + inserts[-1][1])
            else:
                inserts.append((digits, text))
        inserts.reverse()  # leftmost first
        tokens = tokens[:first] + [token for token in span if token[0] == "ph"] + tokens[last + 1 :]
        last = first + digits - 1
    prefix = "".join(text for kind, text in tokens[:first] if kind == "lit")
    suffix = "".join(text for kind, text in tokens[last + 1 :] if kind == "lit")
    pattern = "".join(ch if kind == "ph" else "E" + ch for kind, ch in tokens[first : last + 1])
    percent = "%" * pattern.count("%")
    pattern = pattern.replace("%", "")
    mantissa, _, exponent = pattern.partition("E")
    sign_style, exponent = (exponent[:1], exponent[1:]) if exponent else ("", "")
    whole, dot, fraction = mantissa.partition(".")
    thousands = 0
    while whole.endswith(","):  # trailing commas scale by thousands
        whole, thousands = whole[:-1], thousands + 1
    while fraction.endswith(","):
        fraction, thousands = fraction[:-1], thousands + 1
    grouped, whole = "," in whole, whole.replace(",", "")
    places, required = sum(fraction.count(c) for c in "0#?"), fraction.count("0")
    return (
        prefix,
        suffix,
        percent,
        thousands,
        grouped,
        dot,
        places,
        required,
        whole.count("0"),
        sign_style,
        max(len(whole), 1),
        "#" in whole,
        exponent.count("0"),
        tuple(inserts),
    )


_GENERAL = object()


def _apply_section(value: float, plan) -> str | None:
    if plan is _GENERAL:
        return _number(value)
    if plan is None or isinstance(plan, str):
        return plan
    (
        prefix,
        suffix,
        percent,
        thousands,
        grouped,
        dot,
        places,
        required,
        min_whole,
        sign_style,
        width,
        hashed,
        exp_digits,
        inserts,
    ) = plan
    value = _shift(value, 2 * len(percent) - 3 * thousands)
    power = 0
    if sign_style:
        if value:
            power = math.floor(math.log10(value))
            power = power - power % width if hashed else power - (max(min_whole, 1) - 1)
        if float(_round(_shift(value, -power), places)) >= 10 ** max(width, min_whole, 1):
            power += width if hashed else 1
        value = _shift(value, -power)
    digits = _round(value, places)
    int_part, _, frac_part = digits.partition(".")
    while len(frac_part) > required and frac_part.endswith("0"):
        frac_part = frac_part[:-1]
    int_part = "" if int_part == "0" and min_whole == 0 else int_part.zfill(min_whole)
    if grouped and int_part:
        int_part = _group(int_part)
    if inserts:  # digits beyond the placeholders stay in the leftmost group
        pieces, start = [], 0
        for count, insert in inserts:
            at = max(len(int_part) - count, 0)
            pieces += [int_part[start:at], insert]
            start = at
        int_part = "".join(pieces) + int_part[start:]
    text = int_part + (dot + frac_part if dot else "")
    if sign_style:
        exp_sign = "-" if power < 0 else ("+" if sign_style == "+" else "")
        text += f"E{exp_sign}{str(abs(power)).zfill(exp_digits)}"
    return prefix + text + percent + suffix


def _number_plan(code: str):
    """Each section of a numeric format read once, or None if unsupported."""
    tokens = _format_tokens(code) if code else None
    if not tokens:
        return None
    sections: list[list[tuple[str, str]]] = [[]]
    for token in tokens:
        if token[0] == "sep":
            sections.append([])
        else:
            sections[-1].append(token)
    # An empty section hides its values; Excel reads a colour-only one as General.
    return [
        _GENERAL
        if section and all(kind == "color" for kind, _ in section)
        else _section_plan([token for token in section if token[0] in ("lit", "ph", "exp")])
        for section in sections
    ]


def _apply_number(value: float, plan) -> str | None:
    if plan is None:
        return None
    if value < 0 and len(plan) > 1:
        return _apply_section(-value, plan[1])
    if value == 0 and len(plan) > 2:
        return _apply_section(0.0, plan[2])
    text = _apply_section(abs(value), plan[0])
    return None if text is None else ("-" + text if value < 0 else text)


_NUMBER_ERRORS = (ArithmeticError, ValueError, decimal.InvalidOperation)


def _cell_plan(format_id: int, code: str):
    if len(code) > _MAX_FORMAT_CHARS:
        code = ""
    kind = _format_kind(format_id, code)
    if kind:
        return kind, None
    try:
        return None, _number_plan(code or _BUILTIN_NUMBER_FORMATS.get(format_id, ""))
    except _NUMBER_ERRORS:
        return None, None


class _CellNumbers:
    """Shows numeric cells as their formats display them, reading each distinct format once per workbook."""

    def __init__(self, date1904: bool):
        self.date1904 = date1904
        self._plans: dict[tuple[int, str], tuple] = {}

    def __call__(self, value: float, format_id: int, code: str) -> str:
        key = (format_id, code)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = _cell_plan(format_id, code)
        kind, number_plan = plan
        if kind:
            return _serial_text(value, kind, self.date1904)
        try:
            text = _apply_number(value, number_plan)
        except _NUMBER_ERRORS:
            text = None
        return _number(value) if text is None else text


def _cell_number(value: float, format_id: int, code: str, date1904: bool) -> str:
    """A numeric cell as its format displays it, falling back to the stored number."""
    return _CellNumbers(date1904)(value, format_id, code)


def _column_index(ref: str) -> int:
    index = 0
    for ch in ref:
        if not ch.isalpha():
            break
        index = index * 26 + (ord(ch.upper()) - 64)
        if index > _MAX_COLUMNS:
            # Past every kept column: more letters would only grow a huge integer (quadratic).
            return _MAX_COLUMNS
    return index - 1


def _decode_xstring(text: str) -> str:
    if "_x" not in text:
        return text
    return re.sub(
        r"_x005[Ff]_(x[0-9a-fA-F]{4}_)|_x([0-9a-fA-F]{4})_",
        lambda match: f"_{match[1]}" if match[1] else chr(int(match[2], 16)),
        text,
    )


def _xlsx_unicode(text: str) -> str:
    if re.search(r"[\ud800-\udfff]", text):
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return text


def _xlsx_text(node: ET.Element) -> str:
    # Plain <t> or rich runs <r><t>; phonetic hints (<rPh>) are skipped.
    parts = []
    for child in node:
        if child.tag == _q("s", "t"):
            parts.append(_decode_xstring(child.text or ""))
        elif child.tag == _q("s", "r"):
            t = child.find(_q("s", "t"))
            parts.append(_decode_xstring(t.text or "") if t is not None else "")
    return _xlsx_unicode("".join(parts))


def xlsx(path: str) -> list[Section]:
    with _Archive(path) as zf:
        workbook_part = zf.related("", "officeDocument", "xl/workbook.xml")
        if workbook_part is None:
            raise ValueError("missing archive member: xl/workbook.xml")
        workbook = zf.xml(workbook_part)
        pr = workbook.find(_q("s", "workbookPr"))
        date1904 = pr is not None and pr.get("date1904") in ("1", "true")
        rels = zf.rels(workbook_part)
        folder = posixpath.dirname(workbook_part)

        strings: list[str] = []
        strings_part = zf.related(workbook_part, "sharedStrings", f"{folder}/sharedStrings.xml")
        if strings_part:
            strings = [
                _xlsx_text(si)
                for event, si in zf.stream(strings_part, frozenset([_q("s", "si")]))
                if event == "unit"
            ]

        style_formats: list[tuple[int, str]] = []
        styles_part = zf.related(workbook_part, "styles", f"{folder}/styles.xml")
        if styles_part:
            styles = zf.xml(styles_part)
            custom = {
                int(f.get("numFmtId", "-1")): f.get("formatCode", "")
                for f in styles.iter(_q("s", "numFmt"))
            }
            xfs = styles.find(_q("s", "cellXfs"))
            for xf in xfs.findall(_q("s", "xf")) if xfs is not None else []:
                fmt = int(xf.get("numFmtId", "0") or 0)
                style_formats.append((fmt, custom.get(fmt, "")))

        cell_number = _CellNumbers(date1904)
        sections: list[Section] = []
        seen: set[int] = set()
        budget = _Budget()
        for sheet in workbook.iter(_q("s", "sheet")):
            target = rels.get(sheet.get(_q("r", "id"), ""))
            if not target or not zf.has(target):
                continue
            rows = []
            for event, row in zf.stream(target, frozenset([_q("s", "row")])):
                if event != "unit":
                    continue
                cells: list[str] = []
                for c in row.findall(_q("s", "c")):
                    col = _column_index(c.get("r", "")) if c.get("r") else len(cells)
                    if col < 0 or col >= _MAX_COLUMNS:
                        continue
                    kind, v = c.get("t", "n"), c.find(_q("s", "v"))
                    raw = v.text if v is not None and v.text is not None else ""
                    if kind == "s":
                        value = _shared(strings, int(raw) if raw.isdigit() else -1, seen, budget)
                    elif kind == "inlineStr":
                        inline = c.find(_q("s", "is"))
                        value = _xlsx_text(inline) if inline is not None else ""
                    elif kind == "b":
                        norm = raw.strip().lower()
                        if norm in ("1", "true"):
                            value = "TRUE"
                        elif norm in ("0", "false"):
                            value = "FALSE"
                        else:
                            value = ""
                    elif kind == "str":
                        value = _xlsx_unicode(_decode_xstring(raw))
                    elif kind == "e":
                        value = raw
                    elif kind == "n" and not raw:
                        # Spreadsheet writers can save a formula without a computed value.
                        formula = c.findtext(_q("s", "f"), "").strip()
                        value = f"={formula}" if formula else ""
                    else:
                        try:
                            number = float(raw)
                        except ValueError:
                            value = raw
                        else:
                            try:
                                style = int(c.get("s", "0") or 0)
                            except ValueError:
                                style = -1
                            fmt, code = (
                                style_formats[style] if 0 <= style < len(style_formats) else (0, "")
                            )
                            value = cell_number(number, fmt, code)
                    if col >= len(cells):
                        cells.extend([""] * (col - len(cells)))
                        cells.append(value)
                    else:
                        cells[col] = value
                line = _row(cells, budget)
                if line:
                    rows.append(line)
            if rows:
                sections.append((f"Sheet: {sheet.get('name', '')}\n" + "\n".join(rows), None))
        return sections


def _drawing_lines(root: ET.Element) -> list[str]:
    """Paragraphs of a DrawingML part in document order; table rows as one line each."""
    lines: list[str] = []
    lists: dict[int, tuple[str, int, int]] = {}
    in_table: set[ET.Element] = set()
    repeats: set[ET.Element] = set()
    for node in root.iter():
        if node in repeats:
            continue
        if node.tag == _q("mc", "AlternateContent"):
            fallback = node.find(_q("mc", "Fallback"))
            # The fallback of an equation is a picture that repeats its table with blanks.
            if (
                fallback is not None
                and node.find(f"{_q('mc', 'Choice')}//{_q('a14', 'm')}") is not None
            ):
                repeats.update(fallback.iter())
        elif node.tag == _q("a", "tbl"):
            for tr in node.iter(_q("a", "tr")):
                cells = []
                for tc in tr.findall(_q("a", "tc")):
                    cell_lists = {}
                    texts = (_numbered_paragraph(p, cell_lists) for p in tc.iter(_q("a", "p")))
                    cells.append(" ".join(t for t in texts if t.strip()))
                line = _row(cells)
                if line:
                    lines.append(line)
            in_table.update(node.iter(_q("a", "p")))
        elif node.tag == _q("a", "p") and node not in in_table:
            text = _numbered_paragraph(node, lists)
            if text.strip():
                lines.append(text)
        elif node.find(_q("a", "p")) is not None:
            lists = {}
    return lines


def _auto_number(kind: str, n: int) -> str:
    letters = re.match(r"(alpha|roman)([LU])c", kind)
    fmt = letters and (
        ("lower" if letters[2] == "L" else "upper")
        + ("Letter" if letters[1] == "alpha" else "Roman")
    )
    number = parsers._list_number(n, fmt)
    if kind.endswith("ParenBoth"):
        return f"({number})"
    return number + (")" if kind.endswith("ParenR") else "" if kind.endswith("Plain") else ".")


def _numbered_paragraph(p: ET.Element, lists: dict[int, tuple[str, int, int]]) -> str:
    text = _drawing_paragraph(p)
    # Blank and deeper paragraphs keep a list going; a plain one at its level ends it.
    if not text.strip():
        return text
    pr = p.find(_q("a", "pPr"))
    level = int(pr.get("lvl") or 0) if pr is not None else 0
    auto = p.find(f"{_q('a', 'pPr')}/{_q('a', 'buAutoNum')}")
    for deeper in [key for key in lists if key > level]:
        del lists[deeper]
    if auto is None:
        lists.pop(level, None)
        return text
    kind, start = auto.get("type", "arabicPeriod"), int(auto.get("startAt") or 1)
    seen = lists.get(level)
    n = seen[2] + 1 if seen and seen[:2] == (kind, start) else start
    lists[level] = (kind, start, n)
    return f"{_auto_number(kind, n)} {text}"


def _drawing_paragraph(p: ET.Element) -> str:
    parts = []
    for node in p.iter():
        if node.tag == _q("a14", "m"):
            parts.append(_docx_math_text(node))
        elif node.tag == _q("a", "t"):
            parts.append(node.text or "")
        elif node.tag == _q("a", "br"):
            parts.append("\n")
    return "".join(parts)


def _without_slide_number(root: ET.Element) -> ET.Element:
    """Drops the notes page's slide number placeholder."""
    ph_path = f"{_q('p', 'nvSpPr')}/{_q('p', 'nvPr')}/{_q('p', 'ph')}"
    doomed = [
        (parent, sp)
        for parent in root.iter()
        for sp in parent.findall(_q("p", "sp"))
        if (ph := sp.find(ph_path)) is not None and ph.get("type") == "sldNum"
    ]
    for parent, sp in doomed:
        parent.remove(sp)
    return root


def _chart_lines(root: ET.Element) -> list[str]:
    """Chart title and axis titles, then the cached data as rows of category and values."""
    lines = _drawing_lines(root)
    date_flag = root.find(_q("c", "date1904"))
    date1904 = date_flag is not None and date_flag.get("val", "1") in ("1", "true")
    names, series_categories, series_stored, values = [], [], [], []
    for series in root.iter(_q("c", "ser")):
        name = series.find(f"{_q('c', 'tx')}//{_q('c', 'v')}")
        names.append(name.text or "" if name is not None else "")
        categories, stored, points = {}, {}, {}
        # Scatter and bubble charts cache xVal/yVal instead of cat/val.
        for axes, store in ((("cat", "xVal"), categories), (("val", "yVal"), points)):
            for axis in axes:
                kind = None
                if store is categories:
                    code = series.findtext(f"{_q('c', axis)}//{_q('c', 'formatCode')}", "")
                    kind = _cell_plan(0, code)[0]
                for point in series.iterfind(f"{_q('c', axis)}//{_q('c', 'pt')}"):
                    v = point.find(_q("c", "v"))
                    text = v.text or "" if v is not None else ""
                    idx = int(point.get("idx", "0") or 0)
                    if store is categories:
                        stored[idx] = " ".join(filter(None, (text, stored.get(idx))))
                    if kind and text:
                        try:
                            serial = float(text)
                        except ValueError:
                            serial = math.nan
                        if math.isfinite(serial):
                            text = _serial_text(serial, kind, date1904)
                    # Multi-level categories repeat an idx once per c:lvl, innermost level first.
                    store[idx] = " ".join(filter(None, (text, store.get(idx))))
        series_categories.append(categories)
        series_stored.append(stored)
        values.append(points)
    # Compared as stored: formatting can map distinct X values to one label.
    if len({tuple(sorted(c.items())) for c in series_stored if c}) > 1:
        # Each series has its own X values: one block per series.
        for name, categories, points in zip(names, series_categories, values):
            lines += [name] if name else []
            for idx in sorted(set(categories) | set(points)):
                line = _row([categories.get(idx, ""), points.get(idx, "")])
                if line:
                    lines.append(line)
        return lines
    # Prefer the labels of a series whose cache format rewrote them, whatever the series order.
    categories = next(
        (c for c, s in zip(series_categories, series_stored) if c != s),
        next((c for c in series_categories if c), {}),
    )
    if any(names) and len(names) > 1:
        lines.append(_row(["", *names]).lstrip(" |"))
    for idx in sorted(set(categories) | {i for points in values for i in points}):
        line = _row([categories.get(idx, ""), *(points.get(idx, "") for points in values)])
        if line:
            lines.append(line)
    if any(names) and len(names) == 1:
        lines.insert(len(lines) - len(categories), names[0]) if categories else lines.append(
            names[0]
        )
    return lines


def pptx(path: str) -> list[Section]:
    with _Archive(path) as zf:
        presentation_part = zf.related("", "officeDocument", "ppt/presentation.xml")
        if presentation_part is None:
            raise ValueError("missing archive member: ppt/presentation.xml")
        presentation = zf.xml(presentation_part)
        rels = zf.rels(presentation_part)
        slide_ids = presentation.find(_q("p", "sldIdLst"))
        sections: list[Section] = []
        for number, sld in enumerate(
            slide_ids.findall(_q("p", "sldId")) if slide_ids is not None else [], 1
        ):
            part = rels.get(sld.get(_q("r", "id"), ""))
            if not part or not zf.has(part):
                continue
            slide = zf.xml(part)
            slide_rels = zf.rels(part)
            lines = _drawing_lines(slide)
            for chart in slide.iter(_q("c", "chart")):
                target = slide_rels.get(chart.get(_q("r", "id"), ""))
                if target and zf.has(target):
                    lines += _chart_lines(zf.xml(target))
            # SmartArt labels live in the diagram data part, not the slide.
            for diagram in slide.iter(_q("dgm", "relIds")):
                target = slide_rels.get(diagram.get(_q("r", "dm"), ""))
                if target and zf.has(target):
                    lines += _drawing_lines(zf.xml(target))
            notes = next(
                (t for t in slide_rels.values() if "notesslide" in t.lower() and zf.has(t)),
                None,
            )
            if notes:
                note_lines = _drawing_lines(_without_slide_number(zf.xml(notes)))
                if note_lines:
                    lines += ["Notes:"] + note_lines
            if lines:
                sections.append(("\n".join(lines), number))
        return sections


class _Budget:
    """Caps what a document adds that its source size does not bound, such as repeated cells and rows."""

    def __init__(self, limit: int | None = None):
        self.left = self.columns = limit or _MAX_REPEATED_CHARS

    def spend(
        self,
        amount: int,
        message: str = "document repeats too much content",
    ) -> None:
        self.left -= amount
        if self.left < 0:
            raise ValueError(message)

    def widen(self, columns: int) -> None:
        """One cell far to the right makes a whole row of separators."""
        self.columns -= columns
        if self.columns < 0:
            raise ValueError("document has too many empty cells")


def _shared(strings: list[str], index: int, seen: set[int], budget: _Budget) -> str:
    """A shared string cell; reuses are charged, as one string can fill every cell."""
    if not 0 <= index < len(strings):
        return ""
    if index in seen:
        budget.spend(len(strings[index]))
    else:
        seen.add(index)
    return strings[index]


_ODF_HIDEABLE = frozenset(_q("text", tag) for tag in ("section", "p", "h"))


def _odf_hidden_fields(node: ET.Element):
    """Whether each hidden-paragraph field hides, for this paragraph and not the ones nested in it."""
    for child in node:
        if child.tag == _q("text", "hidden-paragraph"):
            yield child.get(_q("text", "is-hidden")) == "true"
        elif child.tag not in _ODF_HIDEABLE:
            yield from _odf_hidden_fields(child)


def _odf_hidden(node: ET.Element) -> bool:
    if node.tag not in _ODF_HIDEABLE:
        return False
    if node.tag == _q("text", "section"):
        # A conditional section records its state in is-hidden, and only while it is hidden.
        display, hidden = node.get(_q("text", "display")), node.get(_q("text", "is-hidden"))
        return display == "none" or hidden == "true"
    fields = list(_odf_hidden_fields(node))
    return bool(fields) and all(fields)


def _odf_inline(node: ET.Element, budget: _Budget) -> str:
    parts = [node.text or ""]
    for child in node:
        tag = child.tag
        if tag == _q("text", "s"):
            parts.append(" " * min(int(child.get(_q("text", "c"), "1") or 1), 100))
        elif tag == _q("text", "tab"):
            parts.append("\t")
        elif tag == _q("text", "line-break"):
            parts.append("\n")
        elif tag == _q("text", "note"):
            body = child.find(_q("text", "note-body"))
            lines = _odf_blocks(body, budget) if body is not None else []
            if lines:
                parts.append(" [" + " ".join(lines) + "]")
        elif tag == _q("text", "hidden-text"):
            if child.get(_q("text", "is-hidden")) != "true":
                shown = child.get(_q("text", "string-value"))
                parts.append(_odf_inline(child, budget) if shown is None else shown)
        elif _odf_hidden(child) or tag in (
            _q("office", "annotation"),
            _q("office", "binary-data"),
            _q("text", "ruby-text"),
        ):
            pass
        else:
            parts.append(_odf_inline(child, budget))
        parts.append(child.tail or "")
    return "".join(parts)


_ODF_ROW_GROUPS = frozenset(
    _q("table", tag) for tag in ("table-header-rows", "table-rows", "table-row-group")
)


def _odf_rows(node: ET.Element):
    """Rows of this table, through row groups but not into nested tables."""
    for child in node:
        if child.tag == _q("table", "table-row"):
            yield child
        elif child.tag in _ODF_ROW_GROUPS:
            yield from _odf_rows(child)


def _odf_repeat(node: ET.Element, attribute: str, text: str, room: int, budget: _Budget) -> int:
    repeat = int(node.get(_q("table", attribute), "1") or 1)
    # Trailing empty cells repeat to the sheet edge; only content is expanded.
    count = max(min(repeat, _MAX_REPEAT, room) if text else min(repeat, 1), 0)
    budget.spend(len(text) * max(count - 1, 0))
    return count


_ODF_VALUE_ATTRIBUTES = {
    "float": "value",
    "percentage": "value",
    "currency": "value",
    "date": "date-value",
    "time": "time-value",
    "boolean": "boolean-value",
    "string": "string-value",
}


def _odf_cell_value(cell: ET.Element) -> str:
    """A cell's typed value, for cells written without a text paragraph."""
    kind = cell.get(_q("office", "value-type"), "")
    attribute = _ODF_VALUE_ATTRIBUTES.get(kind)
    value = cell.get(_q("office", attribute), "") if attribute else ""
    if kind == "boolean" and value:
        return "TRUE" if value.lower() == "true" else "FALSE"
    if attribute == "value" and value:
        try:
            return _number(float(value))
        except ValueError:
            pass
    return value


def _odf_row(row: ET.Element, budget: _Budget) -> list[str]:
    """The row's lines: one, repeated as the row is."""
    cells, gap = [], 0
    for cell in row:
        if cell.tag not in (_q("table", "table-cell"), _q("table", "covered-table-cell")):
            continue
        # A merged range hides what its covered cells still hold.
        covered = cell.tag == _q("table", "covered-table-cell")
        text = "" if covered else " ".join(_odf_blocks(cell, budget)) or _odf_cell_value(cell)
        if not text:
            # Empty runs before content keep their width; trailing ones are dropped.
            gap += max(int(cell.get(_q("table", "number-columns-repeated"), "1") or 1), 0)
            continue
        cells += [""] * min(gap, max(_MAX_COLUMNS - len(cells), 0))
        gap = 0
        # A value past the last column is kept; only its position is lost.
        room = max(_MAX_COLUMNS - len(cells), 1)
        cells += [text] * _odf_repeat(cell, "number-columns-repeated", text, room, budget)
    line = _row(cells, budget)
    if not line:
        return []
    return [line] * _odf_repeat(row, "number-rows-repeated", line, _MAX_REPEAT, budget)


def _odf_table(table: ET.Element, budget: _Budget) -> list[str]:
    return [line for row in _odf_rows(table) for line in _odf_row(row, budget)]


def _ods_streamed(zf: "_Archive", budget: _Budget) -> list[Section]:
    """Spreadsheet sheets row by row, without holding content.xml as one tree."""
    sections: list[Section] = []
    name, rows = None, []

    def close_sheet():
        if name is not None and rows:
            sections.append((f"Sheet: {name}\n" + "\n".join(rows), None))

    for event, element in zf.stream("content.xml", frozenset([_q("table", "table-row")])):
        if event == "start" and element.tag == _q("table", "table"):
            close_sheet()
            name, rows = element.get(_q("table", "name"), ""), []
        elif event == "unit" and name is not None:
            rows += _odf_row(element, budget)
    close_sheet()
    return sections


# Annotations and notes are read separately; tracked changes hold deleted text.
_ODF_SKIP = frozenset(
    (_q("office", "annotation"), _q("presentation", "notes"), _q("text", "tracked-changes"))
)


def _odf_blocks(node: ET.Element, budget: _Budget) -> list[str]:
    lines: list[str] = []
    for child in node:
        if _odf_hidden(child):
            continue
        if child.tag in (_q("text", "p"), _q("text", "h")):
            text = _odf_inline(child, budget)
            if text.strip():
                lines.append(text)
        elif child.tag == _q("table", "table"):
            lines += _odf_table(child, budget)
        elif child.tag in _ODF_SKIP:
            continue
        else:
            lines += _odf_blocks(child, budget)
    return lines


_ODF_TEXT_ENTRY = re.compile(rb"""full-path=["'](?:content\.xml|encrypted-package)["']""")


def _odf_encrypted(manifest: bytes) -> bool:
    """Whether the text is encrypted, not only another entry such as a macro library."""
    for mark in re.finditer(rb"<[\w:]*encryption-data", manifest):
        # Only the tag before it: one regex over both takes quadratic time.
        entry = manifest[manifest.rfind(b"<", 0, mark.start()) : mark.start()]
        if _ODF_TEXT_ENTRY.search(entry):
            return True
    return False


def opendocument(path: str) -> list[Section]:
    with _Archive(path) as zf:
        manifest = "META-INF/manifest.xml"
        if zf.has(manifest) and _odf_encrypted(zf.read(manifest)):
            raise ValueError("file is password protected")
        budget = _Budget()
        if zf.has("mimetype") and zf.read("mimetype").strip().endswith(
            (b".spreadsheet", b".spreadsheet-template")
        ):
            return _ods_streamed(zf, budget)
        body = zf.xml("content.xml").find(_q("office", "body"))
        if body is None:
            return []
        sections: list[Section] = []
        sheet_doc = body.find(_q("office", "spreadsheet"))
        slides_doc = body.find(_q("office", "presentation"))
        if sheet_doc is not None:
            for table in sheet_doc.findall(_q("table", "table")):
                rows = _odf_table(table, budget)
                if rows:
                    name = table.get(_q("table", "name"), "")
                    sections.append((f"Sheet: {name}\n" + "\n".join(rows), None))
        elif slides_doc is not None:
            for number, page in enumerate(slides_doc.findall(_q("draw", "page")), 1):
                lines = _odf_blocks(page, budget)
                notes = page.find(_q("presentation", "notes"))
                if notes is not None:
                    note_lines = _odf_blocks(notes, budget)
                    if note_lines:
                        lines += ["Notes:"] + note_lines
                if lines:
                    sections.append(("\n".join(lines), number))
        else:
            lines = _odf_blocks(body, budget)
            if lines:
                sections.append(("\n".join(lines), None))
        return sections


def epub(path: str, html_text) -> list[Section]:
    """Chapters in spine order; ``html_text`` turns one XHTML document into text."""
    with _Archive(path) as zf:
        container = zf.xml("META-INF/container.xml")
        rootfile = next(container.iter(_q("container", "rootfile")), None)
        if rootfile is None or not rootfile.get("full-path"):
            raise ValueError("epub has no package document")
        # A URL like the manifest hrefs (EPUB 3.3 4.2.6.3.1), so "My%20Book.opf" names "My Book.opf".
        opf_path = posixpath.normpath(unquote(rootfile.get("full-path")).lstrip("/"))
        opf = zf.xml(opf_path)
        folder = posixpath.dirname(opf_path)
        # DRM encrypted resources; obfuscated fonts are listed too but are never in the spine.
        encrypted = set()
        if zf.has("META-INF/encryption.xml"):
            for node in zf.xml("META-INF/encryption.xml").iter():
                if node.tag.endswith("}CipherReference") and node.get("URI"):
                    encrypted.add(posixpath.normpath(unquote(node.get("URI")).lstrip("/")))
        manifest = {item.get("id"): item for item in opf.iter(_q("opf", "item")) if item.get("id")}
        sections: list[Section] = []
        # Manifest id -> first HTML item on its fallback chain; shared so each id is walked once.
        resolved = {}
        for ref in opf.iter(_q("opf", "itemref")):
            item_id, chain = ref.get("idref"), set()
            while item_id in manifest and item_id not in resolved and item_id not in chain:
                chain.add(item_id)
                if "html" in (manifest[item_id].get("media-type") or ""):
                    resolved[item_id] = manifest[item_id]
                    break
                item_id = manifest[item_id].get("fallback")
            item = resolved.get(item_id)
            resolved.update(dict.fromkeys(chain, item))
            if item is None:
                continue
            # The navigation document only repeats the chapter titles.
            if "nav" in (item.get("properties") or "").split():
                continue
            href = unquote(item.get("href", "").split("#", 1)[0])
            member = posixpath.normpath(posixpath.join(folder, href))
            if member in encrypted:
                raise ValueError("file is DRM protected")
            if not zf.has(member):
                continue
            text = html_text(zf.markup(member)).strip()
            if text:
                sections.append((text, None))
        return sections


def eml(path: str, html_text) -> list[Section]:
    with open(path, "rb") as f:
        message = email.message_from_binary_file(f, policy = email.policy.default)
    return [(_email_text(message, html_text), None)]


def _content_id(value: str) -> str:
    value = value.strip()
    if value.startswith("<") and value.endswith(">"):
        return value
    # An address header parses surrounding comments without losing domain literals.
    header = email.policy.default.header_factory("To", value)
    if not header.defects and len(header.addresses) == 1:
        return f"<{header.addresses[0].addr_spec}>"
    return value


def _email_parts(part, html_text) -> list[str]:
    """Read inline MIME bodies, respecting alternatives and related roots."""
    if part.get_content_disposition() == "attachment":
        return []
    if part.get_content_type() == "message/rfc822" and part.is_multipart():
        return [_email_text(message, html_text) for message in part.get_payload()]
    if part.get_content_maintype() == "multipart":
        children = list(part.iter_parts())
        subtype = part.get_content_subtype()
        if subtype == "related":
            if not children:
                return []
            # RFC 2387: start names the root part; otherwise use the first part.
            start = _content_id(part.get_param("start") or "")
            root = next(
                (
                    child
                    for child in children
                    if start and _content_id(child.get("Content-ID", "")) == start
                ),
                children[0],
            )
            return _email_parts(root, html_text)
        if subtype != "alternative":
            return [text for child in children for text in _email_parts(child, html_text)]
        # Plain text first; some mailers leave it empty beside a full HTML part.
        for child in sorted(children, key = lambda c: c.get_content_type() != "text/plain"):
            texts = _email_parts(child, html_text)
            if any(t.strip() for t in texts):
                return texts
        return []
    if part.get_content_type() not in ("text/plain", "text/html"):
        return []
    is_html = part.get_content_subtype() == "html"
    content = None
    # The stdlib reads an undeclared charset as ASCII (Chrome MHTML omits it), so sniff the bytes.
    if part.get_content_charset() is not None:
        try:
            content = part.get_content()
        except (LookupError, ValueError):
            pass
    if not isinstance(content, str):
        raw = part.get_payload(decode = True) or b""
        if is_html:
            return [html_text(raw)]
        from .parsers import _decode_text

        return [_decode_text(raw)]
    return [html_text(content.encode("utf-8")) if is_html else content]


def _email_text(message, html_text) -> str:
    lines = []
    for header in ("From", "To", "Cc", "Date", "Subject"):
        value = message.get(header)
        if value:
            lines.append(f"{header}: {value}")
    text = "\n\n".join(t.strip() for t in _email_parts(message, html_text) if t.strip())
    names = [part.get_filename() for part in message.iter_attachments() if part.get_filename()]
    if names:
        lines.append("Attachments: " + ", ".join(names))
    return "\n".join(lines) + "\n\n" + text.strip()


_RTF_TOKEN = re.compile(
    r"\\([a-zA-Z]{1,32})(-?\d{1,10})? ?|\\'([0-9a-fA-F]{2})|\\(.)|([{}])|[\r\n]+|([^\\{}\r\n]+)",
    re.S,
)
# Destinations whose content is never body text.
_RTF_SKIP = frozenset(
    """
    fonttbl colortbl stylesheet info pict object header headerl headerr headerf footer footerl
    footerr footerf listtable listoverridetable rsidtbl generator filetbl revtbl themedata
    colorschememapping latentstyles datastore xmlnstbl mmathpr pgdsctbl fldinst bkmkstart
    bkmkend picprop shppict nonshppict userprops docvar xform template objdata sn sv pn annotation
    xe tc
    """.split()
)
_RTF_BREAKS = {
    "par": "\n",
    "line": "\n",
    "sect": "\n\n",
    "page": "\n\n",
    "row": "\n",
    "tab": "\t",
    "cell": " | ",
    "nestcell": " | ",
    "emdash": "\u2014",
    "endash": "\u2013",
    "bullet": "\u2022",
    "lquote": "\u2018",
    "rquote": "\u2019",
    "ldblquote": "\u201c",
    "rdblquote": "\u201d",
    "enspace": " ",
    "emspace": " ",
    "qmspace": " ",
}


_RTF_MAX_DEPTH = 1000
# Font \fcharset -> code page. 1 (default) follows the document's \ansicpg.
_RTF_CHARSETS = {
    0: "cp1252",
    77: "mac_roman",
    128: "cp932",
    129: "cp949",
    130: "johab",
    134: "cp936",
    136: "cp950",
    161: "cp1253",
    162: "cp1254",
    163: "cp1258",
    177: "cp1255",
    178: "cp1256",
    186: "cp1257",
    204: "cp1251",
    222: "cp874",
    238: "cp1250",
    254: "cp437",
    255: "cp850",
}


_RTF_DOCUMENT_CHARSETS = {"mac": "mac_roman", "pc": "cp437", "pca": "cp850"}


def _rtf_codec(code_page: str) -> str | None:
    code_page = "mac_roman" if code_page == "10000" else f"cp{code_page}"
    # b"".decode() never looks the codec up.
    try:
        codecs.lookup(code_page)
    except LookupError:
        return None
    return code_page


def _rtf_font_codecs(data: str) -> dict[int, str]:
    """Font number -> codec, from each font table entry's cpg or fcharset."""
    opening = re.search(r"\{[\r\n]*\\fonttbl", data)
    if opening is None:
        return {}
    start = opening.start()
    depth, end = 0, start
    for end in range(start, min(len(data), start + 1_000_000)):
        if data[end] in "{}" and data[end - 1] != "\\":
            depth += 1 if data[end] == "{" else -1
            if depth == 0:
                break
    table = data[start:end]
    fonts = {}
    entries = list(re.finditer(r"\\f(\d+)", table))
    for entry, following in zip(entries, entries[1:] + [None]):
        segment = table[entry.end() : following.start() if following else len(table)]
        cpg = re.search(r"\\cpg(\d+)", segment)
        charset = re.search(r"\\fcharset(\d+)", segment)
        codec = _rtf_codec(cpg.group(1)) if cpg else None
        if codec is None and charset:
            codec = _RTF_CHARSETS.get(int(charset.group(1)))
        if codec:
            fonts[int(entry.group(1))] = codec
    return fonts


def rtf(path: str) -> list[Section]:
    with open(path, "rb") as f:
        data = f.read().decode("latin-1")
    if not data.lstrip().startswith("{\\rtf"):
        raise ValueError("file is not RTF")
    return [(_rtf_text(data), None)]


def _rtf_text(data: str) -> str:
    out: list[str] = []
    pending = bytearray()
    # Bytes decode in the active font's code page, else the document's.
    fonts = _rtf_font_codecs(data)
    document_codepage, default_font = "cp1252", None
    codepage = document_codepage
    stack: list[tuple[bool, int, bool, str, bool, list[str]]] = []
    skip, uc, to_skip = False, 1, 0
    in_table = False
    sink = out
    notes: list[list[str]] = []
    note_refs: list[tuple[int, int]] = []
    deleted = False  # tracked deletion
    ignorable = False
    upr = False  # the next group is \upr's ANSI branch

    def flush():
        if pending:
            sink.append(pending.decode(codepage, "replace"))
            pending.clear()

    pos = 0
    while pos < len(data):
        m = _RTF_TOKEN.match(data, pos)
        if m is None:
            pos += 1
            continue
        pos = m.end()
        word, arg, hex_byte, symbol, brace, text = m.groups()
        if brace:
            to_skip = 0
        elif to_skip > 0 and (hex_byte or text or symbol or (word and word != "bin")):
            # Fallback characters after \uN; a control word counts as one.
            if text and len(text) > to_skip:
                text, to_skip = text[to_skip:], 0
            else:
                to_skip -= len(text) if text else 1
                continue
        if brace == "{":
            flush()
            if len(stack) >= _RTF_MAX_DEPTH:
                raise ValueError("RTF groups are nested too deeply")
            stack.append((skip, uc, deleted, codepage, in_table, sink))
            ignorable = False
            if upr:
                # \upr{ANSI}{\*\ud{Unicode}}: the Unicode branch follows.
                skip, upr = True, False
        elif brace == "}":
            flush()
            skip, uc, deleted, codepage, in_table, sink = (
                stack.pop() if stack else (False, 1, False, codepage, False, out)
            )
            upr = False
        elif symbol is not None:
            if symbol == "*":
                ignorable = True
            elif skip or deleted:
                pass
            elif symbol in "\\{}":
                # Kept with the bytes before it: it can end a double-byte character.
                pending.append(ord(symbol))
            else:
                flush()
                sink.append(
                    {"~": "\u00a0", "_": "-", "-": "", "\n": "\n", "\r": "\n"}.get(symbol, symbol)
                )
        elif word is not None:
            if word == "bin":
                # Raw bytes follow; a negative length would rewind and loop forever.
                pos = min(len(data), pos + max(int(arg or 0), 0))
                continue
            if word == "ansicpg" and arg:
                document_codepage = _rtf_codec(arg) or document_codepage
                codepage = fonts.get(default_font, document_codepage)
            elif word in _RTF_DOCUMENT_CHARSETS:
                document_codepage = _RTF_DOCUMENT_CHARSETS[word]
                codepage = fonts.get(default_font, document_codepage)
            elif word == "deff" and arg:
                default_font = int(arg)
                codepage = fonts.get(default_font, document_codepage)
            elif word == "uc" and arg:
                uc = int(arg)
            elif word == "deleted":
                deleted = arg != "0"
            elif word == "upr":
                upr = True
            elif word == "ud":
                ignorable = False
            elif word == "plain":
                flush()
                deleted = False
                codepage = fonts.get(default_font, document_codepage)
            elif word == "footnote" and not skip:
                # Also {\*\footnote, as LibreOffice writes it.
                flush()
                ignorable = False
                if deleted:
                    skip = True  # the \plain in a note would end the deletion
                    continue
                sink = []
                notes.append(sink)
                continue
            if ignorable or word in _RTF_SKIP:
                skip, ignorable = True, False
                continue
            if skip:
                continue
            if word == "f" and arg:
                flush()
                codepage = fonts.get(int(arg), document_codepage)
            elif word == "u" and arg:
                flush()
                code = int(arg)
                if not deleted:
                    sink.append(chr(code + 65536 if code < 0 else code))
                to_skip = uc
            elif word in ("intbl", "pard"):
                in_table = word == "intbl"
            elif word == "chftn" and sink is out and not deleted:
                flush()
                note_refs.append((len(out), len(notes)))
                out.append("")
            elif word in _RTF_BREAKS:
                flush()
                if word in ("cell", "nestcell") and sink[-1:] == [" "]:
                    sink.pop()  # the \par that ended the cell's last paragraph
                sink.append(" " if word == "par" and in_table else _RTF_BREAKS[word])
        elif hex_byte is not None:
            if not (skip or deleted):
                pending.append(int(hex_byte, 16))
        elif text is not None and not (skip or deleted):
            # Literal 8-bit text is in the document code page, like \'hh escapes.
            pending += text.encode("latin-1")
    flush()
    bodies = [" ".join("".join(note).split()) for note in notes]
    for at, note in note_refs:
        if note < len(bodies) and bodies[note]:
            out[at] = f"[{note + 1}]"
    listed = [f"[{number}] {body}" for number, body in enumerate(bodies, 1) if body]
    if listed:
        out = ["".join(out).rstrip(), "\n\nFootnotes\n" + "\n".join(listed)]
    # \uN gives astral characters as two surrogates; pair them, and replace any left alone.
    text = "".join(out).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    # A run is tried from its first character only: one long run would take quadratic time.
    text = re.sub(r"(?<! \| )(?: \| )+\n", "\n", text)
    return re.sub(r"(?<![ \t])[ \t]+\n", "\n", text).strip()


def _compound(path: str) -> CompoundFile:
    with open(path, "rb") as f:
        data = f.read()
    try:
        return CompoundFile(data)
    except CompoundFileError as exc:
        raise ValueError(str(exc)) from exc


def _clean_control(text: str) -> str:
    return re.sub(r"[\x00-\x08\x0e-\x1f]", "", text)


def doc(path: str) -> list[Section]:
    cf = _compound(path)
    try:
        word = cf.read("WordDocument")
    except CompoundFileError as exc:
        raise ValueError("not a Word 97-2003 document") from exc
    if len(word) < 0x200 or struct.unpack_from("<H", word, 0)[0] != 0xA5EC:
        raise ValueError("not a Word 97-2003 document")
    flags = struct.unpack_from("<H", word, 0x0A)[0]
    if flags & 0x0100:
        raise ValueError("file is password protected")
    table = cf.read("1Table" if flags & 0x0200 else "0Table")

    # FibRgLw97 story lengths and FibRgFcLcb97.fcClx/lcbClx, located by the FIB's own counts.
    csw = struct.unpack_from("<H", word, 32)[0]
    lw_start = 34 + csw * 2 + 2
    cslw = struct.unpack_from("<H", word, 34 + csw * 2)[0]
    # ccpText, ccpFtn, ccpHdd, ccpMcr, ccpAtn, ccpEdn, ccpTxbx
    count = max(min(cslw, 10) - 3, 1)
    ccps = [max(n, 0) for n in struct.unpack_from(f"<{count}i", word, lw_start + 12)]
    ccps += [0] * (7 - len(ccps))
    fc_start = lw_start + cslw * 4 + 2
    fc_clx, lcb_clx = struct.unpack_from("<II", word, fc_start + 33 * 8)
    clx = table[fc_clx : fc_clx + lcb_clx]

    pos, pieces = 0, None
    while pos < len(clx):
        if clx[pos] == 0x01:  # Prc: skip its property modifiers
            pos += 3 + struct.unpack_from("<H", clx, pos + 1)[0]
        elif clx[pos] == 0x02:  # Pcdt: the piece table
            size = struct.unpack_from("<I", clx, pos + 1)[0]
            plc = clx[pos + 5 : pos + 5 + size]
            n = (len(plc) - 4) // 12
            cps = struct.unpack_from(f"<{n + 1}I", plc, 0)
            pieces = [
                (cps[i], cps[i + 1], struct.unpack_from("<I", plc, (n + 1) * 4 + i * 8 + 2)[0])
                for i in range(n)
            ]
            break
        else:
            break
    if pieces is None:
        raise ValueError("Word document has no piece table")

    # Pieces never overlap in a real file, so all text fits in the stream's bytes.
    room = [len(word)]

    def story(first: int, length: int) -> str:
        chars: list[str] = []
        for start, end, fc in pieces:
            lo, hi = max(start, first), min(end, first + length)
            if hi <= lo:
                continue
            room[0] -= hi - lo
            if room[0] < 0:
                raise ValueError("document repeats too much content")
            if fc & 0x40000000:
                offset = (fc & 0x3FFFFFFF) // 2 + (lo - start)
                chars.append(word[offset : offset + hi - lo].decode("cp1252", "replace"))
            else:
                offset = fc + 2 * (lo - start)
                raw = word[offset : offset + 2 * (hi - lo)]
                if len(raw) & 1:
                    # Corrupt piece ending mid-character: one U+FFFD.
                    raw = raw[:-1] + b"\xfd\xff"
                chars.append(raw.decode("utf-16-le", "surrogatepass"))
        text = "".join(chars).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
        return _word_text(text)

    # Stories follow the main text in this order; headers and comments are left out, as for .docx.
    starts = [sum(ccps[:i]) for i in range(len(ccps))]
    text, ftn, _hdd, _mcr, _atn, edn, txbx = range(7)
    parts = [story(0, ccps[text]), story(starts[txbx], ccps[txbx])]
    for label, kind in (("Footnotes", ftn), ("Endnotes", edn)):
        notes = story(starts[kind], ccps[kind])
        if notes:
            parts.append(f"{label}:\n{notes}")
    return [("\n\n".join(p for p in parts if p), None)]


def _word_text(raw: str) -> str:
    # Fields: keep the result (after 0x14), drop the instruction (before it).
    out, depth_in_code = [], []
    for ch in raw:
        if ch == "\x13":
            depth_in_code.append(True)
        elif ch == "\x14":
            if depth_in_code:
                depth_in_code[-1] = False
        elif ch == "\x15":
            if depth_in_code:
                depth_in_code.pop()
        elif not any(depth_in_code):
            out.append(ch)
    # A cell ends in 0x07; a row ends in one more.
    text = "".join(out).replace("\x07\x07", "\n").replace("\x07", " | ")
    text = text.translate({0x0D: "\n", 0x0B: "\n", 0x0C: "\n", 0x1E: "-", 0x1F: None})
    text = _BLANK_LINE_RUN.sub("\n\n", text)
    return _clean_control(text).strip()


def _rk(value: int) -> float:
    if value & 2:
        number = float(value >> 2 if not value & 0x80000000 else (value >> 2) - (1 << 30))
    else:
        number = struct.unpack("<d", struct.pack("<Q", (value & 0xFFFFFFFC) << 32))[0]
    return number / 100 if value & 1 else number


class _Records:
    def __init__(
        self,
        data: bytes,
        pos: int = 0,
    ):
        self.data, self.pos = data, pos

    def __iter__(self):
        data = self.data
        while self.pos + 4 <= len(data):
            kind, size = struct.unpack_from("<HH", data, self.pos)
            body = data[self.pos + 4 : self.pos + 4 + size]
            self.pos += 4 + size
            yield kind, body


def _xls_string(segments: list[bytes], seg: int, pos: int) -> tuple[str, int, int]:
    """One XLUnicodeRichExtendedString, which may continue across CONTINUE records."""

    def take(n):
        nonlocal seg, pos
        out = b""
        while n > 0:
            if pos >= len(segments[seg]):
                seg, pos = seg + 1, 0
                if seg >= len(segments):
                    raise ValueError("truncated string table")
            chunk = segments[seg][pos : pos + n]
            out += chunk
            pos += len(chunk)
            n -= len(chunk)
        return out

    if pos >= len(segments[seg]):
        seg, pos = seg + 1, 0
    count = struct.unpack("<H", take(2))[0]
    flags = take(1)[0]
    runs = struct.unpack("<H", take(2))[0] if flags & 0x08 else 0
    ext = struct.unpack("<I", take(4))[0] if flags & 0x04 else 0
    parts, wide = [], flags & 0x01
    while count > 0:
        if pos >= len(segments[seg]):
            # A continued string restates its width in the CONTINUE record's first byte.
            seg, pos = seg + 1, 0
            if seg >= len(segments):
                raise ValueError("truncated string table")
            wide = segments[seg][0] & 0x01
            pos = 1
        width = 2 if wide else 1
        avail = (len(segments[seg]) - pos) // width
        n = min(count, max(avail, 1))
        raw = segments[seg][pos : pos + n * width]
        pos += n * width
        if not parts and n == count:
            take(4 * runs + ext)
            return raw.decode("utf-16-le" if wide else "latin-1", "replace"), seg, pos
        if wide and len(raw) & 1:
            # A corrupt record can end mid-character; one U+FFFD keeps the rest aligned.
            raw = raw[:-1] + b"\xfd\xff"
        parts.append(raw if wide else raw.decode("latin-1").encode("utf-16-le"))
        count -= n
    take(4 * runs + ext)
    return b"".join(parts).decode("utf-16-le", "replace"), seg, pos


def _xls_short_string(body: bytes, pos: int, length_bytes: int) -> str:
    count = body[pos] if length_bytes == 1 else struct.unpack_from("<H", body, pos)[0]
    pos += length_bytes
    wide = body[pos] & 0x01
    pos += 1
    raw = body[pos : pos + count * (2 if wide else 1)]
    return raw.decode("utf-16-le" if wide else "latin-1", "replace")


_XLS_ERRORS = {
    0x00: "#NULL!",
    0x07: "#DIV/0!",
    0x0F: "#VALUE!",
    0x17: "#REF!",
    0x1D: "#NAME?",
    0x24: "#NUM!",
    0x2A: "#N/A",
    0x2B: "#GETTING_DATA",
}


def xls(path: str) -> list[Section]:
    cf = _compound(path)
    stream = next((name for name in ("Workbook", "Book") if cf.exists(name)), None)
    if stream is None:
        raise ValueError("not an Excel 97-2003 workbook")
    data = cf.read(stream)
    # BIFF5/7 (Excel 95) strings are CODEPAGE bytes with no BIFF8 flags byte.
    biff8 = data[4:6] != b"\x00\x05"
    codec = "cp1252"

    def short(body: bytes, pos: int, length_bytes: int) -> str:
        if biff8:
            return _xls_short_string(body, pos, length_bytes)
        count = body[pos] if length_bytes == 1 else struct.unpack_from("<H", body, pos)[0]
        start = pos + length_bytes
        return body[start : start + count].decode(codec, "replace")

    sheets: list[tuple[str, int]] = []
    strings: list[str] = []
    seen: set[int] = set()
    budget = _Budget()
    sst: list[bytes] | None = None  # SST body and its CONTINUE records
    sst_count = 0
    formats: dict[int, str] = {}
    xf_formats: list[int] = []
    date1904 = False
    for kind, body in _Records(data):
        if sst is not None and kind != 0x003C:
            seg = pos = 0
            for _ in range(sst_count):
                text, seg, pos = _xls_string(sst, seg, pos)
                strings.append(text)
            sst = None
        if kind == 0x002F:
            raise ValueError("file is password protected")
        if kind == 0x0042 and len(body) >= 2 and not biff8:  # CODEPAGE
            codec = _code_page_codec(struct.unpack_from("<H", body)[0])
        elif kind == 0x0085 and len(body) >= 8 and body[5] == 0:  # BOUNDSHEET, worksheet
            sheets.append((short(body, 6, 1), struct.unpack_from("<I", body, 0)[0]))
        elif kind == 0x00FC and len(body) >= 8:  # SST
            sst_count, sst = struct.unpack_from("<I", body, 4)[0], [body[8:]]
        elif kind == 0x003C and sst is not None:
            sst.append(body)
        elif kind == 0x041E and len(body) >= 5:  # FORMAT
            formats[struct.unpack_from("<H", body)[0]] = short(body, 2, 2 if biff8 else 1)
        elif kind == 0x00E0 and len(body) >= 4:  # XF
            xf_formats.append(struct.unpack_from("<H", body, 2)[0])
        elif kind == 0x0022 and len(body) >= 2:  # DATEMODE
            date1904 = struct.unpack_from("<H", body)[0] == 1
        elif kind == 0x000A:  # end of the workbook globals
            break

    cell_number = _CellNumbers(date1904)

    def number(value: float, xf: int) -> str:
        fmt = xf_formats[xf] if xf < len(xf_formats) else 0
        return cell_number(value, fmt, formats.get(fmt, ""))

    sections: list[Section] = []
    # BIFF cell records are a few bytes each, so 200 MB of them would hold tens of millions of
    # Python strings; the same ceiling the XML formats get from _MAX_XML_ELEMENTS.
    cell_count = 0
    for name, offset in sheets:
        cells: dict[int, dict[int, str]] = {}
        last_formula: tuple[int, int] | None = None
        # A long STRING result goes on in CONTINUE records: (cell, segments).
        string: tuple[tuple[int, int], list[bytes]] | None = None

        def put(r, c, value):
            nonlocal cell_count
            if c < _MAX_COLUMNS:
                cell_count += 1
                if cell_count > _MAX_XML_ELEMENTS:
                    raise ValueError("spreadsheet has too many cells")
                cells.setdefault(r, {})[c] = value

        def put_string():
            nonlocal string
            if string is not None:
                try:
                    text = _xls_string(string[1], 0, 0)[0] if biff8 else short(string[1][0], 0, 2)
                    put(*string[0], text)
                except (ValueError, struct.error, IndexError):
                    pass
                string = None

        depth = 0
        for kind, body in _Records(data, offset):
            if string is not None:
                if kind == 0x003C:
                    string[1].append(body)
                    continue
                put_string()
            # Embedded charts nest their own BOF/EOF inside the sheet.
            if kind == 0x0809:
                depth += 1
            elif kind == 0x000A:
                depth -= 1
                if depth <= 0:
                    break
            if len(body) < 6 and kind != 0x0207:
                continue
            if kind == 0x00FD:  # LABELSST
                r, c, _xf, i = struct.unpack_from("<HHHI", body)
                put(r, c, _shared(strings, i, seen, budget))
            elif kind == 0x0203:  # NUMBER
                r, c, xf, v = struct.unpack_from("<HHHd", body)
                put(r, c, number(v, xf))
            elif kind == 0x027E:  # RK
                r, c, xf, v = struct.unpack_from("<HHHI", body)
                put(r, c, number(_rk(v), xf))
            elif kind == 0x00BD:  # MULRK
                r, c = struct.unpack_from("<HH", body)
                for i in range((len(body) - 6) // 6):
                    xf, v = struct.unpack_from("<HI", body, 4 + i * 6)
                    put(r, c + i, number(_rk(v), xf))
            elif kind == 0x0204:  # LABEL
                r, c, _xf = struct.unpack_from("<HHH", body)
                put(r, c, short(body, 6, 2))
            elif kind == 0x0205:  # BOOLERR
                r, c, _xf, v, is_error = struct.unpack_from("<HHHBB", body)
                if not is_error:
                    put(r, c, "TRUE" if v else "FALSE")
                elif v in _XLS_ERRORS:
                    put(r, c, _XLS_ERRORS[v])
            elif kind == 0x0006 and len(body) >= 14:  # FORMULA, cached result
                r, c, xf = struct.unpack_from("<HHH", body)
                result = body[6:14]
                last_formula = None
                if result[6:8] != b"\xff\xff":
                    put(r, c, number(struct.unpack("<d", result)[0], xf))
                elif result[0] == 0:
                    last_formula = (r, c)
                elif result[0] == 1:
                    put(r, c, "TRUE" if result[2] else "FALSE")
                elif result[0] == 2 and result[2] in _XLS_ERRORS:
                    put(r, c, _XLS_ERRORS[result[2]])
            elif kind == 0x0207 and last_formula and len(body) >= 3:  # STRING after FORMULA
                string, last_formula = (last_formula, [body]), None
        put_string()
        rows = []
        for r in sorted(cells):
            row = cells[r]
            line = _row([row.get(c, "") for c in range(max(row) + 1)], budget)
            if line:
                rows.append(line)
        if rows:
            sections.append((f"Sheet: {name}\n" + "\n".join(rows), None))
    return sections


_PPT_TEXT_CHARS, _PPT_TEXT_BYTES = 0x0FA0, 0x0FA8
_PPT_TEXT_HEADER, _PPT_OUTLINE_REF = 0x0F9F, 0x0F9E
_PPT_DOCUMENT, _PPT_SLIDE, _PPT_NOTES, _PPT_NOTES_ATOM = 0x03E8, 0x03EE, 0x03F0, 0x03F1
_PPT_SLIDE_LIST, _PPT_SLIDE_PERSIST = 0x0FF0, 0x03F3
_PPT_USER_EDIT, _PPT_PERSIST_DIRECTORY = 0x0FF5, 0x1772


def _ppt_records(data: bytes, start: int, end: int):
    """(type, instance, body start, body end, is container) of the records directly in a range."""
    pos = start
    while pos + 8 <= end:
        ver_inst, kind, size = struct.unpack_from("<HHI", data, pos)
        body = pos + 8
        yield kind, ver_inst >> 4, body, min(body + size, end), ver_inst & 0x000F == 0x000F
        pos = body + size


def _ppt_walk(
    data: bytes,
    start: int,
    end: int,
    depth: int = 0,
):
    """Every record in a range, depth first, in stream order."""
    for record in _ppt_records(data, start, end):
        yield record
        if record[4] and depth < 32:
            yield from _ppt_walk(data, record[2], record[3], depth + 1)


def _ppt_text(data: bytes, kind: int, start: int, end: int) -> str:
    text = data[start:end].decode("utf-16-le" if kind == _PPT_TEXT_CHARS else "latin-1", "replace")
    return _clean_control(text.replace("\r", "\n").replace("\x0b", "\n")).strip()


def _ppt_record_at(data: bytes, offset: int | None, kind: int) -> tuple[int, int] | None:
    if offset is None or offset + 8 > len(data):
        return None
    _ver_inst, found, size = struct.unpack_from("<HHI", data, offset)
    return (offset + 8, min(offset + 8 + size, len(data))) if found == kind else None


def _ppt_current(cf: CompoundFile, data: bytes) -> tuple[dict[int, int], int] | None:
    """Returns (persist id to offset map as of the latest save, and the document's persist id);
    stale record copies are skipped via the Current User chain."""
    if not cf.exists("Current User"):
        return None
    user = cf.read("Current User")
    if len(user) < 20:
        return None
    offset = struct.unpack_from("<I", user, 16)[0]
    persist: dict[int, int] = {}
    document, seen, floor, edits = None, set(), offset, None
    while offset:
        floor = min(floor, offset)
        edit = _ppt_record_at(data, offset, _PPT_USER_EDIT)
        if edit is None or edit[1] - edit[0] < 20 or offset in seen:
            if not seen:
                return None
            # A broken link (some writers point an edit at itself): go on with the next older edit.
            if edits is None:
                edits = [
                    b - 8
                    for k, _i, b, _e, _c in _ppt_records(data, 0, len(data))
                    if k == _PPT_USER_EDIT
                ]
            offset = max((o for o in edits if o < floor), default = 0)
            continue
        seen.add(offset)
        last_edit, directory_offset, document_ref = struct.unpack_from("<III", data, edit[0] + 8)
        document = document_ref if document is None else document
        directory = _ppt_record_at(data, directory_offset, _PPT_PERSIST_DIRECTORY)
        pos, end = directory if directory else (0, 0)
        while pos + 4 <= end:
            entry = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            for i in range(entry >> 20):
                if pos + 4 > end:
                    break
                # Older edits come later in the chain and never replace newer offsets.
                persist.setdefault((entry & 0xFFFFF) + i, struct.unpack_from("<I", data, pos)[0])
                pos += 4
        offset = last_edit
    return (persist, document) if document is not None else None


def _ppt_sheet_lines(data: bytes, start: int, end: int, listed: list[str]) -> list[str]:
    """Text of a slide or notes page in shape order; placeholders point into ``listed``."""
    lines, used = [], set()
    for kind, _inst, body, stop, _container in _ppt_walk(data, start, end):
        if kind == _PPT_OUTLINE_REF and stop - body >= 4:
            index = struct.unpack_from("<I", data, body)[0]
            if index < len(listed) and index not in used:
                used.add(index)
                lines.append(listed[index])
        elif kind in (_PPT_TEXT_CHARS, _PPT_TEXT_BYTES):
            lines.append(_ppt_text(data, kind, body, stop))
    lines += [text for i, text in enumerate(listed) if i not in used]
    # "*" is the slide number field.
    return [line for line in lines if line and line != "*"]


def ppt(path: str) -> list[Section]:
    cf = _compound(path)
    try:
        data = cf.read("PowerPoint Document")
    except CompoundFileError as exc:
        raise ValueError("not a PowerPoint 97-2003 presentation") from exc
    if cf.exists("EncryptedSummary"):
        raise ValueError("file is password protected")
    current = _ppt_current(cf, data)
    document = current and _ppt_record_at(data, current[0].get(current[1]), _PPT_DOCUMENT)
    if not document:
        return _ppt_scan(data)
    persist = current[0]

    # SlideListWithText instance 0 lists slides with their placeholder text; instance 2 lists notes.
    slides: list[tuple[int, int, list[str]]] = []  # (persist id, slide id, placeholder text)
    notes_refs: list[int] = []
    for kind, inst, body, stop, _container in _ppt_records(data, *document):
        if kind != _PPT_SLIDE_LIST or inst not in (0, 2):
            continue
        for child, _i, child_body, child_stop, _c in _ppt_records(data, body, stop):
            if child == _PPT_SLIDE_PERSIST and child_stop - child_body >= 16:
                ref, _flags, _texts, slide_id = struct.unpack_from("<IIII", data, child_body)
                if inst == 0:
                    slides.append((ref, slide_id, []))
                else:
                    notes_refs.append(ref)
            elif inst == 0 and slides and child == _PPT_TEXT_HEADER:
                slides[-1][2].append("")
            elif inst == 0 and slides and child in (_PPT_TEXT_CHARS, _PPT_TEXT_BYTES):
                if not slides[-1][2]:
                    slides[-1][2].append("")
                slides[-1][2][-1] = _ppt_text(data, child, child_body, child_stop)

    notes: dict[int, list[str]] = {}
    read_notes: set[int] = set()
    for ref in notes_refs:
        offset = persist.get(ref)
        page = _ppt_record_at(data, offset, _PPT_NOTES)
        if page is None or offset in read_notes:
            continue
        read_notes.add(offset)
        atom = next(
            (r for r in _ppt_records(data, *page) if r[0] == _PPT_NOTES_ATOM and r[3] - r[2] >= 4),
            None,
        )
        lines = _ppt_sheet_lines(data, *page, [])
        if atom is not None and lines:
            notes[struct.unpack_from("<I", data, atom[2])[0]] = lines

    # A slide list can name one slide (or one slide id's notes) many times: charge the reuses.
    budget, drawn, noted = _Budget(), set(), set()
    sections: list[Section] = []
    for number, (ref, slide_id, listed) in enumerate(slides, 1):
        offset = persist.get(ref)
        slide = _ppt_record_at(data, offset, _PPT_SLIDE)
        if slide:
            if offset in drawn:
                budget.spend(slide[1] - slide[0])
            drawn.add(offset)
        lines = _ppt_sheet_lines(data, *slide, listed) if slide else [t for t in listed if t]
        if slide_id in notes:
            if slide_id in noted:
                budget.spend(sum(map(len, notes[slide_id])))
            noted.add(slide_id)
            lines += ["Notes:"] + notes[slide_id]
        if lines:
            sections.append(("\n".join(lines), number))
    return sections


def _ppt_scan(data: bytes) -> list[Section]:
    """Slide text by a linear scan, for files whose edit history cannot be followed."""
    listed: list[list[str]] = []  # slide text from SlideListWithText (instance 0)
    drawn: list[list[str]] = []  # slide text from Slide containers, for files without it
    stack: list[tuple[int, int, int]] = []  # (end, type, instance)
    pos = 0
    while pos + 8 <= len(data):
        while stack and pos >= stack[-1][0]:
            stack.pop()
        ver_inst, kind, size = struct.unpack_from("<HHI", data, pos)
        if ver_inst & 0x000F == 0x000F:  # container: descend
            stack.append((pos + 8 + size, kind, ver_inst >> 4))
            if kind == _PPT_SLIDE:
                drawn.append([])
            pos += 8
            continue
        body = data[pos + 8 : pos + 8 + size]
        pos += 8 + size
        in_list = next((inst for _end, t, inst in reversed(stack) if t == _PPT_SLIDE_LIST), None)
        if kind == _PPT_SLIDE_PERSIST and in_list == 0:
            listed.append([])
        elif kind in (_PPT_TEXT_CHARS, _PPT_TEXT_BYTES):
            text = body.decode("utf-16-le" if kind == _PPT_TEXT_CHARS else "latin-1", "replace")
            text = _clean_control(text.replace("\r", "\n").replace("\x0b", "\n")).strip()
            if not text:
                continue
            if in_list == 0 and listed:
                listed[-1].append(text)
            elif in_list is None and any(t == _PPT_SLIDE for _e, t, _i in stack) and drawn:
                drawn[-1].append(text)
    slides = listed if any(listed) else drawn
    return [("\n".join(lines), n) for n, lines in enumerate(slides, 1) if lines]


_MSG_HEADERS = (("0C1A", "From"), ("0E04", "To"), ("0E03", "Cc"), ("0037", "Subject"))


# Windows code pages Python names differently from cpNNN.
_CODE_PAGES = {
    1200: "utf-16-le",
    1201: "utf-16-be",
    20127: "ascii",
    20866: "koi8_r",
    21866: "koi8_u",
    50220: "iso2022_jp",
    50221: "iso2022_jp",
    50222: "iso2022_jp",
    51932: "euc_jp",
    51949: "euc_kr",
    52936: "hz",
    54936: "gb18030",
    65000: "utf-7",
    65001: "utf-8",
    **{28590 + n: f"iso8859_{n}" for n in range(1, 16)},
}


def _code_page_codec(code_page: int | None) -> str:
    name = _CODE_PAGES.get(code_page, f"cp{code_page}") if code_page else "cp1252"
    try:
        codecs.lookup(name)
    except LookupError:
        return "cp1252"
    return name


def _msg_props(cf: CompoundFile) -> dict[int, bytes]:
    """Fixed-size top-level properties: tag -> 8-byte value."""
    if not cf.exists("__properties_version1.0"):
        return {}
    props = cf.read("__properties_version1.0")
    return {
        struct.unpack_from("<I", props, off)[0]: props[off + 8 : off + 16]
        for off in range(32, len(props) - 15, 16)
    }


def _msg_prop(cf: CompoundFile, prefix: tuple[str, ...], prop: str, codec: str) -> str | None:
    # String8 ("001E") values are in the message code page.
    for kind, kind_codec in (("001F", "utf-16-le"), ("001E", codec)):
        name = f"__substg1.0_{prop}{kind}"
        if cf.exists(*prefix, name):
            return cf.read(*prefix, name).decode(kind_codec, "replace").rstrip("\0")
    return None


def _msg_date(props: dict[int, bytes]) -> str | None:
    for prop in (0x0039, 0x0E06):  # submit / delivery time
        value = props.get((prop << 16) | 0x0040)
        if value is None:
            continue
        ticks = struct.unpack("<Q", value)[0]
        try:
            moment = dt.datetime(1601, 1, 1) + dt.timedelta(microseconds = ticks // 10)
        except OverflowError:
            return None
        return moment.isoformat(" ", "minutes") + " UTC"
    return None


# [MS-OXRTFCP] dictionary prefill for compressed RTF.
_RTF_PREFILL = (
    b"{\\rtf1\\ansi\\mac\\deff0\\deftab720{\\fonttbl;}{\\f0\\fnil \\froman \\fswiss "
    b"\\fmodern \\fscript \\fdecor MS Sans SerifSymbolArialTimes New RomanCourier"
    b"{\\colortbl\\red0\\green0\\blue0\r\n\\par \\pard\\plain\\f0\\fs20\\b\\i\\u\\tab\\tx"
)


def _decompress_rtf(data: bytes) -> bytes:
    """PidTagRtfCompressed ([MS-OXRTFCP]) to RTF bytes."""
    if len(data) < 16:
        raise ValueError("truncated compressed RTF")
    comp_size, raw_size, magic = struct.unpack_from("<III", data)
    if raw_size > _MAX_MEMBER_BYTES:
        raise ValueError("compressed RTF body is too large")
    if magic == 0x414C454D:  # "MELA": stored uncompressed
        return data[16 : 16 + raw_size]
    if magic != 0x75465A4C:  # "LZFu"
        raise ValueError("unknown compressed RTF format")
    window = bytearray(4096)
    window[: len(_RTF_PREFILL)] = _RTF_PREFILL
    write = len(_RTF_PREFILL)
    out = bytearray()
    pos, end = 16, min(len(data), comp_size + 4)
    while pos < end:
        control = data[pos]
        pos += 1
        for bit in range(8):
            # Stop at the declared size: back-references can expand far beyond it.
            if pos >= end or len(out) >= raw_size:
                return bytes(out[:raw_size])
            if control & (1 << bit):
                if pos + 2 > end:
                    break
                ref = (data[pos] << 8) | data[pos + 1]
                pos += 2
                offset, length = ref >> 4, (ref & 0xF) + 2
                if offset == write:  # end marker
                    return bytes(out)
                for k in range(length):
                    byte = window[(offset + k) % 4096]
                    out.append(byte)
                    window[write] = byte
                    write = (write + 1) % 4096
            else:
                out.append(data[pos])
                window[write] = data[pos]
                write = (write + 1) % 4096
                pos += 1
    return bytes(out[:raw_size])


def msg(path: str, html_text) -> list[Section]:
    cf = _compound(path)
    if not any(name.lower().startswith("__substg1.0_") for name in cf.listdir()):
        raise ValueError("not an Outlook message")
    props = _msg_props(cf)
    # PidTagMessageCodepage, else PidTagInternetCodepage.
    code_page = next(
        (
            struct.unpack_from("<I", props[tag])[0]
            for tag in (0x3FFD0003, 0x3FDE0003)
            if tag in props
        ),
        None,
    )
    codec = _code_page_codec(code_page)
    headers = {
        label: (_msg_prop(cf, (), prop, codec) or "").strip() for prop, label in _MSG_HEADERS
    }
    address = (_msg_prop(cf, (), "0C1F", codec) or "").strip()
    # Exchange senders carry an X.500 path; their SMTP address is stored separately.
    if not address or address.startswith("/"):
        address = (
            _msg_prop(cf, (), "5D01", codec) or _msg_prop(cf, (), "5D02", codec) or ""
        ).strip()
    if address and not address.startswith("/") and address != headers["From"]:
        headers["From"] = f"{headers['From']} <{address}>".strip()
    headers["Date"] = _msg_date(props) or ""
    lines = [
        f"{label}: {headers[label]}"
        for label in ("From", "To", "Cc", "Date", "Subject")
        if headers[label]
    ]
    body = (_msg_prop(cf, (), "1000", codec) or "").strip()
    if not body and cf.exists("__substg1.0_10130102"):
        body = html_text(cf.read("__substg1.0_10130102"))
    if not body and (html := _msg_prop(cf, (), "1013", codec)):
        body = html_text(codecs.BOM_UTF8 + html.encode("utf-8"))
    if not body and cf.exists("__substg1.0_10090102"):
        rtf_bytes = _decompress_rtf(cf.read("__substg1.0_10090102"))
        body = _rtf_text(rtf_bytes.decode("latin-1"))
    attachments = []
    for name in cf.listdir():
        if name.lower().startswith("__attach_version1.0_"):
            label = _msg_prop(cf, (name,), "3707", codec) or _msg_prop(cf, (name,), "3704", codec)
            if label:
                attachments.append(label)
    if attachments:
        lines.append("Attachments: " + ", ".join(sorted(attachments)))
    body = (body or "").replace("\r\n", "\n").strip()
    return [("\n".join(lines) + "\n\n" + body, None)]
