# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stdlib HTML-to-Markdown (replaces GPL html2text); main_content=True scopes to article/main."""

from __future__ import annotations

import itertools
import operator
import re
import secrets
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from contextvars import ContextVar
from html.parser import HTMLParser
from urllib.parse import urlsplit

__all__ = ["SiteLinks", "html_to_markdown"]

_SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "head",
        "noscript",
        "svg",
        "math",
        "nav",
        "footer",
        # Never-rendered / form-chrome elements, not page content.
        "template",
        "dialog",
        "button",
        "select",
        "datalist",
    }
)
# The aside element is not skipped (docs use it for callouts); the main-content scoping pass excludes page-furniture asides instead
_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


def _style_hides_element(style: str) -> bool:
    """Checks display:none and visibility:hidden per declaration, so a value that merely contains none is not read as hidden"""
    lowered = style.lower()
    if "none" not in lowered and "hidden" not in lowered:
        return False
    for declaration in style.split(";"):
        prop, sep, value = declaration.partition(":")
        if not sep:
            continue
        prop = prop.strip().lower()
        # Drop any !important flag and keep the first token of the value.
        value = value.split("!", 1)[0].strip().lower()
        if prop == "display" and value == "none":
            return True
        if prop == "visibility" and value == "hidden":
            return True
    return False


def _has_role(attr_dict: dict, role: str) -> bool:
    value = attr_dict.get("role")
    return bool(value) and role in value.lower().split()


def _is_hidden_element(attr_dict: dict) -> bool:
    """Any present hidden attribute counts, even hidden=false, except until-found and tab panels, which tabbed docs ship
    hidden (Headless UI adds display:none too); aria-hidden=true and inline hiding styles count too"""
    tab_panel_shipped_hidden = False
    if "hidden" in attr_dict:
        hidden = (attr_dict["hidden"] or "").strip().lower()
        tab_panel_shipped_hidden = _has_role(attr_dict, "tabpanel")
        if hidden != "until-found" and not tab_panel_shipped_hidden:
            return True
    aria_hidden = attr_dict.get("aria-hidden")
    if aria_hidden and aria_hidden.strip().lower() == "true":
        return True
    style = attr_dict.get("style")
    return bool(style) and not tab_panel_shipped_hidden and _style_hides_element(style)


_MATH_INVISIBLE = {0x2061: " ", 0x2062: None, 0x2063: None, 0x2064: None}
_MATH_SPECIALS = re.compile(r"[{}%#&_$]")
_MATH_SCRIPTS = {"msup": "^", "msub": "_", "munder": "_"}


def _mathml_tex(tag: str, parts: list[str]) -> str:
    if tag in ("annotation-xml", "mphantom"):
        return ""
    if tag == "mtext":
        text = "".join(parts)
        return f"\\text{{{text}}}" if text.strip() else " "
    if tag == "mfrac" and len(parts) == 2:
        return f"\\frac{{{parts[0]}}}{{{parts[1]}}}"
    if tag == "msqrt":
        return f"\\sqrt{{{''.join(parts)}}}"
    if tag == "mroot" and len(parts) == 2:
        return f"\\sqrt[{parts[1]}]{{{parts[0]}}}"
    if tag in _MATH_SCRIPTS and len(parts) == 2:
        return f"{parts[0]}{_MATH_SCRIPTS[tag]}{{{parts[1]}}}"
    if tag == "mover" and len(parts) == 2:
        return f"\\overset{{{parts[1]}}}{{{parts[0]}}}"
    if tag in ("msubsup", "munderover") and len(parts) == 3:
        return f"{parts[0]}_{{{parts[1]}}}^{{{parts[2]}}}"
    if tag == "mtr":
        return " & ".join(parts)
    if tag == "mtable":
        return " \\\\ ".join(parts)
    return "".join(parts)


def _span_attr(attr_dict: dict, name: str) -> int:
    try:
        value = int(attr_dict.get(name) or 1)
    except ValueError:
        return 1
    return value if value >= 0 else 1


# set per html_to_markdown call; any renderer keeping a disclosure records it here
_DISCLOSURES_KEPT: ContextVar[list[bool] | None] = ContextVar("_DISCLOSURES_KEPT", default = None)
# on, every disclosure stays closed: the page renders exactly as before disclosures were read
_DISCLOSURES_OFF: ContextVar[bool] = ContextVar("_DISCLOSURES_OFF", default = False)


def _disclosure_targets(tag: str, attr_dict: dict) -> list[str]:
    if (
        (tag != "button" and not _has_role(attr_dict, "button"))
        or "aria-expanded" not in attr_dict
        or (attr_dict.get("aria-haspopup") or "false").strip().lower() != "false"
        or _DISCLOSURES_OFF.get()
    ):
        return []
    return (attr_dict.get("aria-controls") or "").split()


def _is_aria_heading(attr_dict: dict) -> bool:
    """Any role token counts: WAI-ARIA's first-token rule needs the full role table, so match loosely."""
    role = attr_dict.get("role")
    return bool(role) and "heading" in role.lower().split()


_ARIA_TABLE_PARTS = {
    "table": "table",
    "grid": "table",
    "treegrid": "table",
    "rowgroup": "tbody",
    "row": "tr",
    "cell": "td",
    "gridcell": "td",
    "columnheader": "th",
    "rowheader": "th",
}


def _aria_table_part(attr_dict: dict) -> str | None:
    role = attr_dict.get("role")
    if not role:
        return None
    return next(
        (_ARIA_TABLE_PARTS[r] for r in role.lower().split() if r in _ARIA_TABLE_PARTS), None
    )


# HTML5 optional end tags: a listed start tag implicitly closes an open element of the key type, else an unclosed p hidden swallows later siblings
_P_CLOSING_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "center",
        "dd",
        "details",
        "dialog",
        "dir",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hgroup",
        "hr",
        "li",
        "listing",
        "main",
        "menu",
        "nav",
        "ol",
        "p",
        "pre",
        "search",
        "section",
        "summary",
        "table",
        "ul",
    }
)
_IMPLICIT_CLOSERS: dict = {
    "p": _P_CLOSING_TAGS,
    "li": frozenset({"li"}),
    "dt": frozenset({"dt", "dd"}),
    "dd": frozenset({"dt", "dd"}),
    "tr": frozenset({"tr"}),
    "td": frozenset({"td", "th", "tr"}),
    "th": frozenset({"td", "th", "tr"}),
    "option": frozenset({"option", "optgroup"}),
    "optgroup": frozenset({"optgroup"}),
}
# a start tag outside every closer set can close nothing, so implicit-close recovery skips its scan
_ANY_IMPLICIT_CLOSER = frozenset().union(*_IMPLICIT_CLOSERS.values())


def _innermost_index(stack: list, tag: str) -> int:
    """Index of the last ``tag`` in ``stack``, else -1; searches backward from the top without copying."""
    last = len(stack) - 1
    if last >= 0 and stack[last] == tag:
        return last
    try:
        return last - operator.indexOf(reversed(stack), tag)
    except ValueError:
        return -1


# A nested container makes an inner item a descendant, so recovery must stop there.
_CLOSE_BARRIERS: dict = {
    "li": frozenset({"ul", "ol", "menu"}),
    "dt": frozenset({"dl"}),
    "dd": frozenset({"dl"}),
    "tr": frozenset({"table"}),
    "td": frozenset({"table"}),
    "th": frozenset({"table"}),
    "option": frozenset({"select", "datalist"}),
    "optgroup": frozenset({"select", "datalist"}),
}


_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "aside",
        "figure",
        "figcaption",
        "details",
        "summary",
        "dl",
        "dt",
        "dd",
    }
)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

# end tags pop through descendants only when their target is in the matching HTML parser scope
_SKIP_RECOVERY_END_TAGS = (
    frozenset(
        {
            "address",
            "applet",
            "article",
            "aside",
            "blockquote",
            "button",
            "caption",
            "center",
            "dd",
            "details",
            "dialog",
            "dir",
            "div",
            "dl",
            "dt",
            "fieldset",
            "figcaption",
            "figure",
            "footer",
            "header",
            "hgroup",
            "li",
            "listing",
            "main",
            "marquee",
            "menu",
            "nav",
            "object",
            "ol",
            "p",
            "pre",
            "search",
            "section",
            "select",
            "summary",
            "table",
            "tbody",
            "td",
            "tfoot",
            "th",
            "thead",
            "tr",
            "ul",
        }
    )
    | _HEADING_TAGS
)
_GENERIC_END_SKIP_TAGS = frozenset({"datalist"})
_SPECIAL_HTML_TAGS = _SKIP_RECOVERY_END_TAGS | frozenset(
    {
        "body",
        "colgroup",
        "form",
        "frameset",
        "head",
        "html",
        "iframe",
        "noembed",
        "noframes",
        "noscript",
        "plaintext",
        "script",
        "style",
        "template",
        "title",
        "xmp",
    }
)
_SCOPE_BARRIERS = frozenset(
    {"applet", "caption", "html", "marquee", "object", "select", "table", "td", "template", "th"}
)
_SVG_SCOPE_BARRIERS = frozenset({"foreignobject", "desc", "title"})
_MATHML_SCOPE_BARRIERS = frozenset({"mi", "mo", "mn", "ms", "mtext", "annotation-xml"})
_MATHML_TEXT_INTEGRATION_POINTS = frozenset({"mi", "mo", "mn", "ms", "mtext"})
_FOREIGN_HTML_BREAKOUT_START_TAGS = frozenset(
    {
        "b",
        "big",
        "blockquote",
        "body",
        "br",
        "center",
        "code",
        "dd",
        "div",
        "dl",
        "dt",
        "em",
        "embed",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "hr",
        "i",
        "img",
        "li",
        "listing",
        "menu",
        "meta",
        "nobr",
        "ol",
        "p",
        "pre",
        "ruby",
        "s",
        "small",
        "span",
        "strike",
        "strong",
        "sub",
        "sup",
        "table",
        "tt",
        "u",
        "ul",
        "var",
    }
)
_LIST_ITEM_SCOPE_BARRIERS = _SCOPE_BARRIERS | {"ol", "ul"}
_BUTTON_SCOPE_BARRIERS = _SCOPE_BARRIERS | {"button"}
_IMPLICIT_CLOSE_BARRIERS = {
    tag: _CLOSE_BARRIERS.get(tag, frozenset())
    | (_BUTTON_SCOPE_BARRIERS if tag in _P_CLOSING_TAGS else frozenset())
    for tag in _CLOSE_BARRIERS.keys() | _P_CLOSING_TAGS
}
_TABLE_SCOPE_BARRIERS = frozenset({"html", "table", "template"})
_TABLE_END_TAGS = frozenset({"caption", "table", "tbody", "td", "tfoot", "th", "thead", "tr"})
_TABLE_CONTEXT_END_TAGS = _TABLE_END_TAGS - {"table"}
_TABLE_ONLY_START_TAGS = _TABLE_CONTEXT_END_TAGS | {"col", "colgroup"}
_TABLE_CELL_TAGS = frozenset({"td", "th"})
_TABLE_NESTING_TAGS = _TABLE_CELL_TAGS | {"caption"}
_TABLE_SECTION_TAGS = frozenset({"tbody", "tfoot", "thead"})
_TABLE_SECTION_START_TAGS = _TABLE_SECTION_TAGS | {"caption", "col", "colgroup"}
_INDEXED_OPEN_TAGS = _SKIP_RECOVERY_END_TAGS | _SCOPE_BARRIERS
# repeated span cells use half the 16k fetch limit to leave room for text after the table
_MAX_SPAN_CHARS = 8_000
# long rowspan cells usually encode layout, so only their first row keeps the text
_MAX_REPEATED_CELL_CHARS = 200
# each scope keeps 256 characters after the page-wide budget is spent, preventing decoy starvation
_MIN_SCOPE_SPAN_CHARS = 256
_INLINE_EMPHASIS = {"strong": "**", "b": "**", "em": "*", "i": "*"}

_BLANK_LINE_RUN = re.compile(r"\n\n\n+")
_WHITESPACE_RUN = re.compile(r"\s+")
# browsers collapse only ASCII whitespace, so text indented with &nbsp; or &emsp; keeps its indent
_COLLAPSIBLE_RUN = re.compile(r"[ \t\n\r\f]+")
# a space run holding a kept Unicode space; the lookbehind starts it only at a run's first char, keeping it linear
_KEPT_SPACE_RUN = re.compile(r"(?<![^\S\n])[ \t\r\f\v]*[^\S \t\n\r\f\v][^\S\n]*")
_KEPT_SPACE = re.compile(r"[^\S \t\n\r\f\v]")
# citation lists after words use commas or en dashes; hyphens, minuses, and thousands stay exponents
_CITATION_LIST = re.compile(r"\d+(?:\s*[–,]\s*\d+)+")
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+")
_PLAIN_SUFFIXES = frozenset(
    {"st", "nd", "rd", "th", "tm", "sm", "mc", "md", "(tm)", "(sm)", "(r)", "(c)", "mr", "m.r."}
)
# French / Romance ordinals after a digit (1er, 2e, 1º, 2ª); after a letter "e" can be Euler's number
# XVe siècle, François Ier: a Roman numeral takes ordinals like a digit
_ROMAN_NUMERAL_TAIL = re.compile(r"(?<![^\W\d_])[IVXLCDM]+$")
# French superior abbreviations: Mme, Mlle, Mgr, Dr, Pr, no, St, Cie; keyed on the whole base word
_SUPERIOR_ABBREVIATIONS = {
    "M": frozenset({"me", "mes", "lle", "lles", "gr", "e", "r", "rs", "s"}),
    "D": frozenset({"r", "rs", "re", "res"}),
    "P": frozenset({"r", "rs", "re", "res"}),
    "n": frozenset({"o", "os"}),
    "N": frozenset({"o", "os"}),
    "S": frozenset({"t", "te", "ts", "tes", "r"}),
    "J": frozenset({"r"}),
    "C": frozenset({"ie", "ies"}),
}
_LAST_WORD = re.compile(r"(?<![^\W\d_])[^\W\d_]+$")


def _last_word(text: str) -> str:
    match = _LAST_WORD.search(text)
    return match.group() if match else ""


# French second / seconde (2d, 2de, 2ds, 2des) only after a 2: 10<sup>d</sup> stays a power
_SECOND_SUFFIXES = frozenset({"d", "de", "ds", "des"})
_DIGIT_ORDINAL_SUFFIXES = frozenset(
    {
        "e",
        "es",
        "er",
        "ers",
        "re",
        "res",
        "ère",
        "ères",
        "ème",
        "èmes",
        "eme",
        "emes",
        "nd",
        "nde",
        "bis",
        "ter",
        "quater",
        "quinquies",
        "am",
        "pm",
        "a.m.",
        "p.m.",
        "ndes",
        "nds",
        "º",
        "ª",
        "o",
        "a",
    }
)
_MD_DELIMITERS = "*_`"
_STRIP_MD_DELIMITERS = str.maketrans("", "", _MD_DELIMITERS)
# SiteLinks wraps same-site links in invisible \x00 markers; the base is the text before them
_SITE_LINK_MARKER_TAIL = re.compile(r"\x00[0-9a-f]+:\d+:[se]\x00$")
# parts a base lookup reads back: enough for delimiters and link markers, bounded on hostile pages
_SUP_BASE_SCAN_PARTS = 8
_SUP_BASE_SCAN_CHARS = 128
_SUP_BASE_ENDS = ")]}|）］｝"
# a caret binds one token: a signed number or one letter goes bare, anything longer in parentheses
_BARE_EXPONENT = re.compile(r"[-+−]?(?:\d+(?:[.,]\d+)?|[^\W\d_])")
# split cents: $19<sup>99</sup> is a price, not an exponent
_PRICE_TAIL = re.compile(r"(\S)\s?\d(?:[\d,.'’]|[ \u00a0\u202f]\d)*$")
# ISO 4217 codes: CHF 19<sup>95</sup> is a price like $19<sup>99</sup>
_CURRENCY_CODES = frozenset(
    (
        "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL BSD BTN "
        "BWP BYN BZD CAD CDF CHF CLP CNY COP CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD "
        "FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY "
        "KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP "
        "MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR "
        "RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP SVC STN SYP SZL THB TJS TMT TND "
        "TOP TRY TTD TWD TZS UAH UGX USD UYU UZS VED VES VND VUV WST XAF XCD XCG XOF XPF YER ZAR ZMW "
        "ZWG ZWL"
    ).split()
)
_THREE_DECIMAL_CURRENCIES = frozenset({"BHD", "IQD", "JOD", "KWD", "LYD", "OMR", "TND"})
# no minor unit: JPY 10<sup>12</sup> is a power, never cents
_ZERO_DECIMAL_CURRENCIES = frozenset(
    "BIF CLP DJF GNF ISK JPY KMF KRW PYG RWF UGX VND VUV XAF XOF XPF".split()
)
_CODE_PRICE_TAIL = re.compile(r"\b([A-Z]{3})[ \u00a0\u202f]?\d(?:[\d,.'’]|[ \u00a0\u202f]\d)*$")
# note markers that keep their plain-text form, like Wikipedia's class="reference"
_FOOTNOTE_CLASSES = frozenset({"reference", "footnote", "footnote-ref", "noteref", "fn", "cite"})
# class token parts (split on - and _) starting with these mark a note too: footnote-reference, citation
_FOOTNOTE_CLASS_PREFIXES = (
    "footnote",
    "noteref",
    "cite",
    "citation",
    "endnote",
    "fnref",
    "reference",
)
_CLASS_PART_SPLIT = re.compile(r"[-_]")
# deeper <sup> nests render as plain text: each tracked level rescans its whole suffix on close
_MAX_SUP_DEPTH = 8


def _visible_tail(text: str) -> str:
    """*text* without the emphasis/code delimiters and link markers the renderer appended."""
    while True:
        trimmed = _SITE_LINK_MARKER_TAIL.sub("", text.rstrip(_MD_DELIMITERS))
        if trimmed == text:
            return text
        text = trimmed


def _note_reference(attr_dict: dict) -> bool:
    return (
        any(
            token in _FOOTNOTE_CLASSES
            or any(
                part == "fn" or part.startswith(_FOOTNOTE_CLASS_PREFIXES)
                for part in _CLASS_PART_SPLIT.split(token)
            )
            for token in (attr_dict.get("class") or "").lower().split()
        )
        or "doc-noteref" in (attr_dict.get("role") or "").lower().split()
    )


def _sup_exponent(base: str, raw: str, shown: str, after_price: int) -> str | None:
    visible = shown.strip(_MD_DELIMITERS)
    if (
        not visible
        or "\n" in visible
        or visible[0] == "["
        # $19<sup>.99</sup> / €19<sup>,99</sup> are split cents; 10<sup>.5</sup> with no currency is a power
        or (visible[0] in ".," and after_price)
        or not any(c.isalnum() for c in visible)
        or visible.lower() in _PLAIN_SUFFIXES
        or (
            len(_last_word(base)) > 1
            and _CITATION_LIST.fullmatch(visible)
            and ("–" in visible or not _THOUSANDS.fullmatch(visible))
        )
        or (base[-1] == "2" and visible.lower() in _SECOND_SUFFIXES)
        or (
            (base[-1].isdigit() or _ROMAN_NUMERAL_TAIL.search(base))
            and visible.lower() in _DIGIT_ORDINAL_SUFFIXES
        )
        or visible in _SUPERIOR_ABBREVIATIONS.get(_last_word(base), ())
        # split cents are two digits; $2<sup>n</sup> or USD 10<sup>6</sup> stays an exponent
        or (len(visible) == after_price and visible.isdigit())
    ):
        return None
    # only the emphasis wrapping a whole exponent is renderer syntax; an inner * is an operator
    bare = _BARE_EXPONENT.fullmatch(visible) or (
        visible.startswith("(") and visible.endswith(")") and visible.count("(") == 1
    )
    return f"^{raw}" if bare else f"^({raw})"


def _raise_superscript(parts: list[str], start: int) -> None:
    before = parts[max(start - _SUP_BASE_SCAN_PARTS, 0) : start]
    # the joined tail: Word splits runs mid-word, and the citation rule reads the whole last word
    base = "".join(part[-_SUP_BASE_SCAN_CHARS:] for part in before)[-_SUP_BASE_SCAN_CHARS:]
    if not base or not (base[-1].isalnum() or base[-1] in _SUP_BASE_ENDS):
        return
    after_price = _MarkdownRenderer._after_price(before) if base[-1].isdigit() else 0
    joined = "".join(parts[start:])
    raw = joined.strip()
    exponent = _sup_exponent(base, raw, raw, after_price)
    if exponent is not None:
        parts[start:] = [exponent + joined[len(joined.rstrip()) :]]


# measured density: 0.94-1.00 for link lists, 0.13-0.90 for content headers
_HEADER_LINK_DENSITY = 0.93
# below this the ratio is noise: link lists start at 182 chars, link-dense headers stop at 93
_HEADER_MIN_CHARS = 150
# Short labels hide huge hrefs, so size the render too: content peaks at 363, link lists at 1609+.
_HEADER_MAX_RENDERED_CHARS = 800

# pages nest headers one or two deep; past this, closing a frame cannot copy an unbounded chain
_MAX_HEADER_NESTING = 8


class _HeaderFrame:
    """Buffered ``<header>`` output plus the link tally used to judge it.

    Buffering (like ``_bq_stack``) defers the decision to ``</header>``, once the
    whole subtree is known. A header no end tag closes is emitted unchanged."""

    __slots__ = (
        "depth",
        "parts",
        "heading_parts",
        "text_chars",
        "link_chars",
        "stripped",
        "rendered_chars",
        "heading_chars",
        "outer_list_depth",
        "outer_link_seq",
        "outer_cell_seq",
        "outer_in_pre",
        "outer_in_code",
        "outer_bq_depth",
        "outer_table_depth",
    )

    def __init__(
        self,
        depth: int,
        link_seq: int,
        cell_seq: int,
        in_pre: bool,
        in_code: int,
        bq_depth: int,
        list_depth: int,
        table_depth: int,
    ):
        self.depth = depth
        self.parts: list[str] = []
        # Teed, so a heading routed through a nested buffer survives.
        self.heading_parts: list[str] = []
        self.stripped: bool = False
        # Tallied on emit; re-cleaning each parent's buffer would be quadratic.
        self.rendered_chars: int = 0
        self.heading_chars: int = 0
        # Store link/cell sequence numbers, not flags, since an inner one replaces the outer in one slot
        self.outer_list_depth = list_depth
        self.outer_link_seq = link_seq
        self.outer_cell_seq = cell_seq
        self.outer_in_pre = in_pre
        self.outer_in_code = in_code
        self.outer_bq_depth = bq_depth
        self.outer_table_depth = table_depth
        # both exclude heading text: it is kept anyway, so it must not vote on dropping the rest
        self.text_chars: int = 0
        self.link_chars: int = 0

    def render(
        self,
        closed_by_own_tag: bool,
        strip: bool | None = None,
    ) -> str:
        """Returns the buffer, or only its headings when the header is link furniture; without a closing header tag, keep it whole"""
        self.stripped = False
        if not closed_by_own_tag:
            return "".join(self.parts)
        headings = "".join(self.heading_parts)
        # droppable chars only: headings survive, and blank structure _cleanup collapses must not inflate a tiny header
        droppable = self.rendered_chars - self.heading_chars
        big_enough = self.text_chars >= _HEADER_MIN_CHARS or droppable >= _HEADER_MAX_RENDERED_CHARS
        if (
            strip
            if strip is not None
            else (big_enough and self.link_chars >= _HEADER_LINK_DENSITY * self.text_chars)
        ):
            self.stripped = True
            # the closing tag's blank line lands after the heading mark pops, so terminate it here
            return headings + "\n\n" if headings.strip() else headings
        return "".join(self.parts)


class SiteLinks:
    """Same-site links as rendered, so a page too long for its budget can drop their URLs."""

    def __init__(self, page_url: str):
        self._host = urlsplit(page_url).hostname
        self._nonce = secrets.token_hex(8)
        self._marker = re.compile(rf"\x00{self._nonce}:(\d+):([se])\x00")
        self._found: dict[int, tuple[str, str]] = {}
        self._full = ""
        self._stripped = ""

    def note(self, link: str, text: str, href: str) -> str:
        try:
            parts = urlsplit(href)
        except ValueError:
            return link
        if parts.scheme not in ("", "http", "https") or parts.hostname not in (
            None,
            self._host,
        ):
            return link
        index = len(self._found)
        self._found[index] = (link, text)
        return f"\x00{self._nonce}:{index}:s\x00{link}\x00{self._nonce}:{index}:e\x00"

    def clean(self, markdown: str) -> str:
        return self._marker.sub("", markdown)

    def finish(self, markdown: str) -> str:
        self._full = self.clean(markdown)
        self._stripped = self._strip_marked(markdown)
        return self._full

    def strip(self, markdown: str) -> str:
        return self._stripped if markdown == self._full else markdown

    def _strip_marked(self, markdown: str) -> str:
        out: list[str] = []
        last = 0
        while match := self._marker.search(markdown, last):
            index, edge = int(match.group(1)), match.group(2)
            if edge != "s" or index not in self._found:
                out.append(markdown[last : match.end()])
                last = match.end()
                continue
            end_marker = f"\x00{self._nonce}:{index}:e\x00"
            end = markdown.find(end_marker, match.end())
            if end < 0:
                out.append(markdown[last : match.end()])
                last = match.end()
                continue
            link, text = self._found[index]
            rendered_link = markdown[match.end() : end]
            if rendered_link == link.replace("|", "\\|"):
                text = text.replace("|", "\\|")
            out.append(markdown[last : match.start()])
            out.append(text)
            last = end + len(end_marker)
        out.append(markdown[last:])
        return self.clean("".join(out))


class _TableFrame:
    """Outer table state suspended while a nested table is rendered."""

    __slots__ = (
        "current_row",
        "cell_parts",
        "cell_icons",
        "cell_marks",
        "in_cell",
        "cell_seq",
        "header_row_done",
        "row_has_th",
        "is_first_row",
        "cell_colspan",
        "cell_rowspan",
        "row_spans",
        "in_row",
        "outer_bq_depth",
        "parts",
    )

    def __init__(self, renderer: _MarkdownRenderer):
        self.current_row = renderer._current_row
        self.cell_parts = renderer._cell_parts
        self.cell_icons = renderer._cell_icons
        self.cell_marks = renderer._cell_marks
        self.in_cell = renderer._in_cell
        self.cell_seq = renderer._cell_seq
        self.header_row_done = renderer._header_row_done
        self.row_has_th = renderer._row_has_th
        self.is_first_row = renderer._is_first_row
        self.cell_colspan = renderer._cell_colspan
        self.cell_rowspan = renderer._cell_rowspan
        self.row_spans = renderer._row_spans
        self.in_row = renderer._in_row
        self.outer_bq_depth = len(renderer._bq_stack)
        self.parts: list[str] = []


class _TitleButtonScan:
    """Find buttons that hold their heading's whole title (``<h3><button>Question</button></h3>``, an accordion
    trigger): the heading's first visible button with text, with no visible heading text outside it. Fed the
    renderer's own tokens, so it parses exactly as the renderer does; the kept buttons render on a second pass."""

    def __init__(self) -> None:
        self.keep: set[tuple[int, int]] = set()  # HTMLParser.getpos() of each kept <button>
        self._open: list[str] = []
        self._namespaces: list[str] = []
        self._html_integration: list[bool] = []
        self._closable_open = (
            0  # open tags with an optional end tag, as _MarkdownRenderer counts them
        )
        self._muted: list[int] = []  # open-tag indices of hidden / skipped subtrees
        self._button_at: int | None = None
        self._button_frame: list | None = None  # heading whose candidate is the open button
        # visible text outside any button, counted so a heading reads "text since I opened" in O(1)
        self._text_seq = 0
        # per open heading: [open-tag index, candidate position or None, candidate has text, _text_seq at open]
        self._headings: list[list] = []

    def starttag(
        self, tag: str, attr_dict: dict, pos: tuple[int, int], hidden: bool, aria_heading: bool
    ) -> None:
        """``hidden`` / ``aria_heading`` are the renderer's ``_is_hidden_element`` / ``_is_aria_heading`` results."""
        namespaces = self._namespaces
        if namespaces and namespaces[-1] != "html":
            self._prepare_foreign_html_start(tag, attr_dict)
        if self._closable_open and tag in _ANY_IMPLICIT_CLOSER:
            self._close_implicit(tag)
        if tag in _VOID_TAGS:
            return
        # _next_namespace's HTML-parent branch, inlined; an HTML element is never an integration point
        if not namespaces or namespaces[-1] == "html":
            namespace = "svg" if tag == "svg" else "math" if tag == "math" else "html"
        else:
            namespace = self._next_namespace(tag)
        integration = namespace != "html" and self._is_html_integration_point(
            tag, namespace, attr_dict
        )
        self._open.append(tag)
        namespaces.append(namespace)
        self._html_integration.append(integration)
        if tag in _IMPLICIT_CLOSERS:
            self._closable_open += 1
        index = len(self._open) - 1
        if hidden or (tag in _SKIP_TAGS and tag != "button"):
            self._muted.append(index)
        if tag in _HEADING_TAGS or tag == "th" or aria_heading:
            self._headings.append([index, None, False, self._text_seq])
        elif tag == "button" and self._button_at is None:
            self._button_at = index
            frame = self._headings[-1] if self._headings else None
            if frame is not None and frame[1] is None and not self._muted:
                frame[1] = pos
                self._button_frame = frame

    def endtag(self, tag: str) -> None:
        i = _innermost_index(self._open, tag)
        if i >= 0:
            self._pop_to(i)

    def data(self, data: str) -> None:
        if self._muted or not data.strip():
            return
        if self._button_at is None:
            self._text_seq += 1
        elif self._button_frame is not None:
            self._button_frame[2] = True

    def finish(self) -> None:
        # a page cut inside a heading (the fetch cap) still keeps its title
        self._close_headings(0)

    def _next_namespace(self, tag: str) -> str:
        if not self._namespaces or self._namespaces[-1] == "html":
            return "svg" if tag == "svg" else "math" if tag == "math" else "html"
        if self._html_integration[-1] and not (
            self._namespaces[-1] == "math" and tag in {"mglyph", "malignmark"}
        ):
            return "svg" if tag == "svg" else "math" if tag == "math" else "html"
        return self._namespaces[-1]

    @staticmethod
    def _is_html_integration_point(tag: str, namespace: str, attrs: dict) -> bool:
        if namespace == "svg":
            return tag in _SVG_SCOPE_BARRIERS
        if namespace != "math":
            return False
        if tag in _MATHML_TEXT_INTEGRATION_POINTS:
            return True
        encoding = (attrs.get("encoding") or "").strip().lower()
        return tag == "annotation-xml" and encoding in {"text/html", "application/xhtml+xml"}

    def _prepare_foreign_html_start(self, tag: str, attrs: dict) -> None:
        if not self._open or self._namespaces[-1] == "html":
            return
        if tag not in _FOREIGN_HTML_BREAKOUT_START_TAGS and not (
            tag == "font" and any(name in attrs for name in {"color", "face", "size"})
        ):
            return
        for i in range(len(self._open) - 1, -1, -1):
            if self._namespaces[i] == "html" or self._html_integration[i]:
                self._pop_to(i + 1)
                return
        self._pop_to(0)

    def _close_implicit(self, tag: str) -> None:
        """The renderer's optional-end-tag recovery (``_MarkdownRenderer._close_implicit``), so both see one tree."""
        if not self._closable_open:
            return
        barriers = _IMPLICIT_CLOSE_BARRIERS.get(tag, frozenset())
        while True:
            close_at = None
            for i in range(len(self._open) - 1, -1, -1):
                name = self._open[i]
                if tag in _IMPLICIT_CLOSERS.get(name, ()):
                    close_at = i
                    break
                if name in barriers:
                    break
            if close_at is None:
                return
            self._pop_to(close_at)

    def _pop_to(self, i: int) -> None:
        if self._button_at is not None and self._button_at >= i:
            self._button_at = None
            # an icon-only control releases the slot for the trigger after it
            if self._button_frame is not None and not self._button_frame[2]:
                self._button_frame[1] = None
            self._button_frame = None
        while self._muted and self._muted[-1] >= i:
            self._muted.pop()
        if self._headings and self._headings[-1][0] >= i:
            self._close_headings(i)
        if self._closable_open:
            self._closable_open -= sum(1 for name in self._open[i:] if name in _IMPLICIT_CLOSERS)
        del self._open[i:]
        del self._namespaces[i:]
        del self._html_integration[i:]

    def _close_headings(self, i: int) -> None:
        while self._headings and self._headings[-1][0] >= i:
            _, button, has_text, seq = self._headings.pop()
            if button is not None and has_text and self._text_seq == seq:
                self.keep.add(button)


# (len, hash) of recent pages -> their title buttons, so main-content passes over one page scan it once
_TITLE_BUTTON_CACHE: dict[tuple[int, int, bool], frozenset[tuple[int, int]]] = {}
_TITLE_BUTTON_CACHE_SIZE = 4
_TabLabels = tuple[dict[str, str], dict[str, str], dict[tuple[int, int], str]]
_TAB_LABEL_CACHE: dict[tuple[int, int], _TabLabels] = {}
_MAX_TAB_LABEL_CHARS = 80
# what the renderer skips, except buttons, which sphinx-tabs uses as tabs
_TAB_LABEL_SKIP = _SKIP_TAGS - {"button"}
_TAB_PANEL = re.compile(r"tabpanel", re.IGNORECASE)
_TAB_PANEL_PAIRING = re.compile(r"aria-labelledby|aria-controls|tablist", re.IGNORECASE)


class _TabLabelScan(HTMLParser):
    """Tab text by id for aria-labelledby; panel_labels by panel id for a tab's aria-controls; order_labels by panel
    start-tag position for Headless UI and Docusaurus, which pair panels with tabs only by order and may have no ids."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs = True)
        self.labels: dict[str, str] = {}
        self.panel_labels: dict[str, str] = {}
        self.order_labels: dict[tuple[int, int], str] = {}
        self._slot_labels: list[str] = []
        self._tab_slot = -1
        self._open: list[str] = []
        # per-tag _open indices, so an end tag that matches nothing costs O(1) rather than a stack walk
        self._open_at: dict[str, list[int]] = {}
        self._muted_at = -1  # _open index of the outermost skipped or hidden element
        self._tab_at = -1  # _open index of the tab being read
        self._tab_id = ""
        self._tab_controls = ""
        self._tab_selected = False
        self._selected_panels: set[str] = set()
        self._parts: list[str] = []
        self._list_at = -1  # _open index of the tablist being read
        self._list_tabs: list[int] = []
        self._list_explicit = False
        self._closed_list: tuple[int, list[int]] | None = None
        # (wrapper _open index, tab slots, (panel position, has aria-labelledby)), innermost last
        self._groups: list[tuple[int, list[int], list[tuple[tuple[int, int], bool]]]] = []

    def _finish_tab(self) -> None:
        # capped here too, so joining many long labels per panel stays linear
        label = " ".join("".join(self._parts).split())[:_MAX_TAB_LABEL_CHARS]
        if label and self._tab_id:
            self.labels.setdefault(self._tab_id, label)
        if self._tab_slot >= 0:
            self._slot_labels[self._tab_slot] = label
        # a panel several tabs control shows the selected one's content; with none selected it is ambiguous
        for panel_id in self._tab_controls.split():
            if panel_id in self._selected_panels:
                continue
            if self._tab_selected:
                self._selected_panels.add(panel_id)
                self.panel_labels[panel_id] = label
            else:
                self.panel_labels[panel_id] = "" if panel_id in self.panel_labels else label
        self._tab_at = -1
        self._tab_slot = -1
        self._parts = []

    def _pop_to(self, i: int) -> None:
        if 0 <= self._tab_at and i <= self._tab_at:
            self._finish_tab()
        if 0 <= self._list_at and i <= self._list_at:
            if not self._list_explicit:
                self._closed_list = (self._list_at, self._list_tabs)
            self._list_at = -1
        if self._closed_list and i < self._closed_list[0]:
            self._closed_list = None
        while self._groups and self._groups[-1][0] >= i:
            self._finish_group()
        for tag in self._open[i:]:
            self._open_at[tag].pop()
        del self._open[i:]
        if self._muted_at >= i:
            self._muted_at = -1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # an omitted </li> or </p> ends the element at a sibling that closes it, a tab included
        while self._open and tag in _IMPLICIT_CLOSERS.get(self._open[-1], ()):
            self._pop_to(len(self._open) - 1)
        # order-paired panels live in the element right after the tablist
        if self._closed_list:
            if tag not in _VOID_TAGS:
                self._groups.append((len(self._open), self._closed_list[1], []))
            self._closed_list = None
        attr_dict = dict(attrs)
        if tag in _VOID_TAGS:
            # a void tab still takes its slot
            if self._take_slot(attr_dict, len(self._open) - 1):
                self._start_tab(attr_dict, len(self._open))
                self._finish_tab()
            return
        self._open_at.setdefault(tag, []).append(len(self._open))
        self._open.append(tag)
        if self._muted_at < 0 and (tag in _TAB_LABEL_SKIP or _is_hidden_element(attr_dict)):
            self._muted_at = len(self._open) - 1
        if self._list_at < 0 and _has_role(attr_dict, "tablist"):
            self._list_at = len(self._open) - 1
            self._list_tabs = []
            self._list_explicit = False
        if self._take_slot(attr_dict, len(self._open) - 2):
            self._start_tab(attr_dict, len(self._open) - 1)

    def _start_tab(self, attr_dict: dict, at: int) -> None:
        self._tab_at = at
        self._tab_slot = self._list_tabs[-1] if self._list_at >= 0 and self._list_tabs else -1
        self._tab_id = attr_dict.get("id") or ""
        self._tab_controls = attr_dict.get("aria-controls") or ""
        self._tab_selected = (attr_dict.get("aria-selected") or "").strip().lower() == "true"

    def _take_slot(self, attr_dict: dict, parent: int) -> bool:
        """Count a tab in the open tablist, or a panel in the innermost group's wrapper; True for a tab to read."""
        if self._tab_at >= 0:
            return False
        if _has_role(attr_dict, "tab"):
            if self._list_at >= 0:
                self._list_tabs.append(len(self._slot_labels))
                self._slot_labels.append("")
                self._list_explicit |= bool((attr_dict.get("aria-controls") or "").strip())
            return True
        if self._groups and self._groups[-1][0] == parent and _has_role(attr_dict, "tabpanel"):
            linked = bool((attr_dict.get("aria-labelledby") or "").strip())
            self._groups[-1][2].append((self.getpos(), linked))
        return False

    def _finish_group(self) -> None:
        _, slots, panels = self._groups.pop()
        # order pairs only when every tab has its panel (else labels after a gap shift) and no panel names its tab
        if len(panels) == len(slots) and not any(linked for _, linked in panels):
            for slot, (pos, _) in zip(slots, panels):
                if self._slot_labels[slot]:
                    self.order_labels[pos] = self._slot_labels[slot]

    def handle_endtag(self, tag: str) -> None:
        # stray end tags, and the </img> HTMLParser sends after <img/>, match nothing and are ignored
        positions = self._open_at.get(tag)
        if positions:
            self._pop_to(positions[-1])

    def handle_data(self, data: str) -> None:
        if self._tab_at >= 0 and self._muted_at < 0 and len(self._parts) < 64:
            self._parts.append(data)

    def close(self) -> None:
        super().close()
        while self._groups:
            self._finish_group()


def _tab_labels(source_html: str, key: tuple[int, int]) -> _TabLabels:
    labels = _TAB_LABEL_CACHE.get(key)
    if labels is None:
        labels = ({}, {}, {})
        if _TAB_PANEL.search(source_html) and _TAB_PANEL_PAIRING.search(source_html):
            scan = _TabLabelScan()
            scan.feed(source_html)
            scan.close()
            labels = (scan.labels, scan.panel_labels, scan.order_labels)
        if len(_TAB_LABEL_CACHE) >= _TITLE_BUTTON_CACHE_SIZE:
            _TAB_LABEL_CACHE.clear()
        _TAB_LABEL_CACHE[key] = labels
    return labels


class _MarkdownRenderer(HTMLParser):
    """HTMLParser subclass that emits Markdown tokens into a list.

    ``scope_tags`` restricts emission to the subtree(s) of the given tags
    (e.g. ``{"article"}``): outside them every handler is a no-op, which is
    how the readability-style main-content pass drops page furniture.
    """

    def __init__(
        self,
        scope_tags: frozenset[str] | None = None,
        strip_header: bool = False,
        span_char_limit: int = _MAX_SPAN_CHARS,
        header_decisions: list[bool] | None = None,
        site_links: SiteLinks | None = None,
        page_span_limit: int | None = None,
    ):
        # charrefs must decode inside their text run: decoded apart, they left <pre> and gained a stray ';' (#17199)
        super().__init__(convert_charrefs = True)
        self._record: list | None = None
        # parser positions of buttons that carry their heading title, found by _TitleButtonScan
        self.title_buttons: frozenset[tuple[int, int]] = frozenset()
        self.tab_labels: dict[str, str] = {}  # tab id -> its text, from _TabLabelScan
        self.panel_labels: dict[str, str] = {}
        self.order_labels: dict[tuple[int, int], str] = {}
        self._disclosure_panels: set[str] = set()
        self.scope_hid_disclosure = False
        self.disclosure_kept = False
        self._title_scan: _TitleButtonScan | None = None
        self._site_links = site_links
        self._out: list[str] = []
        self._skip_tags: list[str] = []
        # tag indices in _skip_tags avoid rescanning the stack for end tags
        self._skip_at: dict[str, list[int]] = {}
        self._skip_ns_at: dict[tuple[str, str], list[int]] = {}
        self._skip_namespaces: list[str] = []
        self._skip_html_at: list[int] = []
        self._skip_html_integration: list[bool] = []
        self._form_pointer: bool = False
        # one list per skipped element of the formula being read: the TeX of its children so far
        self._math: list[list[str]] | None = None
        self._math_tex: str = ""
        self._math_tex_at: int = -1
        self._math_block: bool = False

        self._scope_tags = scope_tags
        self._scope_depth: int = 0

        # one boundary per top-level scope element, so a swarm of tiny cards cannot clear the gate
        self.scope_segments: list[str] = []
        self._scope_seg_start: int | None = None
        self.scope_starts: list[tuple[int, int]] = []
        self.h1_starts: list[tuple[int, int]] = []

        # open non-void tags plus hidden-start indices, so an omitted </p>/</li> cannot leave the renderer stuck hidden
        self._open_tags: list[str] = []
        self._open_serials: list[int] = []
        self._next_serial: int = 0
        # tag indices in _open_tags keep scoped end-tag recovery at constant time
        self._open_at: dict[str, list[int]] = {}
        # zero avoids scanning when no tags can close implicitly
        self._closable_open: int = 0
        self._hidden_marks: list[int] = []

        # innermost <header> buffers; empty unless strip_header
        self._strip_header = strip_header
        self._header_stack: list[_HeaderFrame] = []
        self.header_decisions: list[bool] = []
        self._header_decisions = header_decisions
        # furniture chars removed, so a candidate is sized as the page wrote it
        self._dropped_chars: int = 0
        self._seg_dropped_start: int = 0
        self.scope_dropped: list[int] = []
        # Track heading text per segment: role="heading", hgroup and linked h1 render as prose ATX misses
        self._seg_heading_texts: list[str] = []
        self.scope_heading_prose: list[int] = []
        self.scope_signatures: list[tuple] = []
        self._scope_sig: tuple = ()
        # Open-tag indices of headings, unwound with _hidden_marks.
        self._heading_marks: list[int] = []

        self._link_href: str | None = None
        self._link_text_parts: list[str] = []
        self._in_link: bool = False
        self._link_depth: int = -1
        self._link_seq: int = 0
        # a link wrapping a heading emits after the mark pops, so the tee is told to treat it so
        self._link_had_heading: bool = False
        self._link_heading_parts: list[str] = []
        self._emit_as_heading: bool = False
        self._replaying: bool = False
        # Credited only at </a> or a nested <a>: an <a> left open adopts body prose, which is not furniture.
        self._link_header_chars: int = 0
        self._link_open_state: tuple = ()
        self._closed_link_for: bool = False

        self._list_stack: list[str] = []  # "ul" or "ol"
        self._ol_counter: list[int] = []
        # Just emitted a list marker: a block opening the item (loose <li><p>) stays on the marker line.
        self._li_marker_pending: bool = False

        self._in_table: bool = False
        self._aria_table_at: list[tuple[int, str]] = []
        self._row_link: str | None = None
        self._current_row: list[str] = []
        self._cell_parts: list[str] = []
        # None stands for a kept button, so that its text and the icons join in the order of the page
        self._cell_icons: list[list[str] | None] = []
        self._cell_marks: int = 0
        self._svg_title: list[str] | None = None
        self._in_cell: bool = False
        self._cell_seq: int = 0
        self._next_cell_seq: int = 0
        self._header_row_done: bool = False
        self._row_has_th: bool = False
        self._is_first_row: bool = False
        self._cell_colspan: int = 1
        self._cell_rowspan: int = 1
        self._row_spans: dict[int, tuple[str, int]] = {}
        self._table_stack: list[_TableFrame] = []
        self._span_chars: int = 0
        self._has_generated_spans: bool = False
        self._span_char_limit: int = min(_MAX_SPAN_CHARS, max(0, span_char_limit))
        self._scope_span_limit: int = self._span_char_limit
        self._page_span_left: int | None = page_span_limit
        self._in_row: bool = False

        self._in_pre: bool = False
        self._pre_parts: list[str] = []
        # Depth, not a flag: nested <code> opens two spans and each </code> owes a backtick.
        self._inline_code_depth: int = 0

        # Blockquote state: stack of buffers so nested blockquotes get the right ">" depth.
        self._bq_stack: list[list[str]] = []

        # per open <sup>: its _open_tags index, then (output list, start), the (copy, start) pairs that tee the
        # same text, the base text and whether a currency amount precedes it
        self._sup_starts: list[
            tuple[int, tuple[list[str], int, list[tuple[list[str], int]], str, int] | None]
        ] = []

    def _nested_buffer_open(self, frame: _HeaderFrame) -> bool:
        """An enclosing buffer opened before the header must not capture the frame's content."""
        if self._in_link:
            return self._link_seq != frame.outer_link_seq
        if self._in_cell:
            return self._cell_seq != frame.outer_cell_seq
        if self._in_pre:
            return not frame.outer_in_pre
        if self._table_stack and self._table_depth() > frame.outer_table_depth:
            return True
        return len(self._bq_stack) > frame.outer_bq_depth

    def _emit(self, text: str) -> None:
        if text:
            self._li_marker_pending = False
        frame = self._header_stack[-1] if self._header_stack else None
        # outside header frames and headings no tee or tally below applies: only the routing does
        if frame is None and not self._heading_marks and not self._emit_as_heading:
            self._emit_target().append(text)
            return
        # Tee wherever text routes; a link inside the frame arrives twice, so tee only its formatted form
        in_nested_link = (
            self._in_link and self._link_seq != frame.outer_link_seq if frame else False
        )
        # replays never tee: the text was teed on the way in, and _finish_link re-arms the tee itself
        as_heading = (
            self._heading_marks and not in_nested_link and not self._replaying
        ) or self._emit_as_heading
        # clean() is pure and only a header frame reads measured
        measured = (
            self._site_links.clean(text)
            if frame is not None and self._site_links is not None
            else text
        )
        if frame is not None:
            measured = _fold_kept_spaces(measured)
        if frame is not None and as_heading:
            frame.heading_parts.append(text)
            frame.heading_chars += len(measured.strip())
        # for the eligibility gate, frame or not; link text waits for _finish_link to count once
        if not self._replaying and (
            (self._heading_marks and not self._in_link) or self._emit_as_heading
        ):
            self._seg_heading_texts.append(text)
        nested_open = self._nested_buffer_open(frame) if frame is not None else False
        # Tally once, on the emit reaching the frame; counting again on flush doubled it.
        if frame is not None and not nested_open:
            frame.rendered_chars += len(measured.strip())
        elif self._in_link and self._heading_marks:
            self._link_heading_parts.append(text)
        self._emit_target().append(text)

    def _emit_target(self) -> list[str]:
        frame = self._header_stack[-1] if self._header_stack else None
        if frame is not None and not self._nested_buffer_open(frame):
            return frame.parts
        if self._in_link:
            return self._link_text_parts
        if self._in_cell:
            return self._cell_parts
        if self._in_pre:
            return self._pre_parts
        if self._table_stack and len(self._bq_stack) <= self._table_stack[-1].outer_bq_depth:
            return self._table_stack[-1].parts
        if self._bq_stack:
            return self._bq_stack[-1]
        return self._out

    def _sup_base(self, target: list[str]) -> str:
        """The visible text a <sup> raises (base = its last character), or "" when none: after whitespace or
        sentence punctuation it is a footnote marker (``fact.<sup>1</sup>``,
        ``<a href="#fn1"><sup>1</sup></a>``) or a fraction numerator (``<sup>1</sup>&frasl;``)."""
        for part in itertools.islice(reversed(target), _SUP_BASE_SCAN_PARTS):
            part = part[-_SUP_BASE_SCAN_CHARS:]
            part = _visible_tail(part)
            if part:
                base = part[-1]
                return part if base.isalnum() or base in _SUP_BASE_ENDS else ""
        return ""

    @staticmethod
    def _after_price(target: list[str]) -> int:
        """Digits of the minor unit when *target* ends in a currency amount ($19 -> 2, KWD 19 -> 3), else 0."""
        context = _visible_tail("".join(p[-40:] for p in target[-8:])[-40:])
        context = context.translate(_STRIP_MD_DELIMITERS)
        price = _PRICE_TAIL.search(context)
        # any Unicode currency sign (Sc): $, €, ₺, ₱, ...; or an ISO code: CHF 19
        if price and unicodedata.category(price.group(1)) == "Sc":
            # ₫ ₲ ₩ have no minor unit (¥ is shared with two-decimal CNY, so it stays 2)
            return 0 if price.group(1) in "₫₲₩" else 2
        code = _CODE_PRICE_TAIL.search(context)
        if (
            not code
            or code.group(1) not in _CURRENCY_CODES
            or code.group(1) in _ZERO_DECIMAL_CURRENCIES
        ):
            return 0
        return 3 if code.group(1) in _THREE_DECIMAL_CURRENCIES else 2

    def _sup_copies(self) -> list[tuple[list[str], int]]:
        copies = [self._link_heading_parts, self._seg_heading_texts]
        if self._header_stack:
            copies.append(self._header_stack[-1].heading_parts)
        return [(copy, len(copy)) for copy in copies]

    def _finish_sup(self, opened) -> None:
        if opened is None or opened[0] is not self._emit_target():
            return
        target, start, copies, base, after_price = opened
        joined = "".join(target[start:])
        raw = joined.strip()
        shown = self._site_links.clean(raw) if self._site_links is not None else raw
        exponent = _sup_exponent(base, raw, shown, after_price)
        if exponent is None:
            return
        exponent += joined[len(joined.rstrip()) :]
        target[start:] = [exponent]
        # headings are teed into these copies; a stale one renders "E=mc2" or skews the prose gate
        for copy, copy_start in copies:
            if "".join(copy[copy_start:]) == joined:
                copy[copy_start:] = [exponent]

    def _seg_heading_prose(self) -> int:
        """Heading characters in this segment that the gate would otherwise read as
        body prose. ATX headings carry their own ``#`` here and so score zero."""
        text = "".join(self._seg_heading_texts)
        if self._site_links is not None:
            text = self._site_links.clean(text)
        return _visible_chars(text)

    def _drain_pre(self) -> None:
        """Emit the open ``<pre>`` and empty it, so a late ``</pre>`` cannot replay
        it outside a stripped header and push the article past the fetch cap."""
        raw = "".join(self._pre_parts)
        self._in_pre = False
        self._pre_parts = []
        fence = _fence_for(raw)
        self._emit_replay(f"\n\n{fence}\n{raw}\n{fence}\n\n")

    def _drain_blockquote(self) -> None:
        """Pop the innermost quote and emit it prefixed; flush_pending re-nests it instead."""
        prefixed = self._prefix_blockquote("".join(self._bq_stack.pop()))
        if prefixed:
            self._emit_replay("\n\n" + prefixed + "\n\n")

    def _emit_replay(self, text: str) -> None:
        """Flushed buffer output is not teed again; the raw text was teed on entry."""
        was, self._replaying = self._replaying, True
        try:
            self._emit(text)
        finally:
            self._replaying = was

    def _prefix_blockquote(self, content: str) -> str:
        """Prefix every line of *content* with ``> ``."""
        # A run is tried from its first character only: one long run would take quadratic time.
        content = re.sub(r"(?<![ \t])[ \t]+$", "", content, flags = re.MULTILINE)
        content = _BLANK_LINE_RUN.sub("\n\n", content).strip()
        if not content:
            return ""
        lines = content.split("\n")
        prefixed: list[str] = []
        for line in lines:
            if line.strip():
                prefixed.append("> " + line)
            else:
                prefixed.append(">")
        return "\n".join(prefixed)

    # Table helpers: flush open cells/rows so omitted </td>/</tr> don't lose data.
    def _table_depth(self) -> int:
        return len(self._table_stack) + int(self._in_table)

    def _start_table(self) -> None:
        if self._in_table:
            self._table_stack.append(_TableFrame(self))
        self._in_table = True
        self._current_row = []
        self._cell_parts = []
        self._cell_icons = []
        self._cell_marks = 0
        self._in_cell = False
        self._header_row_done = False
        self._row_has_th = False
        self._is_first_row = True
        self._cell_colspan = 1
        self._cell_rowspan = 1
        self._row_spans = {}
        self._in_row = False
        self._emit("\n\n")

    def _finish_table(self) -> None:
        self._finish_cell()
        self._finish_row()
        self._row_spans = {}
        self._emit("\n")
        if not self._table_stack:
            self._in_table = False
            return

        frame = self._table_stack.pop()
        nested = "".join(frame.parts)
        self._current_row = frame.current_row
        self._cell_parts = frame.cell_parts
        self._cell_icons = frame.cell_icons
        self._cell_marks = frame.cell_marks
        self._in_cell = frame.in_cell
        self._cell_seq = frame.cell_seq
        self._header_row_done = frame.header_row_done
        self._row_has_th = frame.row_has_th
        self._is_first_row = frame.is_first_row
        self._cell_colspan = frame.cell_colspan
        self._cell_rowspan = frame.cell_rowspan
        self._row_spans = frame.row_spans
        self._in_row = frame.in_row
        self._in_table = True
        self._emit_replay(nested)

    def _finish_cell(self) -> None:
        if not self._in_cell:
            return
        self._in_cell = False
        cell_text = "".join(self._cell_parts).strip().replace("\n", " ")
        # an empty <i role="img"> leaves only its emphasis markers; keep any literal * footnote
        named_by_button = None in self._cell_icons
        if self._cell_icons and (named_by_button or not cell_text.strip("*")):
            labels = (
                cell_text if icon is None else _COLLAPSIBLE_RUN.sub(" ", "".join(icon)).strip()
                for icon in self._cell_icons
            )
            label = " ".join(filter(None, labels))
            if named_by_button:
                cell_text = label
            elif label:
                cell_text = label + "*" * max(0, len(cell_text) - self._cell_marks)
        if not self._table_stack:
            cell_text = cell_text.replace("|", "\\|")
        self._cell_parts = []
        self._fill_spanned_cells(0)
        col = len(self._current_row)
        self._current_row.append(cell_text)
        if self._span_chars >= self._span_char_limit:
            return
        outer_cells = sum(frame.in_cell for frame in self._table_stack)
        extra_col_cost = 9 + 2 * outer_cells if not self._header_row_done else 3 + outer_cells
        # a nested table flattens and drops empty cells, so its colspan padding would only spend budget
        extra_cols = (
            0
            if self._table_stack
            else min(
                self._cell_colspan - 1,
                (self._span_char_limit - self._span_chars) // extra_col_cost,
            )
        )
        self._current_row.extend([""] * extra_cols)
        generated = extra_col_cost * extra_cols
        self._span_chars += generated
        self._has_generated_spans |= bool(extra_cols)
        if self._cell_rowspan > 1:
            repeated = cell_text if self._visible_len(cell_text) <= _MAX_REPEATED_CELL_CHARS else ""
            for i in range(extra_cols + 1):
                self._row_spans[col + i] = (repeated if i == 0 else "", self._cell_rowspan)

    def _visible_len(self, text: str) -> int:
        # site-link markers vanish from the output, so they must not spend the span budget
        if self._site_links is not None:
            text = self._site_links.clean(text)
        # budgets assume four ASCII chars per token; a CJK char is about one token
        return len(text) + 3 * sum(not ch.isascii() for ch in text)

    def _fill_spanned_cells(self, width: int) -> None:
        outer_cells = sum(frame.in_cell for frame in self._table_stack)
        while self._span_chars < self._span_char_limit and (
            len(self._current_row) < width or len(self._current_row) in self._row_spans
        ):
            span = self._row_spans.get(len(self._current_row))
            text = span[0] if span else ""
            cost = self._visible_len(text) + 3 + (text.count("|") + 1) * outer_cells
            if self._span_chars + cost > self._span_char_limit:
                self._span_chars = self._span_char_limit
                break
            self._current_row.append(text)
            self._span_chars += cost
            self._has_generated_spans = True

    def _finish_row(self) -> None:
        in_row, self._in_row = self._in_row, False
        if not self._current_row and not (in_row and self._row_spans):
            return
        if not self._current_row:
            # a wholly generated row also adds its opening pipe, newline, and enclosing quote prefixes
            row_cost = (
                3 + 2 * len(self._bq_stack) + sum(frame.in_cell for frame in self._table_stack)
            )
            self._span_chars = min(self._span_char_limit, self._span_chars + row_cost)
        self._fill_spanned_cells(max(self._row_spans, default = -1) + 1)
        if self._span_chars >= self._span_char_limit:
            self._row_spans = {}
        else:
            self._row_spans = {
                col: (text, rows - 1) for col, (text, rows) in self._row_spans.items() if rows > 1
            }
        if not self._current_row:
            return
        if self._table_stack:
            # nested tables flatten into the outer cell: replaying their pipes re-escaped them per level
            line = " ".join(cell for cell in self._current_row if cell)
            if line:
                self._emit_replay(line + "\n")
            self._is_first_row = False
            self._current_row = []
            self._row_has_th = False
            return
        line = "| " + " | ".join(self._current_row) + " |"
        self._emit_replay(line + "\n")
        if not self._header_row_done and (self._row_has_th or self._is_first_row):
            sep = "| " + " | ".join("---" for _ in self._current_row) + " |"
            self._emit(sep + "\n")
            self._header_row_done = True
        self._is_first_row = False
        self._current_row = []
        self._row_has_th = False

    def _link_output_state(self) -> tuple:
        frame = self._header_stack[-1] if self._header_stack else None
        quote = self._bq_stack[-1] if self._bq_stack else None
        row = self._current_row if self._in_table else None
        cell = self._cell_seq if self._in_cell else -1
        return (
            frame,
            len(self._heading_marks),
            quote,
            row,
            cell,
            self._table_depth(),
            len(self._sup_starts),
            self._inline_code_depth,
        )

    def _link_routes_unchanged(self) -> bool:
        # buffers compare by identity: two empty quotes or rows are equal lists but different targets
        now = self._link_output_state()
        return all(
            saved is cur or (not isinstance(saved, list) and saved == cur)
            for saved, cur in zip(self._link_open_state, now)
        ) and len(self._link_open_state) == len(now)

    # Link text helper: normalize whitespace so block content in <a> stays single-line.
    def _finish_link(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._link_text_parts)).strip()
        heading_text = re.sub(r"\s+", " ", "".join(self._link_heading_parts)).strip()
        href = self._link_href or ""
        self._in_link = False
        self._link_text_parts = []
        self._link_heading_parts = []
        # an anchor wrapping a heading AND other content tees the title alone, else the nav rides
        partial = bool(heading_text) and heading_text != text
        self._emit_as_heading = self._link_had_heading and not partial
        self._link_had_heading = False
        self._link_header_chars = 0
        if href and text:
            link = f"[{text}]({href})"
            if self._site_links is not None and not self._inline_code_depth:
                link = self._site_links.note(link, text, href)
            self._emit(link)
        elif text:
            self._emit(text)
        self._emit_as_heading = False
        if partial and self._header_stack:
            frame = self._header_stack[-1]
            frame.heading_parts.append(heading_text + "\n\n")
            frame.heading_chars += len(heading_text)
            # preserve this in the gate so a title-only card is not counted as body prose
            self._seg_heading_texts.append(heading_text)

    def _truncate_open_tags(self, index: int) -> None:
        """drop open tags above *index* while maintaining the closable count."""
        for name in self._open_tags[index:]:
            if positions := self._open_at.get(name):
                positions.pop()
            if name in _IMPLICIT_CLOSERS:
                self._closable_open -= 1
        del self._open_tags[index:]
        del self._open_serials[index:]
        # discard <sup> frames whose ancestor closed to avoid filling the depth cap
        while self._sup_starts and self._sup_starts[-1][0] >= index:
            self._sup_starts.pop()

    def _close_implicit(self, tag: str) -> None:
        """Recovery stops at _CLOSE_BARRIERS containers so an outer item hidden content cannot leak; runs even for skipped nav and footer, which also close p"""
        if not self._closable_open or tag not in _ANY_IMPLICIT_CLOSER:
            return
        barriers = _IMPLICIT_CLOSE_BARRIERS.get(tag, frozenset())
        while True:
            close_at = None
            for i in range(len(self._open_tags) - 1, -1, -1):
                name = self._open_tags[i]
                if tag in _IMPLICIT_CLOSERS.get(name, ()):
                    close_at = i
                    break
                # A barrier container re-scopes the item; stop before it.
                if name in barriers:
                    break
            if close_at is None:
                break
            closed = self._open_tags[close_at]
            self._truncate_open_tags(close_at)
            if closed == "p" and tag != "p" and self._in_link and self._link_depth > close_at:
                # a block opened inside <p><a> stays linked: browsers reopen the anchor inside it
                self._link_depth = close_at - 1
            closes_header = self._finish_link_unless_header_closes(close_at)
            while self._hidden_marks and self._hidden_marks[-1] >= close_at:
                self._hidden_marks.pop()
            while self._heading_marks and self._heading_marks[-1] >= close_at:
                self._heading_marks.pop()
            self._close_header_frames(close_at)
            if closes_header:
                self._finish_link_closed_at(close_at)

    def _finish_link_unless_header_closes(self, index: int) -> bool:
        """Finish while heading marks still tee the title; a closing header frame drains first, or the link lands inside it."""
        closes_header = bool(self._header_stack) and self._header_stack[-1].depth >= index
        if not closes_header:
            self._finish_link_closed_at(index)
        return closes_header

    def _finish_link_closed_at(self, index: int) -> None:
        if self._in_link and self._link_depth >= index:
            if self._header_stack:
                self._header_stack[-1].link_chars += self._link_header_chars
            self._finish_link()

    def _close_header_frames(
        self,
        depth: int,
        own_tag: bool = False,
    ) -> None:
        """Emit buffered headers at or below depth; own-tag closes only the innermost frame."""
        closed_by_own_tag = own_tag
        while self._header_stack and self._header_stack[-1].depth >= depth:
            self._finalize_nested_buffers(self._header_stack[-1])
            frame = self._header_stack.pop()
            if self._header_stack:
                # Roll the tally outward so an enclosing header is judged whole.
                self._header_stack[-1].text_chars += frame.text_chars
                self._header_stack[-1].link_chars += frame.link_chars
                self._header_stack[-1].heading_parts.extend(frame.heading_parts)
                self._header_stack[-1].heading_chars += frame.heading_chars
            strip = (
                self._header_decisions[len(self.header_decisions)]
                if self._header_decisions is not None
                else None
            )
            out = frame.render(closed_by_own_tag, strip)
            self.header_decisions.append(frame.stripped)
            if frame.stripped:
                self._dropped_chars += max(0, frame.rendered_chars - frame.heading_chars)
            self._emit(out)
            closed_by_own_tag = False

    def _finalize_nested_buffers(self, frame: _HeaderFrame) -> None:
        """Closes side buffers opened in the frame whose end tags were omitted; their content must reach the frame before the strip is judged"""
        if self._in_link and self._link_seq != frame.outer_link_seq:
            # the header boundary proves this anchor did not adopt the body: its text is furniture
            frame.link_chars += self._link_header_chars
            self._finish_link()
        # code opened OUTSIDE the header is the page's; closing it here leaves </code> unpaired
        while self._inline_code_depth > frame.outer_in_code:
            self._inline_code_depth -= 1
            self._emit("`")
        # before the cell: _finish_row emits, and an open <pre> would swallow the row as CODE|  |
        if self._in_pre and not frame.outer_in_pre:
            self._drain_pre()
        if self._in_cell and self._cell_seq != frame.outer_cell_seq:
            self._finish_cell()
            self._finish_row()
        while len(self._bq_stack) > frame.outer_bq_depth:
            self._drain_blockquote()
        # A list left open in the header would indent the body's lists under phantom nesting.
        while len(self._list_stack) > frame.outer_list_depth:
            if self._list_stack.pop() == "ol" and self._ol_counter:
                self._ol_counter.pop()

    def _flush_header_frames(self) -> None:
        """Emit every open header unchanged, abandoning the strip."""
        while self._header_stack:
            self._finalize_nested_buffers(self._header_stack[-1])
            self._emit("".join(self._header_stack.pop().parts))

    def _count_header_text(self, text: str) -> None:
        """Tally visible text for the innermost header's link density. Heading text
        is skipped so a long linked heading cannot condemn the byline beside it."""
        if not self._header_stack or self._heading_marks:
            return
        frame = self._header_stack[-1]
        if not text.isascii():
            text = _WHITESPACE_RUN.sub(" ", text)
        chars = len(text.strip())
        frame.text_chars += chars
        # anchors without usable hrefs render as prose
        if not (self._in_link and self._link_href):
            return
        if self._link_seq == frame.outer_link_seq:
            # enclosing anchors close after the header, too late to credit
            frame.link_chars += chars
        else:
            self._link_header_chars += chars

    @staticmethod
    def _html_start_namespace(tag: str) -> str:
        if tag == "svg":
            return "svg"
        if tag == "math":
            return "math"
        return "html"

    def _skipped_tag_namespace(self, tag: str) -> str:
        if not self._skip_namespaces:
            return self._html_start_namespace(tag)
        parent_namespace = self._skip_namespaces[-1]
        if parent_namespace == "html":
            return self._html_start_namespace(tag)
        if self._skip_html_integration[-1] and not (
            parent_namespace == "math" and tag in {"mglyph", "malignmark"}
        ):
            return self._html_start_namespace(tag)
        return parent_namespace

    @staticmethod
    def _is_html_integration_point(tag: str, namespace: str, attrs: dict) -> bool:
        if namespace == "svg":
            return tag in _SVG_SCOPE_BARRIERS
        if namespace != "math":
            return False
        if tag in _MATHML_TEXT_INTEGRATION_POINTS:
            return True
        encoding = (attrs.get("encoding") or "").strip().lower()
        return tag == "annotation-xml" and encoding in {"text/html", "application/xhtml+xml"}

    def _close_math(self, index: int) -> None:
        for position in range(len(self._skip_tags) - 1, index - 1, -1):
            tex = _mathml_tex(self._skip_tags[position], self._math.pop())
            if position == self._math_tex_at:
                self._math_tex_at = -1
                if tex.strip():
                    self._math_tex = tex
            elif position:
                self._math[-1].append(tex)
            else:
                tex = " ".join((self._math_tex or tex).translate(_MATH_INVISIBLE).split())
                self._math = None
                if tex:
                    self._emit(f"\n\n$${tex}$$\n\n" if self._math_block else f"${tex}$")

    def _truncate_skip_tags(self, index: int) -> None:
        if self._math is not None:
            self._close_math(index)
        for position, name in enumerate(self._skip_tags[index:], start = index):
            self._skip_at[name].pop()
            self._skip_ns_at[(self._skip_namespaces[position], name)].pop()
        while self._skip_html_at and self._skip_html_at[-1] >= index:
            self._skip_html_at.pop()
        del self._skip_tags[index:]
        del self._skip_namespaces[index:]
        del self._skip_html_integration[index:]

    def _clear_skip_tags(self) -> None:
        if self._math is not None:
            self._close_math(0)
        self._skip_tags.clear()
        self._skip_at.clear()
        self._skip_ns_at.clear()
        self._skip_namespaces.clear()
        self._skip_html_at.clear()
        self._skip_html_integration.clear()

    def _enter_tag(
        self,
        tag: str,
        attr_dict: dict,
        hidden: bool | None = None,
        aria_heading: bool | None = None,
    ) -> bool:
        """track tag state; run ``_close_implicit`` first so skipped tags trigger recovery; None checks are computed here."""
        if hidden is None:
            hidden = _is_hidden_element(attr_dict)
        if tag not in _VOID_TAGS:
            if tag in _INDEXED_OPEN_TAGS:
                self._open_at.setdefault(tag, []).append(len(self._open_tags))
            self._open_tags.append(tag)
            self._open_serials.append(self._next_serial)
            self._next_serial += 1
            if tag in _IMPLICIT_CLOSERS:
                self._closable_open += 1
            if hidden:
                self._hidden_marks.append(len(self._open_tags) - 1)
            if (
                tag in _HEADING_TAGS
                or tag == "hgroup"
                or (_is_aria_heading(attr_dict) if aria_heading is None else aria_heading)
            ):
                self._heading_marks.append(len(self._open_tags) - 1)
                if self._in_link or self._closed_link_for:
                    self._link_had_heading = True
            if (
                self._strip_header
                and tag == "header"
                and not self._hidden_marks
                and len(self._header_stack) < _MAX_HEADER_NESTING
            ):
                self._header_stack.append(
                    _HeaderFrame(
                        len(self._open_tags) - 1,
                        self._link_seq if self._in_link else -1,
                        self._cell_seq if self._in_cell else -1,
                        self._in_pre,
                        self._inline_code_depth,
                        len(self._bq_stack),
                        len(self._list_stack),
                        self._table_depth(),
                    )
                )
        elif hidden:
            return False
        if self._scope_tags is not None and tag in self._scope_tags:
            self._flush_header_frames()
            if self._scope_depth == 0:
                if self._page_span_left is not None:
                    self._page_span_left = max(0, self._page_span_left - self._span_chars)
                    self._span_char_limit = min(
                        self._scope_span_limit, max(self._page_span_left, _MIN_SCOPE_SPAN_CHARS)
                    )
                self._span_chars = 0
                self._scope_seg_start = len(self._out)
                self.scope_starts.append(self.getpos())
                self._seg_dropped_start = self._dropped_chars
                self._seg_heading_texts = []
                parent = self._open_serials[-2] if len(self._open_serials) > 1 else -1
                self._scope_sig = (_scope_signature(attr_dict), parent, _is_post_markup(attr_dict))
            self._scope_depth += 1
        if self._hidden_marks:
            return False
        # a linked h1 is a logo; one in an aside is a sidebar's
        if tag == "h1" and "a" not in self._open_tags[-4:-1] and not self._open_at.get("aside"):
            self.h1_starts.append(self.getpos())
        if self._scope_tags is not None and self._scope_depth == 0:
            return False
        return True

    def _exit_tag(self, tag: str) -> bool:
        """Recovers an open a element before the segment is recorded, or its text is stranded"""
        if self._in_link and self._scope_tags is not None and tag in self._scope_tags:
            self._finish_link()
        suppressed = bool(self._hidden_marks) or (
            self._scope_tags is not None and self._scope_depth == 0
        )
        # Flush the heading here while the tee still recognises it; it emits only after its mark pops
        if self._in_link and tag == "a" and self._heading_marks:
            self._finish_link()
        i = -1 if tag in _VOID_TAGS else _innermost_index(self._open_tags, tag)
        if i >= 0:
            self._truncate_open_tags(i)
            # an explicit </a> finishes in _close_rendered_tag
            closes_header = tag != "a" and self._finish_link_unless_header_closes(i)
            while self._hidden_marks and self._hidden_marks[-1] >= i:
                self._hidden_marks.pop()
            while self._heading_marks and self._heading_marks[-1] >= i:
                self._heading_marks.pop()
            # _close_header_frames' own loop test
            if self._header_stack and self._header_stack[-1].depth >= i:
                self._close_header_frames(i, own_tag = tag == "header")
            if closes_header:
                self._finish_link_closed_at(i)
        if self._scope_tags is not None and tag in self._scope_tags and self._scope_depth > 0:
            self._scope_depth -= 1
            if self._scope_depth == 0 and self._scope_seg_start is not None:
                self.scope_segments.append("".join(self._out[self._scope_seg_start :]))
                self.scope_dropped.append(self._dropped_chars - self._seg_dropped_start)
                self.scope_heading_prose.append(self._seg_heading_prose())
                self.scope_signatures.append(self._scope_sig)
                self._scope_seg_start = None
        return not suppressed

    def _latest_indexed_open_tag(
        self,
        names: frozenset[str],
        after: int = -1,
    ) -> tuple[int, str] | None:
        candidates = (
            (positions[-1], name)
            for name in names
            if (positions := self._open_at.get(name)) and positions[-1] > after
        )
        return max(candidates, default = None)

    def _close_open_target(self, target: int) -> None:
        names = self._open_tags[target:]
        for name in reversed(names):
            self._close_rendered_tag(name)

    def _release_aria_wrappers(self, target: int) -> None:
        # a native table directly in an ARIA grid is the table itself, not one nested in a cell
        i = len(self._aria_table_at)
        while i and self._aria_table_at[i - 1][0] > target:
            depth, part = self._aria_table_at[i - 1]
            if part not in ("table", "tbody"):
                return
            if part == "table":
                self._finish_table()
            self._aria_table_at[i - 1] = (depth, "div")
            i -= 1

    def _take_table_link(self) -> str | None:
        # Markdown cannot link a row, so a wrapping anchor links the first cell
        if not self._in_link:
            return None
        cell, table_depth = self._link_open_state[4:6]
        if cell != -1 or table_depth != self._table_depth():
            return None
        href = self._link_href
        self._finish_link_closed_at(self._link_depth)
        return href

    def _prepare_heading_start(self, tag: str) -> None:
        if tag not in _HEADING_TAGS or not self._open_tags:
            return
        if self._open_tags[-1] not in _HEADING_TAGS:
            return
        self._close_open_target(len(self._open_tags) - 1)

    def _prepare_sibling_table_start(self) -> bool:
        if not self._in_table:
            return False
        if self._skip_tags and self._skipped_tag_namespace("table") != "html":
            return False
        tables = self._open_at.get("table")
        target = tables[-1] if tables else -1
        if self._aria_table_at and self._aria_table_at[-1][0] > target:
            return False
        if target < 0:
            return True
        if self._latest_indexed_open_tag(_TABLE_NESTING_TAGS, target):
            return False
        if not self._open_target_in_scope("table", target):
            return True
        self._clear_skip_tags()
        self._close_open_target(target)
        return False

    def _prepare_foreign_html_start(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skip_tags or self._skip_namespaces[-1] == "html":
            return
        if tag not in _FOREIGN_HTML_BREAKOUT_START_TAGS and not (
            tag == "font" and any(name in {"color", "face", "size"} for name, _ in attrs)
        ):
            return
        for i in range(len(self._skip_tags) - 1, -1, -1):
            if self._skip_namespaces[i] == "html" or self._skip_html_integration[i]:
                self._truncate_skip_tags(i + 1)
                return
        self._clear_skip_tags()

    def _prepare_table_start(self, tag: str) -> None:
        if not self._in_table or tag not in _TABLE_ONLY_START_TAGS:
            return
        tables = self._open_at.get("table")
        table = tables[-1] if tables else -1
        if caption := self._latest_indexed_open_tag(frozenset({"caption"}), table):
            self._clear_skip_tags()
            self._close_rendered_tag(caption[1])
        if self._in_cell:
            cell = self._latest_indexed_open_tag(_TABLE_CELL_TAGS, table)
            if cell:
                self._clear_skip_tags()
                self._close_rendered_tag(cell[1])
        if self._in_row and tag not in _TABLE_CELL_TAGS:
            row = self._latest_indexed_open_tag(frozenset({"tr"}), table)
            if row:
                self._clear_skip_tags()
                self._close_rendered_tag(row[1])
        if tag in _TABLE_SECTION_START_TAGS:
            section = self._latest_indexed_open_tag(_TABLE_SECTION_TAGS, table)
            if section:
                self._clear_skip_tags()
                self._close_rendered_tag(section[1])

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._record is not None:
            # HTMLParser builds a fresh attrs list per tag and nothing here mutates it, so it is kept uncopied
            self._record.append((0, (tag, attrs, self.lineno, self.offset)))
        tag = tag.lower()
        attr_dict = dict(attrs)
        hidden = aria_heading = None
        if self._disclosure_panels and attr_dict.get("id") in self._disclosure_panels:
            hidden = False
        if self._title_scan is not None:
            # a panel inside the heading stays hidden to the scan, or it outvotes its own title
            scan_hidden = bool(attr_dict) and _is_hidden_element(attr_dict)
            if hidden is None:
                hidden = scan_hidden
            elif not self._heading_marks:
                scan_hidden = hidden
            aria_heading = bool(attr_dict) and _is_aria_heading(attr_dict)
            self._title_scan.starttag(tag, attr_dict, self.getpos(), scan_hidden, aria_heading)
        title_button = (
            tag == "button" and bool(self.title_buttons) and self.getpos() in self.title_buttons
        )
        if self._skip_tags and tag == "button" and self._skipped_tag_namespace(tag) == "html":
            button = self._last_skip_position("button", "html")
            if button >= 0 and self._skip_target_in_scope(tag, button):
                self._truncate_skip_tags(button)
        # each _prepare_* / _close_implicit call below is guarded by that helper's own early-return test
        if self._skip_tags and self._skip_namespaces[-1] != "html":
            self._prepare_foreign_html_start(tag, attrs)
        if tag in _TABLE_ONLY_START_TAGS and not self._in_table:
            return
        if tag == "table" and self._prepare_sibling_table_start():
            return
        if (
            self._skip_tags
            and tag in _TABLE_ONLY_START_TAGS
            and self._last_skip_position("table", "html") < 0
        ):
            self._prepare_table_start(tag)

        if self._skip_tags:
            if tag not in _VOID_TAGS:
                namespace = self._skipped_tag_namespace(tag)
                template = self._last_skip_position("template", "html")
                if tag == "form" and namespace == "html" and template < 0:
                    if self._form_pointer:
                        return
                    self._form_pointer = True
                position = len(self._skip_tags)
                self._skip_at.setdefault(tag, []).append(position)
                self._skip_ns_at.setdefault((namespace, tag), []).append(position)
                self._skip_tags.append(tag)
                self._skip_namespaces.append(namespace)
                if namespace == "html":
                    self._skip_html_at.append(position)
                self._skip_html_integration.append(
                    self._is_html_integration_point(tag, namespace, attr_dict)
                )
                if self._math is not None:
                    self._math.append([])
                    encoding = (attr_dict.get("encoding") or "").strip().lower()
                    if tag == "annotation" and encoding == "application/x-tex":
                        self._math_tex_at = position
            return

        if tag == "form" and self._form_pointer:
            return

        # close optional tags before skipping so skipped <nav>/<footer> releases an open <p> marker
        if self._closable_open and tag in _ANY_IMPLICIT_CLOSER:
            self._close_implicit(tag)
        if tag in _HEADING_TAGS:
            self._prepare_heading_start(tag)
        if self._in_table:
            self._prepare_table_start(tag)

        disclosure = _disclosure_targets(tag, attr_dict) if attr_dict else []
        # header toggles are site menus; table row expanders stay dropped with their button
        if disclosure and (
            self._hidden_marks
            or (_is_hidden_element(attr_dict) if hidden is None else hidden)
            or self._in_table
            or self._open_at.get("header")
        ):
            disclosure = []
        elif disclosure and self._text_suppressed():
            self.scope_hid_disclosure = True
            disclosure = []
        if disclosure:
            if not self.disclosure_kept and (box := _DISCLOSURES_KEPT.get()) is not None:
                box.append(True)
            self.disclosure_kept = True
            self._disclosure_panels.update(disclosure)
        if tag in _SKIP_TAGS and not (
            (title_button and (self._heading_marks or self._in_cell))
            or (disclosure and not self._heading_marks)
        ):
            if tag == "math" and not self._text_suppressed() and not _is_hidden_element(attr_dict):
                self._math = [[]]
                self._math_tex = (attr_dict.get("alttext") or "").strip()
                self._math_block = (attr_dict.get("display") or "").strip().lower() == "block"
            self._svg_title = None
            if (
                tag == "svg"
                and self._in_cell
                and not self._open_at.get("button")
                and not self._text_suppressed()
                and not _is_hidden_element(attr_dict)
            ):
                label = (attr_dict.get("aria-label") or "").strip()
                self._svg_title = [] if not label else None
                self._cell_icons.append([label] if label else self._svg_title)
            self._skip_tags.append(tag)
            self._skip_at = {tag: [0]}
            namespace = self._html_start_namespace(tag)
            self._skip_ns_at = {(namespace, tag): [0]}
            self._skip_namespaces = [namespace]
            self._skip_html_at = [0] if namespace == "html" else []
            self._skip_html_integration = [
                self._is_html_integration_point(tag, namespace, attr_dict)
            ]
            return

        if tag == "form":
            self._form_pointer = True
        # a nested <a> implicitly closes the open one, even when hidden, when its text still routes where
        # the link opened; <pre> text skips the link buffer
        if (
            tag == "a"
            and self._in_link
            and not self._in_pre
            and not self._link_had_heading
            and self._link_routes_unchanged()
        ):
            if self._header_stack:
                self._header_stack[-1].link_chars += self._link_header_chars
            self._finish_link()
            # the closing anchor still records its own heading as one inside a link, as before
            self._closed_link_for = True
        part = (
            None
            if tag == "table" or tag in _TABLE_ONLY_START_TAGS or tag in _VOID_TAGS
            else _aria_table_part(attr_dict)
        )
        if part and not (part == "table" or self._in_table):
            part = None
        # aria-hidden only hides a cell from screen readers; dropping it would shift the row's columns
        if (part or tag) in _TABLE_CELL_TAGS and "aria-hidden" in attr_dict:
            attr_dict = {k: v for k, v in attr_dict.items() if k != "aria-hidden"}
            hidden = None
        entered = self._enter_tag(tag, attr_dict, hidden, aria_heading)
        if self._closed_link_for:
            self._closed_link_for = False
            # a suppressed anchor never becomes the link, so its heading must not carry to the next one
            if not entered:
                self._link_had_heading = False
        if not entered:
            return

        # every panel is read, so name each by its tab rather than leave the model to count tabs
        if (
            (self.tab_labels or self.panel_labels or self.order_labels)
            and not (self._in_pre or self._in_table)
            and _has_role(attr_dict, "tabpanel")
        ):
            ids = dict.fromkeys((attr_dict.get("aria-labelledby") or "").split())
            panel_id = attr_dict.get("id") or ""
            # capped, so a repeated id cannot multiply the page; aria-labelledby, then aria-controls (even an
            # ambiguous one), outrank order
            if ids:
                label = " ".join(self.tab_labels[i] for i in ids if i in self.tab_labels)[
                    :_MAX_TAB_LABEL_CHARS
                ]
            elif panel_id in self.panel_labels:
                label = self.panel_labels[panel_id]
            else:
                label = self.order_labels.get(self.getpos(), "")
            if label:
                self._emit(f"\n\n**{label}**\n\n")

        if self._in_cell and title_button and not self._heading_marks:
            self._cell_icons.append(None)
        elif (
            self._in_cell
            and (tag == "img" or _has_role(attr_dict, "img"))
            and not self._open_at.get("button")
        ):
            self._cell_icons.append([attr_dict.get("aria-label") or attr_dict.get("alt") or ""])

        anchor_href = None
        if part:
            self._aria_table_at.append((len(self._open_tags) - 1, part))
            if tag == "a":
                anchor_href = attr_dict.get("href")
            tag = part
            attr_dict = {
                "colspan": attr_dict.get("aria-colspan"),
                "rowspan": attr_dict.get("aria-rowspan"),
            }

        if tag in _HEADING_TAGS:
            level = int(tag[1])
            self._emit("\n\n" + "#" * level + " ")

        elif tag == "a":
            self._start_link(attr_dict.get("href"))

        elif tag in _INLINE_EMPHASIS and not self._in_pre:
            self._emit(_INLINE_EMPHASIS[tag])
            if self._in_cell:
                self._cell_marks += len(_INLINE_EMPHASIS[tag])

        elif tag == "br":
            self._emit("\n")

        elif tag == "sup":
            target = self._emit_target()
            reference = _note_reference(attr_dict)
            # past the cap nothing is tracked, so the stack stays bounded on hostile pages
            if len(self._sup_starts) < _MAX_SUP_DEPTH:
                self._sup_starts.append(
                    (
                        len(self._open_tags) - 1,
                        None
                        if reference or not (base := self._sup_base(target))
                        else (
                            target,
                            len(target),
                            self._sup_copies(),
                            base,
                            self._after_price(target) if base[-1].isdigit() else 0,
                        ),
                    )
                )

        elif tag in _BLOCK_TAGS:
            if not self._li_marker_pending:
                self._emit("\n\n")

        elif tag == "hr":
            self._emit("\n\n---\n\n")

        elif tag == "blockquote":
            self._emit("\n\n")
            self._bq_stack.append([])

        elif tag == "ul":
            self._list_stack.append("ul")
            self._emit("\n")

        elif tag == "ol":
            self._list_stack.append("ol")
            start_attr = attr_dict.get("start")
            try:
                start = int(start_attr) if start_attr is not None else 1
            except (ValueError, TypeError):
                start = 1
            self._ol_counter.append(start - 1)
            self._emit("\n")

        elif tag == "li":
            indent = "  " * max(0, len(self._list_stack) - 1)
            if self._list_stack and self._list_stack[-1] == "ol":
                if self._ol_counter:
                    self._ol_counter[-1] += 1
                    self._emit(f"\n{indent}{self._ol_counter[-1]}. ")
                else:
                    self._emit(f"\n{indent}1. ")
            else:
                self._emit(f"\n{indent}* ")
            self._li_marker_pending = True

        elif tag == "pre":
            self._pre_parts = []
            self._in_pre = True

        elif tag == "code" and not self._in_pre:
            self._inline_code_depth += 1
            self._emit("`")

        elif tag == "table":
            if not part and self._aria_table_at:
                self._release_aria_wrappers(
                    max(
                        (i for i, t in enumerate(self._open_tags[:-1]) if t == "table"),
                        default = -1,
                    )
                )
            self._start_table()

        elif tag == "tr":
            taken = self._take_table_link()
            self._finish_cell()
            self._finish_row()
            self._in_row = True
            self._row_link = anchor_href or taken

        elif tag in ("thead", "tbody", "tfoot"):
            self._finish_cell()
            self._finish_row()
            self._row_spans = {}

        elif tag in ("th", "td"):
            taken = self._take_table_link()
            self._finish_cell()
            self._cell_parts = []
            self._cell_icons = []
            self._cell_marks = 0
            self._in_cell = True
            self._next_cell_seq += 1
            self._cell_seq = self._next_cell_seq
            self._cell_colspan = min(max(1, _span_attr(attr_dict, "colspan")), 1000)
            # rowspan="0" spans the remaining row group
            self._cell_rowspan = _span_attr(attr_dict, "rowspan") or 65534
            if tag == "th":
                self._row_has_th = True
            row_href, self._row_link = self._row_link, None
            anchor_href = anchor_href or row_href or taken
            if anchor_href is not None:
                self._start_link(anchor_href)

        elif tag == "img":
            return

    def _start_link(self, href: str | None) -> None:
        self._link_href = href
        self._link_text_parts = []
        self._link_heading_parts = []
        self._in_link = True
        self._link_depth = len(self._open_tags) - 1
        self._link_seq += 1
        self._link_header_chars = 0
        self._link_open_state = self._link_output_state()

    def handle_endtag(self, tag: str) -> None:
        if self._record is not None:
            self._record.append((1, tag))
        tag = tag.lower()
        if self._title_scan is not None:
            self._title_scan.endtag(tag)

        recovered_target = -1
        if self._skip_tags:
            at = self._skip_at.get(tag)
            template = self._last_skip_position("template", "html")
            if tag == "form" and template < 0:
                if at and self._skip_namespaces[at[-1]] == "html":
                    self._form_pointer = False
                elif not (
                    at
                    and self._skip_namespaces[at[-1]] != "html"
                    and (not self._skip_html_at or self._skip_html_at[-1] <= at[-1])
                ):
                    self._form_pointer = False
                    return
            # template is a scope boundary, so end tags outside it are ignored
            if at and (template < 0 or at[-1] >= template):
                i = at[-1]
                if not self._skip_target_in_scope(tag, i):
                    return
                if tag in _GENERIC_END_SKIP_TAGS and self._skip_barrier_after(
                    _SPECIAL_HTML_TAGS, "html", i
                ):
                    return
                self._truncate_skip_tags(i)
                return
            # only scoped structural end tags pop skipped elements; form and inline end tags do not
            if tag not in _SKIP_RECOVERY_END_TAGS:
                return
            if tag in _HEADING_TAGS:
                heading = self._latest_indexed_open_tag(_HEADING_TAGS)
                target = heading[0] if heading else -1
            else:
                positions = self._open_at.get(tag)
                target = positions[-1] if positions else -1
            if target < 0 or not self._open_target_in_scope(tag, target):
                return
            self._clear_skip_tags()
            recovered_target = target
        # kept title buttons close through _exit_tag
        elif tag in _SKIP_TAGS and tag != "button":
            return

        if tag == "form":
            self._form_pointer = False

        if recovered_target >= 0:
            self._close_open_target(recovered_target)
            return
        if tag in _HEADING_TAGS:
            heading = self._latest_indexed_open_tag(_HEADING_TAGS)
            if heading and self._open_target_in_scope(tag, heading[0]):
                self._close_open_target(heading[0])
            return
        self._close_rendered_tag(tag)

    def _close_rendered_tag(self, tag: str) -> None:
        closing_sup = None
        # only the innermost open <sup> converts in O(1); malformed nesting drops on unwind
        if (
            tag == "sup"
            and self._sup_starts
            and self._open_tags
            and self._open_tags[-1] == "sup"
            and self._sup_starts[-1][0] == len(self._open_tags) - 1
        ):
            closing_sup = self._sup_starts.pop()[1]

        if not self._exit_tag(tag):
            return

        depth = len(self._open_tags)
        while self._aria_table_at and self._aria_table_at[-1][0] > depth:
            if self._aria_table_at.pop()[1] == "table":
                self._finish_table()
        if self._aria_table_at and self._aria_table_at[-1][0] == depth:
            tag = self._aria_table_at.pop()[1]

        if tag == "li":
            self._li_marker_pending = False

        elif tag in _HEADING_TAGS:
            self._emit("\n\n")

        elif tag == "a":
            if self._header_stack:
                self._header_stack[-1].link_chars += self._link_header_chars
            self._finish_link()

        elif tag in _INLINE_EMPHASIS and not self._in_pre:
            self._emit(_INLINE_EMPHASIS[tag])
            if self._in_cell:
                self._cell_marks += len(_INLINE_EMPHASIS[tag])

        elif tag == "sup":
            self._finish_sup(closing_sup)

        elif tag in _BLOCK_TAGS:
            self._emit("\n\n")

        elif tag == "blockquote":
            if self._bq_stack:
                self._drain_blockquote()

        elif tag == "ul":
            if self._list_stack and self._list_stack[-1] == "ul":
                self._list_stack.pop()
            self._emit("\n")

        elif tag == "ol":
            if self._list_stack and self._list_stack[-1] == "ol":
                self._list_stack.pop()
                if self._ol_counter:
                    self._ol_counter.pop()
            self._emit("\n")

        elif tag == "pre" and self._in_pre:
            self._drain_pre()

        # already closed means a frame recovered it; a second backtick codes the rest of the page
        elif tag == "code" and not self._in_pre and self._inline_code_depth:
            self._inline_code_depth -= 1
            self._emit("`")

        elif tag in ("th", "td"):
            self._finish_link_closed_at(len(self._open_tags))
            self._finish_cell()

        elif tag == "tr":
            self._row_link = None
            self._finish_cell()
            self._finish_row()

        elif tag in ("thead", "tbody", "tfoot"):
            self._finish_cell()
            self._finish_row()
            self._row_spans = {}

        elif tag == "table":
            self._finish_table()

    @staticmethod
    def _scope_barriers(tag: str) -> frozenset[str]:
        if tag == "li":
            return _LIST_ITEM_SCOPE_BARRIERS
        if tag == "p":
            return _BUTTON_SCOPE_BARRIERS
        if tag in _TABLE_END_TAGS:
            return _TABLE_SCOPE_BARRIERS
        return _SCOPE_BARRIERS

    def _last_skip_position(self, tag: str, namespace: str) -> int:
        positions = self._skip_ns_at.get((namespace, tag))
        return positions[-1] if positions else -1

    def _skip_barrier_after(self, names: frozenset[str], namespace: str, target: int) -> bool:
        return any(self._last_skip_position(name, namespace) > target for name in names)

    def _foreign_skip_barrier_after(self, target: int) -> bool:
        return self._skip_barrier_after(
            _SVG_SCOPE_BARRIERS, "svg", target
        ) or self._skip_barrier_after(_MATHML_SCOPE_BARRIERS, "math", target)

    def _skip_target_in_scope(self, tag: str, target: int) -> bool:
        # nothing above the innermost element can be a barrier
        if target == len(self._skip_tags) - 1:
            return True
        barriers = self._scope_barriers(tag)
        if self._skip_barrier_after(barriers, "html", target):
            return False
        target_namespace = self._skip_namespaces[target]
        if target_namespace != "html" and (
            not self._skip_html_at or self._skip_html_at[-1] <= target
        ):
            return True
        return not self._foreign_skip_barrier_after(target)

    def _open_skip_barrier(self, barriers: frozenset[str]) -> bool:
        return self._skip_barrier_after(barriers, "html", -1) or self._foreign_skip_barrier_after(
            -1
        )

    def _open_target_in_scope(self, tag: str, target: int) -> bool:
        barriers = self._scope_barriers(tag)
        if self._open_skip_barrier(barriers):
            return False
        return not any(
            positions and positions[-1] > target
            for name in barriers
            if (positions := self._open_at.get(name))
        )

    def _text_suppressed(self) -> bool:
        if self._skip_tags or self._hidden_marks:
            return True
        return self._scope_tags is not None and self._scope_depth == 0

    def handle_data(self, data: str) -> None:
        if self._record is not None:
            self._record.append((2, data))
        if self._title_scan is not None:
            self._title_scan.data(data)
        if self._skip_tags or self._hidden_marks or self._text_suppressed():
            if self._svg_title is not None and self._skip_tags[1:] == ["title"]:
                self._svg_title.append(data)
            if self._math is None:
                return
            if len(self._skip_tags) - 1 == self._math_tex_at:
                self._math[-1].append(data)
            elif (
                self._skip_namespaces[-1] == "math"
                and self._skip_tags[-1] in _MATHML_TEXT_INTEGRATION_POINTS
            ):
                self._math[-1].append(_MATH_SPECIALS.sub(r"\\\g<0>", data))
            return
        if self._in_pre:
            self._count_header_text(data)
            self._pre_parts.append(data)
            return
        # Preserve literal whitespace inside inline <code> spans.
        if self._inline_code_depth:
            self._count_header_text(data)
            self._emit(data)
            return
        # Collapse ASCII whitespace (including newlines) per HTML rules.
        text = _COLLAPSIBLE_RUN.sub(" ", data)
        # Count after collapsing: raw spaces in a link inflated it past the floor.
        self._count_header_text(text)
        # Drop whitespace-only nodes between table elements, except a caption's &nbsp; (Javadoc tab separators).
        if (
            self._in_table
            and not self._in_cell
            and not text.strip()
            and not (self._open_at.get("caption") and not text.isascii())
        ):
            return
        # Source indentation between <li> and its first block must not end the marker line.
        if self._li_marker_pending and not text.strip():
            return
        self._emit(text)

    def replay(self, events: list) -> None:
        """Re-run recorded handler calls in order, restoring ``getpos()`` at each start tag."""
        start, end, data = self.handle_starttag, self.handle_endtag, self.handle_data
        for kind, arg in events:
            if kind == 2:
                data(arg)
            elif kind == 0:
                tag, attrs, self.lineno, self.offset = arg
                start(tag, list(attrs))
            else:
                end(arg)

    def flush_pending(self) -> None:
        """Flush open side-buffers into ``_out`` after close(), recovering truncated HTML."""
        if self._math is not None:
            # an annotation cut off mid-source must not override alttext or the MathML
            if self._math_tex_at >= 0:
                self._math[self._math_tex_at].clear()
            self._close_math(0)
        # Headers first: a frame emits into the enclosing link or cell, which must still be open.
        self._flush_header_frames()

        if self._in_link:
            self._finish_link()

        while self._inline_code_depth:
            self._inline_code_depth -= 1
            self._emit("`")

        while self._table_stack:
            self._finish_table()
        self._finish_cell()
        self._finish_row()

        if self._in_pre:
            self._drain_pre()

        while self._bq_stack:
            content = "".join(self._bq_stack.pop())
            prefixed = self._prefix_blockquote(content)
            if not prefixed:
                continue
            if self._bq_stack:
                self._bq_stack[-1].append("\n\n" + prefixed + "\n\n")
            else:
                self._out.append("\n\n" + prefixed + "\n\n")

        # Flushes a scope left open by truncated HTML after the side-buffers, else the page scores 0
        if self._scope_seg_start is not None:
            self.scope_segments.append("".join(self._out[self._scope_seg_start :]))
            self.scope_dropped.append(self._dropped_chars - self._seg_dropped_start)
            self.scope_heading_prose.append(self._seg_heading_prose())
            self.scope_signatures.append(self._scope_sig)
            self._scope_seg_start = None
            self._scope_depth = 0


_POST_ITEMTYPES = frozenset({"comment", "discussionforumposting", "answer", "question"})
_POST_ITEMPROPS = frozenset({"comment", "answer", "suggestedanswer", "acceptedanswer"})
_POST_CLASS_WORDS = frozenset({"message", "comment", "reply", "answer"})
_CLASS_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def _is_post_markup(attrs: dict) -> bool:
    """whether a scope element is marked up as one post of a thread; a shared class alone also fits story cards"""
    itemtype = (attrs.get("itemtype") or "").rstrip("/").rpartition("/")[2]
    if itemtype.casefold() in _POST_ITEMTYPES:
        return True
    if not _POST_ITEMPROPS.isdisjoint((attrs.get("itemprop") or "").casefold().split()):
        return True
    # message--post and CommentPost both name a post by one of their words
    words = _CLASS_WORD.findall(attrs.get("class") or "")
    return not _POST_CLASS_WORDS.isdisjoint(word.casefold() for word in words)


def _scope_signature(attrs: dict) -> tuple:
    return (
        tuple(sorted((attrs.get("class") or "").split())),
        attrs.get("itemtype") or "",
        tuple(sorted(k for k in attrs if k.startswith("data-"))),
    )


def _cleanup(text: str) -> str:
    """Normalize whitespace and blank lines, preserving fenced code blocks verbatim."""
    lines = text.split("\n")
    out: list[str] = []
    fence = 0
    blank_run = 0

    for line in lines:
        stripped = line.rstrip(" \t")
        moved = _fence_state(stripped, fence)
        if moved != fence:
            fence = moved
            blank_run = 0
            out.append(stripped)
            continue

        if fence:
            out.append(line)
            continue

        if not stripped:
            blank_run += 1
            if blank_run <= 1:
                out.append("")
            continue

        blank_run = 0
        out.append(stripped)

    return "\n".join(out).strip()


# Boilerplate removed from main content; matched only on short lines (GitHub, skip-links, cookies)
_BOILERPLATE_FRAGMENTS = (
    "skip to content",
    "skip to main content",
    "there was an error while loading",
    "please reload this page",
    "you can't perform that action at this time",
    "you signed in with another tab or window",
    "you signed out in another tab or window",
    "you switched accounts on another tab or window",
    "reload to refresh your session",
    "you must be signed in to change notification settings",
    "uh oh!",
    "{{ message }}",
    "this website uses cookies",
    "we use cookies",
    "accept all cookies",
    "manage cookie preferences",
)
# Only shorter lines are eligible for boilerplate dropping; real content sentences quoting a fragment run longer.
_BOILERPLATE_MAX_LINE_CHARS = 300

# Normalized furniture phrases for whole-segment matching. See _line_is_boilerplate.
_BOILERPLATE_NORMALIZED = frozenset(
    re.sub(r"\s+", " ", fragment).strip().casefold().rstrip(".!:")
    for fragment in _BOILERPLATE_FRAGMENTS
)


def _line_is_boilerplate(line: str) -> bool:
    """Every sentence segment must be furniture, so prose that merely quotes one phrase is kept."""
    normalized = re.sub(r"\s+", " ", line).strip().casefold()
    if not normalized:
        return False
    segments = [segment.strip().rstrip(".!:") for segment in re.split(r"[.!]", normalized)]
    segments = [segment for segment in segments if segment]
    return bool(segments) and all(segment in _BOILERPLATE_NORMALIZED for segment in segments)


def _fence_state(line: str, fence: int) -> int:
    """Fence width after a line, 0 outside a block; every pass must agree with _fence_for."""
    stripped = line.strip()
    if len(stripped) < 3 or stripped.count("`") != len(stripped):
        return fence
    if not fence:
        return len(stripped)
    return 0 if len(stripped) >= fence else fence


def _strip_boilerplate_lines(text: str, site_links: SiteLinks | None = None) -> str:
    """Fenced code is kept verbatim: boilerplate never renders in pre, and READMEs quote error strings."""
    out: list[str] = []
    fence = 0
    for line in text.split("\n"):
        moved = _fence_state(line, fence)
        if moved != fence:
            fence = moved
            out.append(line)
            continue
        measured = site_links.clean(line) if site_links is not None else line
        if (
            not fence
            and len(measured) <= _BOILERPLATE_MAX_LINE_CHARS
            and _line_is_boilerplate(measured)
        ):
            continue
        out.append(line)
    # Collapse blank runs the dropped lines may have left behind.
    return _BLANK_LINE_RUN.sub("\n\n", "\n".join(out)).strip()


class _TokenLog:
    """Handler calls of one document, recorded by the first fed pass and replayed by later ones.
    Sound only while the renderer overrides just ``handle_starttag``, ``handle_endtag`` and
    ``handle_data`` and reads parser state only via ``getpos()`` in ``handle_starttag``."""

    __slots__ = ("events", "armed")

    def __init__(self, armed: bool) -> None:
        self.events: list | None = None
        # record only when html_to_markdown knows another pass follows
        self.armed = armed


def _new_renderer(
    source_html: str,
    scope_tags: frozenset[str] | None,
    strip_header: bool,
    site_links: SiteLinks | None = None,
    span_char_limit: int | None = None,
    header_decisions: list[bool] | None = None,
    tokens: _TokenLog | None = None,
) -> _MarkdownRenderer:
    def build(
        title_buttons: frozenset[tuple[int, int]], scan: _TitleButtonScan | None
    ) -> _MarkdownRenderer:
        renderer = _MarkdownRenderer(
            scope_tags = scope_tags,
            strip_header = strip_header,
            site_links = site_links,
            span_char_limit = 2 * len(source_html) if span_char_limit is None else span_char_limit,
            header_decisions = header_decisions,
            page_span_limit = 2 * len(source_html),
        )
        renderer.title_buttons = title_buttons
        renderer.tab_labels, renderer.panel_labels, renderer.order_labels = tab_labels
        renderer._title_scan = scan
        if tokens is None:
            renderer.feed(source_html)
            renderer.close()
        elif tokens.events is None:
            renderer._record = [] if tokens.armed else None
            renderer.feed(source_html)
            renderer.close()
            tokens.events, renderer._record = renderer._record, None
        else:
            renderer.replay(tokens.events)
        renderer.flush_pending()
        return renderer

    key = (len(source_html), hash(source_html))
    tab_labels = _tab_labels(source_html, key)
    key = (*key, _DISCLOSURES_OFF.get())
    known = _TITLE_BUTTON_CACHE.get(key)
    if known is not None:
        return build(known, None)
    scan = _TitleButtonScan()
    renderer = build(frozenset(), scan)
    scan.finish()
    keep = frozenset(scan.keep)
    # a panel hidden only by this pass's scope was not scanned, so a wider pass must scan again
    if not renderer.scope_hid_disclosure:
        if len(_TITLE_BUTTON_CACHE) >= _TITLE_BUTTON_CACHE_SIZE:
            _TITLE_BUTTON_CACHE.clear()  # safe under concurrent fetches, unlike evicting one by one
        _TITLE_BUTTON_CACHE[key] = keep
    # only a page that has accordion titles pays a second pass
    return build(keep, None) if keep else renderer


def _render(
    source_html: str,
    scope_tags: frozenset[str] | None,
    strip_header: bool = False,
    site_links: SiteLinks | None = None,
    span_char_limit: int | None = None,
) -> str:
    renderer = _new_renderer(source_html, scope_tags, strip_header, site_links, span_char_limit)
    return _cleanup("".join(renderer._out))


def _select_main_scope_render(
    source_html: str,
    tag: str,
    site_links: SiteLinks | None,
    span_char_limit: int | None = None,
    tokens: _TokenLog | None = None,
    revealed: list[bool] | None = None,
) -> tuple[int, str, int, int, tuple[int, str, bool] | None]:
    """return the best eligible score, subtree, count, visible length, and its thread's score, render and whether its posts are marked up as posts; cap header credit at retained prose."""
    renderer = _new_renderer(
        source_html,
        frozenset({tag}),
        strip_header = True,
        site_links = site_links,
        span_char_limit = span_char_limit,
        tokens = tokens,
    )
    # generated span cells must not lift a scope past the content gate or rank; only span pages pay this second pass
    scoring = (
        _new_renderer(
            source_html,
            frozenset({tag}),
            strip_header = True,
            span_char_limit = 0,
            header_decisions = renderer.header_decisions,
            tokens = tokens,
        )
        if renderer._has_generated_spans
        else renderer
    )
    if revealed is not None:
        revealed.append(renderer.disclosure_kept)
    best_len = 0
    best_render = ""
    best_visible = 0
    best_at = 0
    segments = []
    for i, seg in enumerate(renderer.scope_segments):
        rendered = _strip_boilerplate_lines(_cleanup(seg), site_links)
        scored = (
            rendered
            if scoring is renderer
            else _strip_boilerplate_lines(_cleanup(scoring.scope_segments[i]), site_links)
        )
        if site_links is not None:
            scored = site_links.clean(scored)
        scored = _fold_kept_spaces(scored)
        visible = _visible_chars(scored)
        prose = visible - scoring.scope_heading_prose[i]
        size = len(scored) + min(scoring.scope_dropped[i], len(scored))
        if seg.strip():
            segments.append(
                (size, prose, rendered, scored, renderer.scope_signatures[i], i, visible)
            )
        if prose < _MIN_MAIN_CONTENT_CHARS:
            continue
        if size > best_len:
            best_len = size
            best_render = rendered
            best_visible = visible
            best_at = i

    def with_headline(at: int, render: str, visible: int) -> str:
        if not render or _has_h1(site_links.clean(render) if site_links is not None else render):
            return render
        return (
            _headline_before(source_html, renderer, at, visible, site_links, span_char_limit)
            + render
        )

    posts = _thread_posts(segments, best_at) if best_len else []
    marked = len(posts) > 1
    if not marked and len(segments) == 2 and _is_thread_pair(segments):
        posts = segments
    thread = None
    if len(posts) > 1:
        # the page headline leads the opening post even when a reply has a heading of its own
        lead = with_headline(posts[0][5], posts[0][2], sum(post[6] for post in posts))
        thread = (
            sum(post[0] for post in posts),
            "\n\n".join([lead] + [post[2] for post in posts[1:]]),
            marked,
        )
    return (
        best_len,
        with_headline(best_at, best_render, best_visible),
        sum(1 for seg in renderer.scope_segments if seg.strip()),
        best_visible,
        thread,
    )


def _thread_posts(segments: list, best_at: int) -> list:
    """the selected post and every post beside it under the same parent, in page order, at any length"""
    best = next(seg for seg in segments if seg[5] == best_at)
    (_, _, _, _, (shape0, parent0, post0), _, _) = best
    if not post0:
        return []
    return [
        seg
        for seg in segments
        if seg is best
        or (
            seg[4][2]
            and seg[4][1] == parent0
            # the same class or itemtype: a reply form or a different widget beside the posts stays out
            and (
                not set(shape0[0]).isdisjoint(seg[4][0][0])
                or (shape0[1] and shape0[1] == seg[4][0][1])
            )
        )
    ]


def _is_thread_pair(segments: list) -> bool:
    (
        (_, prose0, _, text0, (shape0, parent0, _), _, _),
        (_, prose1, _, text1, (shape1, parent1, _), _, _),
    ) = segments
    return (
        parent0 == parent1
        and _LINK_DESTINATION.sub("]", text0) != _LINK_DESTINATION.sub("]", text1)
        and min(prose0, prose1) >= _MIN_THREAD_POST_CHARS
        and max(prose0, prose1) >= _MIN_MAIN_CONTENT_CHARS
        # posts share a class and per-post metadata (itemtype or data-* names); a reused class alone is a card
        and not set(shape0[0]).isdisjoint(shape1[0])
        and any(part and part == other for part, other in zip(shape0[1:], shape1[1:]))
    )


_H1_LINE = re.compile(r"\[?#[ \t]+\S")
# a logo heading opens with a link; a forum's literal [SOLVED] prefix does not
_PLAIN_H1 = re.compile(r"#[ \t]+(?!\[[^\]\n]*\]\()\S")
_LINK_TEXT = re.compile(r"\[([^\[\]]*)\]\(")
_LINK_ONLY_ITEM = re.compile(r"[ \t]*[*-] \[[^\]]*\]\([^)]*\)[ \t]*$")


def _has_h1(markdown: str) -> bool:
    fence = 0
    for line in markdown.split("\n"):
        moved = _fence_state(line, fence)
        if moved == fence and not fence and _H1_LINE.match(line):
            return True
        fence = moved
    return False


def _source_index(source_html: str, pos: tuple[int, int]) -> int:
    line, offset = pos
    at = 0
    for _ in range(line - 1):
        at = source_html.index("\n", at) + 1
    return at + offset


def _headline_before(
    source_html: str,
    renderer: _MarkdownRenderer,
    at: int,
    seg_visible: int,
    site_links: SiteLinks | None,
    span_char_limit: int | None,
) -> str:
    h1 = max((pos for pos in renderer.h1_starts if pos < renderer.scope_starts[at]), default = None)
    if h1 is None:
        return ""
    # a sibling scope in between is the selection's call, not part of the headline
    end = min(pos for pos in renderer.scope_starts if pos > h1)
    # rendered directly: _render would evict the page from the title-button and tab-label caches
    lead_renderer = _MarkdownRenderer(
        strip_header = True,
        site_links = site_links,
        span_char_limit = _MAX_SPAN_CHARS if span_char_limit is None else span_char_limit,
    )
    lead_renderer.feed(
        source_html[_source_index(source_html, h1) : _source_index(source_html, end)]
    )
    lead_renderer.close()
    lead_renderer.flush_pending()
    lead = _strip_boilerplate_lines(_cleanup("".join(lead_renderer._out)), site_links)
    clean = site_links.clean if site_links is not None else str
    lead = "\n".join(line for line in lead.split("\n") if not _LINK_ONLY_ITEM.match(clean(line)))
    measured = clean(lead)
    visible = _visible_chars(measured)
    linked = sum(len(text) for text in _LINK_TEXT.findall(measured))
    # a logo h1 and the menu after it are mostly link text
    if not _PLAIN_H1.match(measured) or visible > seg_visible or 2 * linked > visible:
        return ""
    return _BLANK_LINE_RUN.sub("\n\n", lead).strip() + "\n\n"


def _render_main_document(
    source_html: str,
    site_links: SiteLinks | None,
    span_char_limit: int,
    tokens: _TokenLog | None = None,
) -> tuple[int, str]:
    renderer = _new_renderer(source_html, None, True, site_links, span_char_limit, tokens = tokens)
    rendered = _strip_boilerplate_lines(_cleanup("".join(renderer._out)), site_links)
    scoring = (
        _new_renderer(
            source_html,
            None,
            True,
            span_char_limit = 0,
            header_decisions = renderer.header_decisions,
            tokens = tokens,
        )
        if renderer._has_generated_spans
        else renderer
    )
    scored = (
        rendered
        if scoring is renderer
        else _strip_boilerplate_lines(_cleanup("".join(scoring._out)), site_links)
    )
    if site_links is not None:
        scored = site_links.clean(scored)
    return _visible_chars(scored), rendered


def _fold_kept_spaces(text: str) -> str:
    """Scoring view of *text*: a space run holding U+00A0 or another kept Unicode space is layout
    padding, so it counts as one space, while pure ASCII runs (code indentation) stay as rendered."""
    if text.isascii() or not _KEPT_SPACE.search(text):
        return text
    return _KEPT_SPACE_RUN.sub(" ", text)


def _visible_chars(text: str) -> int:
    """count visible nonblank characters without link targets; callers subtract tracked heading prose."""
    text = _fold_kept_spaces(text)
    return sum(_visible_len(line) for line in text.split("\n") if line.strip())


_BACKTICK_RUN = re.compile(r"`+")


def _fence_for(raw: str) -> str:
    """Must outrun backtick runs in raw (CommonMark), or a literal fence line closes it early."""
    if "`" not in raw:
        return "```"
    return "`" * max(3, max(map(len, _BACKTICK_RUN.findall(raw))) + 1)


def _visible_len(line: str) -> int:
    """Visible length without Markdown link destinations: a tracking URL is not prose; scan is linear."""
    if "[" not in line and "\\" not in line:
        return len(line)
    total, i, n = 0, 0, len(line)
    open_bracket = False
    closes = None
    while i < n:
        if line[i] == "\\":
            total += 2
            i += 2
            continue
        if line[i] == "[":
            open_bracket = True
        # With no opening bracket, "](" is literal and the parens after it are prose.
        if open_bracket and line[i] == "]" and i + 1 < n and line[i + 1] == "(":
            if closes is None:
                # Destinations may hold balanced or escaped parens, so the first ) does not end them.
                j, depth = i + 2, 1
                while j < n and depth:
                    char = line[j]
                    if char == "\\":
                        j += 2
                        continue
                    depth += (char == "(") - (char == ")")
                    j += 1
                if depth:
                    # Unclosed: later candidates would rescan this tail, so index it once.
                    closes = _destination_ends(line)
            else:
                j = closes.get(i + 2, -1)
                depth = j < 0
            if depth:
                total += 1
                i += 1
                continue
            i = j
            open_bracket = False
            continue
        total += 1
        i += 1
    return total


def _destination_ends(line: str) -> dict:
    """Where a scan from each position closes: the paren-depth prefix sum first drops below its start."""
    steps: list[int] = []
    sums: list[int] = []
    depth, k, n = 0, 0, len(line)
    while k < n:
        steps.append(k)
        sums.append(depth)
        char = line[k]
        if char == "\\":
            k += 2
            continue
        depth += (char == "(") - (char == ")")
        k += 1
    ends: dict = {}
    first_at: dict = {}  # prefix sum -> earliest later step index
    sums.append(depth)
    for m in range(len(steps), -1, -1):
        if m < len(steps):
            after = first_at.get(sums[m] - 1)
            if after is not None:
                ends[steps[m]] = steps[after - 1] + 1
        first_at[sums[m]] = m
    return ends


# Scoped conversions shorter than this are rejected as main content, e.g. an empty article stub
_MIN_MAIN_CONTENT_CHARS = 200
_MIN_THREAD_POST_CHARS = 40
# link targets differ between copies of one story (tracking parameters), so duplicates compare without them
_LINK_DESTINATION = re.compile(r"\]\([^()\n]*\)")
# absent text = no such tag can tokenize, so that scope finds nothing and its pass is skipped
_ARTICLE_START = re.compile(r"<article", re.IGNORECASE)
_MAIN_START = re.compile(r"<main", re.IGNORECASE)
# absent text = no generated span cells, so a pass needs no span-free scoring re-render
_SPAN_ATTR = re.compile(r"(?:col|row)span", re.IGNORECASE)
_NOSCRIPT_TAG = re.compile(r"<(/?)noscript\b", re.IGNORECASE)
# html.unescape raises past int()'s digit limit (never below 640), leading zeros included.
_LONG_DECIMAL_REF = re.compile(r"&#([0-9]{641,})")


def _short_decimal_ref(match: re.Match[str]) -> str:
    """Leading zeros dropped; 8+ digits give U+FFFD, as html.unescape does past U+10FFFF."""
    digits = match.group(1).lstrip("0") or "0"
    return "&#" + (digits if len(digits) < 8 else "65533")


def _keeps_in_order(opened: str, closed: str) -> bool:
    """every closed word appears in opened in order; inline labels may sit between them"""
    words = iter(opened.split())
    return all(word in words for word in closed.split())


def _render_body(
    source_html: str, main_content: bool, site_links: SiteLinks | None, span_limit: int
) -> str:
    rendered = ""
    full_rendered = ""
    if main_content:
        has_article = _ARTICLE_START.search(source_html) is not None
        # without <article> the first pass may be followed by a title rescan or the whole-page pass
        tokens = _TokenLog(armed = not has_article)
        disclosed_only = False
        if has_article:
            revealed: list[bool] = []
            length, rendered, articles, article_visible, thread = _select_main_scope_render(
                source_html, "article", site_links, span_limit, tokens, revealed = revealed
            )
            # an article eligible only through disclosure labels or answers kept here must not outrank <main>
            if length >= _MIN_MAIN_CONTENT_CHARS and articles <= 1 and any(revealed):
                token = _DISCLOSURES_OFF.set(True)
                try:
                    closed_length = _select_main_scope_render(
                        source_html, "article", None, span_limit
                    )[0]
                finally:
                    _DISCLOSURES_OFF.reset(token)
                disclosed_only = closed_length < _MIN_MAIN_CONTENT_CHARS
        else:
            length, rendered, articles, article_visible, thread = 0, "", 0, 0, None
        if length < _MIN_MAIN_CONTENT_CHARS or articles > 1 or disclosed_only:
            if _MAIN_START.search(source_html) is not None:
                main_length, main_rendered, _, main_visible, _ = _select_main_scope_render(
                    source_html, "main", site_links, span_limit, tokens
                )
            else:
                main_length, main_rendered, main_visible = 0, "", 0
                # the whole-page pass follows and re-renders span pages to score them
                tokens.armed = tokens.armed or _SPAN_ATTR.search(source_html) is not None
            if articles > 2 and main_length < _MIN_MAIN_CONTENT_CHARS:
                main_length, full_rendered = _render_main_document(
                    source_html, site_links, span_limit, tokens
                )
                main_rendered = full_rendered
                main_visible = main_length
            if main_length >= _MIN_MAIN_CONTENT_CHARS and (
                length < _MIN_MAIN_CONTENT_CHARS
                or disclosed_only
                or main_visible > 2 * article_visible
            ):
                length, rendered = main_length, main_rendered
            # posts marked up as posts are a thread anywhere; the unmarked two-post rule holds only without <main>
            elif thread is not None and (thread[2] or main_length < _MIN_MAIN_CONTENT_CHARS):
                length, rendered = thread[:2]
        if length < _MIN_MAIN_CONTENT_CHARS:
            if not full_rendered:
                _, full_rendered = _render_main_document(
                    source_html, site_links, span_limit, tokens
                )
            rendered = full_rendered
    else:
        rendered = _render(source_html, None, site_links = site_links, span_char_limit = span_limit)
    return rendered


def _read_disclosures(
    render: Callable[[], tuple[int, str]], site_links: SiteLinks | None
) -> tuple[tuple[int, str], tuple[int, str] | None]:
    """(chosen, closed): the render with disclosures read unless that drops text the closed render keeps"""
    kept: list[bool] = []
    token = _DISCLOSURES_KEPT.set(kept)
    try:
        opened = render()
    finally:
        _DISCLOSURES_KEPT.reset(token)
    if not kept:
        return opened, None
    token = _DISCLOSURES_OFF.set(True)
    try:
        closed = render()
    finally:
        _DISCLOSURES_OFF.reset(token)
    clean = site_links.clean if site_links is not None else str
    if closed[1].strip() and not _keeps_in_order(clean(opened[1]), clean(closed[1])):
        return closed, closed
    return opened, closed


# React sends late parts hidden, then a script call names the placeholder each one replaces
_REACT_MOVE = re.compile(r'\$R([CRS])\("([^"]+)","([^"]+)"')
_REACT_TOKEN = re.compile(
    r'<(?:!--(?:(?P<end>/[$&]-->)|[$&][?!~]?-->(?P<slot><template id="([^"]+)"></template>)?)?'
    r'|template id="(?P<segment>[^"]+)"></template>'
    r"|(?P<raw>script|style|textarea|title)\b"
    r"|(?P<close>/?)(?P<tag>div|table|tbody|tr|colgroup|svg|math)\b)",
    re.IGNORECASE,
)
_REACT_PART = re.compile(
    r"<(?:(?:div|table) hidden|(?<=<table hidden><)(?:tbody|tr|colgroup)"
    r'|(?:svg|math) aria-hidden="true" style="display:none") id="([^"]+)">'
)


def _place_streamed_parts(source_html: str) -> str:
    if _REACT_MOVE.search(source_html) is None:
        return source_html
    part_for: dict[str, str] = {}
    slots: dict[str, tuple[int, int]] = {}
    parts: dict[str, tuple[int, int, int, int]] = {}
    boundaries: list[tuple[str, int] | None] = []
    open_tags: dict[str, list[tuple[str, int, int] | None]] = defaultdict(list)
    pos = 0
    while (token := _REACT_TOKEN.search(source_html, pos)) is not None:
        start, pos = token.span()
        if token["raw"]:
            end = re.compile(f"</{token['raw']}", re.IGNORECASE).search(source_html, pos)
            if end is None:
                break
            if token["raw"].lower() == "script":
                for kind, first, second in _REACT_MOVE.findall(source_html, pos, end.start()):
                    slot, part = (second, first) if kind == "S" else (first, second)
                    part_for.setdefault(slot, part)
            pos = end.end()
        elif token["tag"]:
            opened = open_tags[token["tag"].lower()]
            if not token["close"]:
                part = _REACT_PART.match(source_html, start)
                opened.append((part[1], start, part.end()) if part else None)
            elif opened and (part := opened.pop()):
                parts.setdefault(
                    part[0], (*part[1:], start, source_html.find(">", pos, pos + 99) + 1 or pos)
                )
        elif token["segment"]:
            slots.setdefault(token["segment"], (start, pos))
        elif token["end"]:
            if boundaries and (slot := boundaries.pop()):
                slots.setdefault(slot[0], (slot[1], start))
        elif token[0] != "<!--":
            boundaries.append((token[3], token.start("slot")) if token["slot"] else None)
        else:
            pos = source_html.find("-->", start + 2) + 3
            if pos < 3:
                break

    slot_for = {part: slot for slot, part in part_for.items() if slot in slots and part in parts}
    cuts = []
    for part, slot in slot_for.items():
        opening, inner, closing, closed = parts[part]
        cuts += [(*slots[slot], (inner, closing)), (opening, closed, None)]
    cuts.sort()
    starts = [cut[0] for cut in cuts]
    out = []
    spans = [(0, len(source_html))]
    while spans:
        lo, hi = spans.pop()
        at = bisect_left(starts, lo)
        if at == len(cuts) or starts[at] >= hi:
            out.append(source_html[lo:hi])
            continue
        start, end, moved_in = cuts[at]
        cuts[at] = (start, end, None)
        out.append(source_html[lo:start])
        spans.append((end, hi))
        if moved_in:
            spans.append(moved_in)
    return "".join(out)


def html_to_markdown(
    source_html: str,
    *,
    main_content: bool = False,
    site_links: SiteLinks | None = None,
    max_span_chars: int | None = None,
) -> str:
    """convert HTML to Markdown; main_content prefers a dominant article or main subtree, site_links records same-site links without changing output, and max_span_chars limits generated table cells."""
    source_html = source_html.replace("\r\n", "\n").replace("\r", "\n")
    source_html = _place_streamed_parts(source_html)
    source_html = _LONG_DECIMAL_REF.sub(_short_decimal_ref, source_html)
    span_limit = 2 * len(source_html)
    if max_span_chars is not None:
        span_limit = min(span_limit, max_span_chars)
    has_noscript = _NOSCRIPT_TAG.search(source_html) is not None
    opened, closed = _read_disclosures(
        lambda: (0, _render_body(source_html, main_content, site_links, span_limit)), site_links
    )
    rendered = opened[1]
    opened_reads = closed is None
    if not opened_reads and not closed[1].strip():
        clean = site_links.clean if site_links is not None else str
        opened_reads = _visible_chars(clean(rendered)) >= _MIN_MAIN_CONTENT_CHARS
        # stray labels must not stand in for the empty page the noscript and caller fallbacks expect
        if has_noscript or not opened_reads:
            rendered = closed[1]
    if has_noscript and not rendered.strip():
        # read whole: scoped, a link card's <article> inside one post would stand in for the thread
        exposed = _NOSCRIPT_TAG.sub(r"<\1div", source_html)

        def render_fallback() -> tuple[int, str]:
            if main_content:
                return _render_main_document(exposed, site_links, span_limit)
            text = _render(exposed, None, site_links = site_links, span_char_limit = span_limit)
            return _visible_chars(site_links.clean(text) if site_links is not None else text), text

        (visible, fallback), _ = _read_disclosures(render_fallback, site_links)
        if visible >= _MIN_MAIN_CONTENT_CHARS:
            rendered = fallback
        elif opened_reads and opened[1].strip():
            rendered = opened[1]
    return site_links.finish(rendered) if site_links is not None else rendered
