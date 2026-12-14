# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reads English UI strings by dotted key from en.ts, so tests track the key, not retyped wording."""

from __future__ import annotations

import functools
import json
import re
import string
from pathlib import Path

_EN_DIR = Path(__file__).resolve().parents[2] / "studio" / "frontend" / "src" / "i18n" / "en"

# The English catalog is split into the startup part and the part that loads with lazy surfaces
# (src/i18n/README.md); a key lives in exactly one of them.
EN_CATALOG_PARTS = (_EN_DIR / "startup.ts", _EN_DIR / "surfaces.ts")
EN_LOCALE_TS = EN_CATALOG_PARTS[0]

_QUOTED = r"""(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)"""

# A block comment stops at its own `*/`; a lazy `.*?` would swallow code to a later close.
_TRIVIA = r"(?:\s|//[^\n]*|/\*(?:[^*]|\*(?!/))*\*/)*"

_TOKEN = re.compile(
    rf"""
      (?P<comment>//[^\n]*|/\*.*?\*/)
    | (?P<key>(?:[A-Za-z_$][\w$]*|{_QUOTED})){_TRIVIA}:
    | (?P<string>{_QUOTED})
    | (?P<open>\{{)
    | (?P<close>\}})
    | (?P<spread>\.\.\.)
    """,
    re.VERBOSE | re.DOTALL,
)

_STARTS_VALUE = re.compile(rf"{_TRIVIA}[\"'`{{]", re.S)
_ENDS_PROPERTY = re.compile(rf"{_TRIVIA}(?:,|\}}|$)", re.S)

_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}


class _Interpolated(str):
    """A template literal with `${...}` in it: not a label a test can match as written."""


class _Expression(str):
    """A value built from more than one literal: not something this reader evaluates."""


def _decode(literal: str) -> str:
    """Decodes a JS string literal in any quote style, since English with double quotes uses single."""
    body = literal[1:-1]
    out = []
    interpolated = False
    index = 0
    while index < len(body):
        char = body[index]
        if char == "$" and body[index + 1 : index + 2] == "{" and literal.startswith("`"):
            interpolated = True
        if char == "\\" and index + 1 < len(body):
            nxt = body[index + 1]
            if body.startswith("\r\n", index + 1):
                index += 3
                continue
            if nxt in "\n\r\u2028\u2029":
                index += 2
                continue
            braced = re.match(r"u\{([0-9A-Fa-f]{1,6})\}", body[index + 1 :])
            if braced:
                out.append(chr(int(braced.group(1), 16)))
                index += 1 + braced.end()
                continue
            if (
                nxt == "x"
                and len(body[index + 2 : index + 4]) == 2
                and all(c in string.hexdigits for c in body[index + 2 : index + 4])
            ):
                out.append(chr(int(body[index + 2 : index + 4], 16)))
                index += 4
                continue
            if (
                nxt == "u"
                and len(body[index + 2 : index + 6]) == 4
                and all(c in string.hexdigits for c in body[index + 2 : index + 6])
            ):
                out.append(chr(int(body[index + 2 : index + 6], 16)))
                index += 6
                continue
            out.append(_ESCAPES.get(nxt, nxt))
            index += 2
            continue
        out.append(char)
        index += 1
    # Join valid UTF-16 surrogate pairs (`\uD83D\uDE00`) into one code point.
    value = "".join(out).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    if interpolated:
        return _Interpolated(value)
    return value


def _flatten(source: str) -> dict[str, str]:
    strings: dict[str, str] = {}
    path: list[str | None] = []
    pending: str | None = None
    pos = 0
    while True:
        match = _TOKEN.search(source, pos)
        if match is None:
            break
        pos = match.end()
        kind = match.lastgroup
        if kind == "comment":
            continue
        if kind == "key":
            raw = match.group("key")
            pending = raw if raw[0] not in "\"'`" else _decode(raw)
            if not _STARTS_VALUE.match(source, match.end()):
                dotted = ".".join(p for p in [*path, pending] if p is not None)
                strings[dotted] = _Expression("")
                pending = None
        elif kind == "open":
            path.append(pending)
            pending = None
        elif kind == "close":
            if path:
                path.pop()
            pending = None
        elif kind == "spread":
            prefix = ".".join(p for p in path if p is not None)
            for dotted, value in strings.items():
                if not prefix or dotted.startswith(prefix + "."):
                    strings[dotted] = _Expression(value)
            pending = None
        elif kind == "string":
            if pending is not None:
                dotted = ".".join(p for p in [*path, pending] if p is not None)
                value = _decode(match.group("string"))
                # A plain value must be followed by the property terminator; anything else is an expression.
                if not _ENDS_PROPERTY.match(source, match.end()):
                    value = _Expression(value)
                strings[dotted] = value
            pending = None
    return strings


def en_source() -> str:
    """Source text of the whole English catalog, for checks that read text rather than one key."""
    return "\n".join(part.read_text(encoding = "utf-8") for part in EN_CATALOG_PARTS)


@functools.lru_cache(maxsize = None)
def _catalog(path: str) -> dict[str, str]:
    return _flatten(Path(path).read_text(encoding = "utf-8"))


def en_string(key: str, catalog: Path | None = None) -> str:
    """Returns English for a dotted key; a missing key raises, as an empty string matches any locator."""
    if catalog is None:
        strings: dict[str, str] = {}
        for part in EN_CATALOG_PARTS:
            strings.update(_catalog(str(part)))
        catalog = _EN_DIR
    else:
        strings = _catalog(str(catalog))
    if key not in strings:
        raise KeyError(f"the en catalog no longer defines {key!r} ({catalog})")
    value = strings[key]
    if isinstance(value, _Interpolated):
        raise ValueError(
            f"{key!r} is a template with ${{...}} in it, not a fixed label ({catalog})"
        )
    if isinstance(value, _Expression):
        raise ValueError(f"{key!r} is an expression, not a single string literal ({catalog})")
    return str(value)


def aria_label_selector(label: str) -> str:
    """Quotes the label as a CSS string so catalog text cannot end it early or match another control."""
    if any("\ud800" <= char <= "\udfff" for char in label):
        raise ValueError(f"a CSS selector cannot match a label with a lone surrogate: {label!r}")
    if "\0" in label:
        raise ValueError(f"a CSS selector cannot match a label containing NUL: {label!r}")
    quoted = "".join(
        "\\" + char
        if char in '\\"'
        # CSS reads CR, LF and FF as line breaks, which end a string; write controls as code points.
        else f"\\{ord(char):x} "
        if ord(char) < 0x20 or char == "\x7f"
        else char
        for char in label
    )
    return f'[aria-label="{quoted}"]'
