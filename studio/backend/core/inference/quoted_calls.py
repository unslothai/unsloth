# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A code call that stands, as a call, in a page, a file or the user's text is a quote, not the model's decision."""

from __future__ import annotations

import json
import re
from typing import Any, Collection, Iterable, Iterator, Mapping, Optional

QUOTABLE_TOOLS = frozenset({"python", "terminal", "edit_file"})

_UNICODE = re.compile(r"\\+u([0-9a-fA-F]{4})")
# White space, quotes and JSON escaping, once or more: they change when a call is copied.
_LOOSE = re.compile(r"(?:\\+[nrtbf]?|[\s\"'`\u201c\u201d]|<\|\"\|>|</?escape>)+")
_WORD = re.compile(r"[A-Za-z0-9_.:-]+")
_SYNTAX = (
    "function",
    "functions",
    "parameter",
    "parameters",
    "arguments",
    "argument",
    "args",
    "arg",
    "name",
    "type",
    "input",
    "invoke",
    "call",
    "calls",
    "tool",
    "key",
    "value",
    "id",
    "string",
    "json",
)
# An argument that is no text, which the call may leave out.
_OTHER = re.compile(r"\w+[:=](?:true|false|null|none|\d+)\b")
_LETTER = re.compile(r"[^\W\d_]")
_GAP = 400


def _tight(text: str) -> str:
    if "\\u" in text:
        text = _UNICODE.sub(lambda match: chr(int(match[1], 16)), text)
    return _LOOSE.sub("", text).lower()


def _leaves(value: Any, keys: set) -> Iterator[Any]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            keys.add(_tight(str(key)))
            yield from _leaves(item, keys)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item, keys)
    else:
        yield value


def _texts(messages: Iterable[Mapping[str, Any]]) -> Iterator[str]:
    for message in messages:
        if message.get("role") not in ("user", "tool"):
            continue
        content = message.get("content")
        for part in content if isinstance(content, list) else (content,):
            text = part.get("text") if isinstance(part, Mapping) else part
            if isinstance(text, str) and text:
                yield text


def _near(text: str, word: str, reach: int) -> Iterator[str]:
    """The parts of text around each place of word, joined where they touch."""
    at = text.find(word)
    while at >= 0:
        begin = end = at
        while 0 <= at <= end + 2 * reach:
            end = at
            at = text.find(word, at + max(1, len(word)))
        yield text[max(0, begin - reach) : end + len(word) + reach]


def _is_syntax(text: str, words: re.Pattern) -> bool:
    return not _LETTER.search(words.sub(" ", _OTHER.sub(" ", text)))


def _ends(text: str, start: int, values: list[str], words: re.Pattern) -> Optional[tuple[int, str]]:
    """Where the values end if they follow start in order with nothing but call syntax between."""
    between = []
    for value in values:
        at = text.find(value, start, start + _GAP + len(value))
        if at < 0 or not _is_syntax(text[start:at], words):
            return None
        between.append(text[start:at])
        start = at + len(value)
    return start, "".join(between)


def _holds(text: str, values: list[str], called: re.Pattern, words: re.Pattern) -> bool:
    for match in called.finditer(text):
        found = _ends(text, match.end(), values, words)
        if found and (re.search(r"[{<\[]", found[1]) or re.search(r"\(.*=", found[1])):
            return True
    # The name may stand behind the arguments.
    at = text.find(values[0])
    while at >= 0:
        found = _ends(text, at, values, words)
        last = found and called.search(text, found[0], found[0] + _GAP)
        behind = text[found[0] : last.start()] if last else ""
        if "}" in behind and "name" in behind and _is_syntax(behind, words):
            return True
        at = text.find(values[0], at + 1)
    return False


def is_quoted_call(
    names: Collection[str], arguments: Any, messages: Iterable[Mapping[str, Any]]
) -> bool:
    keys: set = set()
    leaves = list(_leaves(arguments, keys))
    strings = [leaf for leaf in leaves if isinstance(leaf, str)]
    values = [
        value
        for value in map(_tight, strings or map(json.dumps, leaves))
        if value and (not strings or value not in ("true", "false"))
    ]
    if not values:
        return False
    # Cheap for a long chat: only what stands around the rarer of two words is read closely.
    rare = max(_WORD.findall("\n".join(strings)), key = len, default = "")
    reach = 4 * sum(map(len, strings)) + 2 * _GAP
    called = words = None
    for text in _texts(messages):
        name = next((name for name in names if name in text), None)
        if name is None or rare not in text:
            continue
        if words is None:
            known = sorted({*_SYNTAX, *filter(None, keys)}, key = len, reverse = True)
            words = re.compile("|".join(map(re.escape, known)))
            spelled = "|".join(re.escape(_tight(name)) for name in names)
            called = re.compile(rf"(?<![^\W_])(?:{spelled})(?![^\W_])")
        if rare and text.count(rare) < text.count(name):
            name = rare
        if any(_holds(_tight(part), values, called, words) for part in _near(text, name, reach)):
            return True
    return False
