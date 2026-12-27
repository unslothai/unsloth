# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A code call that stands, as a call, in a page, a file or the user's text is a quote, not the model's decision."""

from __future__ import annotations

import json
import re
from itertools import chain
from typing import Any, Collection, Iterable, Iterator, Mapping, Optional, Sequence

from core.inference.context_window import _DID_NOT_RUN_MARKERS, is_loop_notice

_LOOK_UP = "search_conversation"
QUOTABLE_TOOLS = frozenset({"python", "terminal", "edit_file"})

_UNICODE = re.compile(r"(?<!\\)\\+u([0-9a-fA-F]{4})")
# An edit that did not fit its file was let through too.
_REFUSED = {"not executed", "calls ran, because they were written as", *_DID_NOT_RUN_MARKERS} - {
    "nothing was written"
}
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
    "channel",
    "commentary",
    "constrain",
    "message",
    "true",
    "false",
    "null",
    "none",
)
# An argument that is no text, which the call may leave out.
_OTHER = r"(?<!\w)\w{1,64}[:=>](?:true|false|null|none|\d+)\b"
_LETTER = re.compile(r"[^\W\d_]")
_OPENS, _CLOSES = r"(?<=[:=>(\[{,])", ("", *",}])<")
_GAP, _HEAD, _PIECE = 400, 32, 100_000
# A text that takes more tries than this to read is taken for a quote.
_TRIES = 200_000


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


def _texts(messages: Iterable[Mapping[str, Any]]) -> Iterator[tuple[int, str]]:
    called: dict = {}
    for at, message in enumerate(messages):
        for call in message.get("tool_calls") or ():
            called[call.get("id")] = (call.get("function") or {}).get("name")
        # The loop lists calls it did not run, for the model to make again.
        if message.get("role") not in ("user", "tool") or is_loop_notice(message):
            continue
        # It shows earlier messages of this chat, which are read themselves, and writes out the model's own calls.
        if (message.get("name") or called.get(message.get("tool_call_id"))) == _LOOK_UP:
            continue
        content = message.get("content")
        for part in content if isinstance(content, list) else (content,):
            text = part.get("text") if isinstance(part, Mapping) else part
            if isinstance(text, str) and text:
                yield at, text


def _near(text: str, word: str, reach: int) -> Iterator[str]:
    """The parts of text around each place of word, joined where they touch, but none very long."""
    at, longest = text.find(word), max(_PIECE, 2 * reach)
    while at >= 0:
        begin = end = at
        while 0 <= at <= end + 2 * reach and at <= begin + longest:
            end = at
            at = text.find(word, at + max(1, len(word)))
        yield text[max(0, begin - reach) : end + len(word) + reach]


class _Call:
    """Finds the name and the values with nothing but call syntax between, the values in any order."""

    def __init__(self, names: Iterable[str], values: Iterable[str], keys: Iterable[str]):
        self.values, self.tries = sorted(set(values), key = len, reverse = True), 0
        self._heads: dict[str, list[str]] = {}
        for value in self.values:
            self._heads.setdefault(value[:_HEAD], []).append(value)
        self._sizes = {len(head) for head in self._heads}
        # One value can be a part of another and is then not seen by itself.
        self._around = {v: [o for o in self.values if v in o and v != o] for v in self.values}
        name = "|".join(map(re.escape, names))
        heads = "|".join(map(re.escape, sorted(self._heads, key = len, reverse = True)))
        words = "|".join(map(re.escape, sorted({*_SYNTAX, *keys}, key = len, reverse = True)))
        # Without white space the name touches the words around it.
        self._items = re.compile(f"{_OPENS}({heads})|{name}")
        self._syntax = re.compile(f"{_OTHER}|{words}")

    def _is_syntax(self, text: str) -> bool:
        return len(text) <= _GAP and not _LETTER.search(self._syntax.sub(" ", text))

    def _found(self, text: str) -> Iterator[tuple[int, int, Optional[str]]]:
        """Begin, end and value of each item; the value of the name is None."""
        at = 0
        while match := self._items.search(text, at):
            begin, at = match.start(), match.end()
            if match[1] is None:
                yield begin, at, None
                continue
            at = begin + 1
            found = 0
            for size in self._sizes:
                for value in self._heads.get(text[begin : begin + size], ()):
                    self.tries += 1
                    end = begin + len(value)
                    # As a whole, not as the begin of a longer one.
                    if text.startswith(value, begin) and text[end : end + 1] in _CLOSES:
                        found = max(found, end)
            if found:
                at = found
                yield begin, at, text[begin:at]

    def _all_in(self, seen: set[str]) -> bool:
        return bool(seen) and all(
            value in seen or any(other in seen for other in self._around[value])
            for value in self.values
        )

    def stands_in(self, text: str) -> bool:
        if not all(value in text for value in self.values):
            return False
        seen, opening, last = set(), None, 0
        for begin, end, value in chain(self._found(text), [(len(text), len(text), None)]):
            if self.tries > _TRIES:
                return True
            between, last = text[last:begin], end
            follows = value is not None and (seen or opening is not None)
            if follows and self._is_syntax(between):
                seen.add(value)
                if opening is not None and len(opening) < _GAP:
                    opening += between
                continue
            if self._all_in(seen):
                if re.search(r"[{<\[]|\(.*=", opening or ""):
                    return True
                # The name may stand behind the arguments.
                named = value is None and "}" in between and "name" in between
                if named and begin < len(text) and self._is_syntax(between):
                    return True
            seen, opening = (set(), "") if value is None else ({value}, None)
        return False


def _values(arguments: Any, keys: set) -> tuple[list[str], list[str]]:
    """The texts of the arguments, and how they are compared; without a text, the numbers."""
    leaves = list(_leaves(arguments, keys))
    strings = [leaf for leaf in leaves if isinstance(leaf, str)]
    return strings, [
        value
        for value in map(_tight, strings or map(json.dumps, leaves))
        if value and (not strings or value not in ("true", "false"))
    ]


def ran_before(
    names: Collection[str], arguments: Any, messages: Iterable[Mapping[str, Any]]
) -> bool:
    """The model has made this call before and it was let through."""
    wanted, open_calls = set(_values(arguments, set())[1]), {}
    for message in messages:
        for call in message.get("tool_calls") or ():
            open_calls[call.get("id")] = call.get("function") or {}
        made = open_calls.pop(message.get("tool_call_id"), None)
        if message.get("role") != "tool" or not made or made.get("name") not in names:
            continue
        content = message.get("content")
        if isinstance(content, str) and any(sign in content[:200].lower() for sign in _REFUSED):
            continue
        try:
            given = json.loads(made.get("arguments") or "{}")
        except (TypeError, ValueError):
            given = made.get("arguments")
        if wanted <= set(_values(given, set())[1]):
            return True
    return False


def is_quoted_call(
    names: Collection[str], arguments: Any, messages: Sequence[Mapping[str, Any]]
) -> bool:
    """The call stands in a text of the chat, and the model had not made it before that text came."""
    keys: set = set()
    strings, values = _values(arguments, keys)
    if not values:
        return False
    # Cheap for a long chat: only what stands around the rarer of two words is read closely.
    rare = max(_WORD.findall("\n".join(strings)), key = len, default = "")
    reach = 4 * sum(map(len, strings)) + 2 * _GAP
    call = None
    for at, text in _texts(messages):
        name = next((name for name in names if name in text), None)
        if name is None or rare not in text:
            continue
        call = call or _Call(map(_tight, names), values, filter(None, keys))
        if rare and text.count(rare) < text.count(name):
            name = rare
        if any(call.stands_in(_tight(part)) for part in _near(text, name, reach)):
            return not ran_before(names, arguments, messages[: at + 1])
    return False
