# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A code call written in a page, a file or the user's text is a quote, not the model's decision."""

from __future__ import annotations

import json
import re
from itertools import chain
from typing import Any, Collection, Iterable, Iterator, Mapping, Optional, Sequence

from core.inference.context_window import _DID_NOT_RUN_MARKERS, _is_edit_receipt, is_loop_notice

_LOOK_UP = "search_conversation"
# A number in these is only a time limit; for other tools it counts.
QUOTABLE_TOOLS = frozenset({"python", "terminal", "edit_file"})

_UNICODE = re.compile(r"(?<!\\)\\+u([0-9a-fA-F]{4})")
_AMP = re.compile(r"&(?:amp;)+")
_CODE = re.compile(r"&#(?:(\d{2,3})|x([0-9a-fA-F]{2}));")
_ENTITIES = (("&quot;", '"'), ("&apos;", "'"), ("&lt;", "<"), ("&gt;", ">"), ("&nbsp;", " "))
_FULL_WIDTH = tuple(
    zip("\uff1a\uff0c\uff1d\uff5c\uff1c\uff1e\uff08\uff09\uff3b\uff3d\uff5b\uff5d", ":,=|<>()[]{}")
)
# An edit that did not fit its file was let through.
_REFUSED = {
    "not executed",
    "unsloth did not",
    "skipped while waiting for the user",
    "calls ran, because they were written as",
    *_DID_NOT_RUN_MARKERS,
} - {"nothing was written"}
# White space, quotes and JSON escaping change when a call is copied.
_LOOSE = re.compile(
    r"(?:\\+[nrtbf]?"
    r"|[\s\"'`\u2018-\u201f\u00ab\u00bb\u2039\u203a\u300c-\u300f\u00ad\u200b-\u200f\u2060\ufeff\uff02\uff07]"
    r"|<\|\"\|>|</?escape>)+"
)
# Must remove the same as _LOOSE from ASCII text.
_LOOSE_MARKS = re.compile(r"\\+[nrtbf]?|<\|\"\|>|</?escape>")
_LOOSE_SIGNS = dict.fromkeys(i for i in range(128) if chr(i).isspace() or chr(i) in "\"'`")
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
    "action",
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
# An argument that is no text: the call may omit it.
_OTHER = r"(?<!\w)\w{1,64}[:=>](?:true|false|null|none|\d+)\b"
_ID = r"(?<![^\W_])id[:=>\]]+[\w-]{1,64}"
_MARK = r"<\|[\w\u2581]{1,64}\|"
_LETTER = re.compile(r"[^\W\d_]")
_OPENS, _CLOSES = r"(?<=[:=>(\[{,])", ("", *",}])<")
_NOTHING = "{}"
_GAP, _HEAD, _PIECE = 400, 32, 100_000
# After so many tries a text counts as a quote.
_TRIES = 200_000


def _plain(text: str) -> str:
    if "\\u" in text:
        text = _UNICODE.sub(lambda match: chr(int(match[1], 16)), text)
        if re.search("[\ud800-\udbff]", text):
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if "&" in text:
        text = _AMP.sub("&", text)
        for entity, sign in _ENTITIES:
            text = text.replace(entity, sign)
        text = _CODE.sub(lambda match: chr(int(match[1] or match[2], 10 if match[1] else 16)), text)
    return text


def _tight(text: str) -> str:
    text = _plain(text)
    if text.isascii():
        if "\\" in text or "<" in text:
            text = _LOOSE_MARKS.sub("", text)
        return text.translate(_LOOSE_SIGNS).lower()
    for wide, sign in _FULL_WIDTH:
        text = text.replace(wide, sign)
    return _LOOSE.sub("", text).lower()


def _leaves(
    value: Any,
    keys: set,
    key: str = "",
) -> Iterator[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            keys.add(key := _tight(str(key)))
            yield from _leaves(item, keys, key)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item, keys, key)
    else:
        yield key, value


def _texts(messages: Iterable[Mapping[str, Any]]) -> Iterator[tuple[int, Mapping, str]]:
    called: dict = {}
    for at, message in enumerate(messages):
        for call in message.get("tool_calls") or ():
            called[call.get("id")] = (call.get("function") or {}).get("name")
        if message.get("role") not in ("user", "tool"):
            continue
        # Repeats messages that are read themselves, and the model's own calls.
        if (message.get("name") or called.get(message.get("tool_call_id"))) == _LOOK_UP:
            continue
        content = message.get("content")
        if isinstance(content, list):
            parts = [part.get("text") if isinstance(part, Mapping) else part for part in content]
            content = "\n".join(part for part in parts if isinstance(part, str))
        if isinstance(content, str) and content:
            yield at, message, content


def _near(text: str, word: str, reach: int) -> Iterator[str]:
    """The text around each ``word``, joined where it touches, none long."""
    at, longest = text.find(word), max(_PIECE, 2 * reach)
    while at >= 0:
        begin = end = at
        while 0 <= at <= end + 2 * reach and at <= begin + longest:
            end = at
            at = text.find(word, at + max(1, len(word)))
        yield text[max(0, begin - reach) : end + len(word) + reach]


class _Call:
    """Finds the name and values, in any order, with only call syntax between."""

    def __init__(self, names: Iterable[str], values: Mapping[str, set], keys: Collection[str]):
        self.values, self.tries = sorted(values, key = len, reverse = True), 0
        self._other_keys = {value: tuple({*keys} - own) for value, own in values.items()}
        self._heads: dict[str, list[str]] = {}
        for value in self.values:
            self._heads.setdefault(value[:_HEAD], []).append(value)
        self._sizes = {len(head) for head in self._heads}
        # A value inside another is not seen by itself.
        self._around = {v: [o for o in self.values if v in o and v != o] for v in self.values}
        name = "|".join(map(re.escape, names))
        heads = "|".join(map(re.escape, sorted(self._heads, key = len, reverse = True)))
        words = "|".join(map(re.escape, sorted({*_SYNTAX, *keys}, key = len, reverse = True)))
        # Without white space the name touches its neighbours; after an underscore it ends a longer one.
        self._items = re.compile(f"{_OPENS}({heads})|(?<!_)(?:{name})")
        self._syntax = re.compile("|".join([_ID] * ("id" not in keys) + [_MARK, _OTHER, words]))

    def _is_syntax(self, text: str) -> bool:
        return len(text) <= _GAP and not _LETTER.search(self._syntax.sub(" ", text))

    def _of_another_key(self, value: str, before: str) -> bool:
        before = before.rstrip(":=>")
        return before.endswith(self._other_keys[value]) and any(
            before.endswith(key) and not re.search(r"[\w-]$", before[: -len(key)])
            for key in self._other_keys[value]
        )

    def _found(self, text: str) -> Iterator[tuple[int, int, Optional[str]]]:
        """Begin, end and value of each item; None for the name."""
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
                    if text.startswith(value, begin) and text[end : end + 1] in _CLOSES:
                        if not self._of_another_key(value, text[max(0, begin - 80) : begin]):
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
                bare = _NOTHING in seen
                if opening is not None and (bare or re.search(r"[{<\[]|\(.*=", opening)):
                    return True
                # The name may follow the arguments.
                key = "name" in between or "function" in between
                named = value is None and (bare or "}" in between) and key
                if named and begin < len(text) and self._is_syntax(between):
                    return True
            seen, opening = (set(), "") if value is None else ({value}, None)
        return False


def _values(arguments: Any, keys: set, exact: bool) -> tuple[list[str], dict[str, set]]:
    """The argument texts, and what is compared with its keys: numbers only if ``exact`` or without a text."""
    leaves = list(_leaves(arguments, keys))
    strings = [leaf for _, leaf in leaves if isinstance(leaf, str)]
    found: dict[str, set] = {}
    for key, leaf in leaves:
        value = _tight(leaf if isinstance(leaf, str) else json.dumps(leaf))
        if value and (isinstance(leaf, str) or not strings or (exact and leaf is not None)):
            found.setdefault(value, set()).add(key)
    if strings and not exact:
        found = {v: own for v, own in found.items() if v not in ("true", "false")} or found
    # Empty texts leave only their keys.
    return strings, found or {f"{key}:": {key} for key, _ in leaves} or {_NOTHING: set()}


def _same(new: Any, old: Any, exact: bool) -> bool:
    if isinstance(new, Mapping) and isinstance(old, Mapping):
        return all(_same(new.get(key), old.get(key), exact) for key in {*new, *old})
    if isinstance(new, (list, tuple)) and isinstance(old, (list, tuple)):
        return len(new) == len(old) and all(_same(*pair, exact) for pair in zip(new, old))
    if any(isinstance(item, (Mapping, list, tuple)) for item in (new, old)):
        return False
    if not exact and not isinstance(new, str) and not isinstance(old, str):
        return (new is True) == (old is True)
    new, old = (item if isinstance(item, str) else json.dumps(item) for item in (new, old))
    return new == old


def ran_before(
    names: Collection[str], arguments: Any, messages: Iterable[Mapping[str, Any]]
) -> bool:
    """Whether the model made this call before and it was let through."""
    open_calls: dict = {}
    exact = QUOTABLE_TOOLS.isdisjoint(names)
    for message in messages:
        for call in message.get("tool_calls") or ():
            open_calls[call.get("id")] = call.get("function") or {}
        made = open_calls.pop(message.get("tool_call_id"), None)
        if message.get("role") != "tool" or not made or made.get("name") not in names:
            continue
        content = message.get("content")
        if (
            isinstance(content, str)
            and not (made.get("name") == "edit_file" and _is_edit_receipt(content))
            and any(sign in content[:200].lower() for sign in _REFUSED)
        ):
            continue
        try:
            given = json.loads(made.get("arguments") or "{}")
        except (TypeError, ValueError):
            given = made.get("arguments")
        if isinstance(given, str) and len(arguments) == 1:
            given = dict.fromkeys(arguments, given)
        if _same(arguments, given, exact):
            return True
    return False


def is_quoted_call(
    names: Collection[str], arguments: Any, messages: Sequence[Mapping[str, Any]]
) -> bool:
    """Whether the call stands in a text of the chat and the model had not made it before that text."""
    keys: set = set()
    strings, values = _values(arguments, keys, QUOTABLE_TOOLS.isdisjoint(names))
    if not values:
        return False
    # Cheap for a long chat: only the text around the rarer of two words is read closely.
    rare = max(_WORD.findall("\n".join(strings)), key = len, default = "")
    written = {
        form for name in names for form in (name, name.lower(), name.capitalize(), name.upper())
    }
    reach = 2 * max(2 * sum(map(len, strings)), len(json.dumps(strings))) + 2 * _GAP
    call = None
    for at, message, text in _texts(messages):
        # The name or word may be escaped.
        if "\\u00" in text or "&#" in text:
            text = _plain(text)
        words = [name for name in written if name in text] if rare in text else []
        # Notices list calls the loop did not run, for the model to repeat.
        if not words or is_loop_notice(message):
            continue
        text = " ".join(text.split())
        call = call or _Call(map(_tight, names), values, keys - {""})
        if rare and text.count(rare) < sum(map(text.count, words)):
            words = [rare]
        if any(call.stands_in(_tight(part)) for word in words for part in _near(text, word, reach)):
            return not ran_before(names, arguments, messages[: at + 1])
    return False
