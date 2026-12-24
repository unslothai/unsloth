# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The .gitignore rules a linked-folder scan honours, per https://git-scm.com/docs/gitignore."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

MAX_GITIGNORE_BYTES = 256 * 1024
_MAX_GLOBSTARS = 3
_POSIX_CLASSES = {
    "alnum": "A-Za-z0-9",
    "alpha": "A-Za-z",
    "blank": r"\t ",
    "cntrl": r"\x00-\x1f\x7f",
    "digit": "0-9",
    "graph": "!-~",
    "lower": "a-z",
    "print": " -~",
    "punct": re.escape(string.punctuation),
    "space": r"\t\n\r ",
    "upper": "A-Z",
    "xdigit": "A-Fa-f0-9",
}


def _byte_view(text: str) -> str:
    """One str character per UTF-8 byte: wildmatch's "?" and classes consume bytes, not code points."""
    if text.isascii():
        return text
    try:
        data = text.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        data = text.encode("utf-8", "surrogatepass")
    return data.decode("latin-1")


@dataclass(frozen = True)
class Rule:
    base: str  # posix directory of the .gitignore, relative to the scan root; "" for the root
    regex: re.Pattern[str]
    negate: bool
    dir_only: bool


def _character_class(pattern: str, start: int) -> tuple[str | None, int]:
    """Bracket at pattern[start]: (regex, index of its "]"), or (None, _) if git aborts the whole match."""
    n = len(pattern)
    i = start + 1
    negate = pattern[i : i + 1] in ("!", "^")
    i += negate
    parts: list[str] = []
    prev = None
    first = True
    while i < n and (first or pattern[i] != "]"):
        first = False
        c = pattern[i]
        if c == "\\":
            i += 1
            if i == n:
                return None, i
            c = pattern[i]
        elif c == "-" and prev is not None and i + 1 < n and pattern[i + 1] != "]":
            i += 1
            high = pattern[i]
            if high == "\\":
                i += 1
                if i == n:
                    return None, i
                high = pattern[i]
            if prev <= high:
                parts.append(f"{re.escape(prev)}-{re.escape(high)}")
            prev = None
            i += 1
            continue
        elif c == "[" and pattern[i + 1 : i + 2] == ":":
            end = pattern.find("]", i + 2)
            if end == -1:
                return None, i
            if end > i + 2 and pattern[end - 1] == ":":
                chars = _POSIX_CLASSES.get(pattern[i + 2 : end - 1])
                if chars is None:
                    return None, i
                parts.append(chars)
                prev = None
                i = end + 1
                continue
        parts.append(re.escape(c))
        prev = c
        i += 1
    if i == n:
        return None, i
    body = "".join(parts)
    # WM_PATHNAME: neither form matches "/".
    return (f"[^/{body}]" if negate else f"(?!/)[{body}]"), i


def _tokens(pattern: str) -> list[tuple[str, str]] | None:
    out: list[tuple[str, str]] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**", i):
                before = i == 0 or pattern[i - 1] == "/"
                after = i + 2 == n or pattern[i + 2] == "/"
                if before and after:
                    if i + 2 == n:
                        out.append(("other", ".*"))
                    else:
                        out.append(("other", "(?:.*/)?"))
                        i += 1
                    i += 2
                    continue
            out.append(("star", "[^/]*"))
        elif c == "?":
            out.append(("char", "[^/]"))
        elif c == "[":
            regex, i = _character_class(pattern, i)
            if regex is None:
                return None
            out.append(("char", regex))
        else:
            if c == "\\" and i + 1 < n:
                i += 1
                c = pattern[i]
            out.append(("other" if c == "/" else "char", re.escape(c)))
        i += 1
    return out


def _translate(pattern: str) -> str | None:
    tokens = _tokens(pattern)
    if tokens is None:
        return None
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        kind, regex = tokens[i]
        if kind != "star":
            out.append(regex)
            i += 1
            continue
        while i < n and tokens[i][0] == "star":
            i += 1
        end = i
        while end < n and tokens[end][0] == "char":
            end += 1
        chunk = "".join(regex for _, regex in tokens[i:end])
        if end < n and tokens[end][0] == "star":
            # Atomic group (as fnmatch.translate on Python < 3.11): plain [^/]* groups backtrack
            # exponentially on "*a*a*a...b", and the earliest fit is as good as any when "*" follows.
            group = f"g{len(out)}"
            out.append(f"(?=(?P<{group}>[^/]*?{chunk}))(?P={group})")
        else:
            out.append("[^/]*" + chunk)
        i = end
    return "".join(out)


def parse(text: str, base: str) -> list[Rule]:
    rules: list[Rule] = []
    base = _byte_view(base)
    # Git splits on "\n" only; splitlines() would also break at bytes like 0x85 in the byte view.
    for raw in _byte_view(text).split("\n"):
        line = raw.rstrip("\r")
        stripped = line.rstrip(" ")
        if stripped.endswith("\\") and len(stripped) < len(line):
            stripped += " "
        line = stripped
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        if negate:
            line = line[1:]
        elif line.startswith(("\\!", "\\#")):
            line = line[1:]
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        if not line:
            continue
        # A leading or middle slash anchors to the .gitignore's directory; else any depth.
        anchored = "/" in line
        line = line.lstrip("/")
        body = _translate(line)
        if body is None:
            continue
        if not anchored:
            body = "(?:.*/)?" + body
        # Each "**/" multiplies the depths tried; real rules use one or two.
        if body.count("(?:.*/)?") > _MAX_GLOBSTARS:
            continue
        try:
            regex = re.compile(f"^{body}$", re.DOTALL)
        except re.error:
            continue
        rules.append(Rule(base, regex, negate, dir_only))
    return rules


class Matcher:
    """``is_ignored`` compiled once: one regex per run of same-``negate`` rules; last matching run wins."""

    __slots__ = ("_dir_plan", "_file_plan")

    def __init__(self, rules: "tuple[Rule, ...] | list[Rule]"):
        self._dir_plan = _plan(rules)
        self._file_plan = _plan([rule for rule in rules if not rule.dir_only])

    def is_ignored(self, rel: str, is_dir: bool) -> bool:
        rel = _byte_view(rel)
        for negate, matcher in self._dir_plan if is_dir else self._file_plan:
            if isinstance(matcher, Rule):
                if matcher.base:
                    prefix = matcher.base + "/"
                    if not rel.startswith(prefix) or not matcher.regex.match(rel[len(prefix) :]):
                        continue
                elif not matcher.regex.match(rel):
                    continue
            elif not matcher.match(rel):
                continue
            return not negate
        return False


def _plan(rules) -> "tuple[tuple[bool, re.Pattern[str] | Rule], ...]":
    runs: list[tuple[bool, list]] = []
    for rule in rules:
        if rule.regex.groupindex:
            # Named groups (the atomic "*" emulation) would clash inside one regex: kept alone.
            runs.append((rule.negate, [rule]))
            continue
        body = rule.regex.pattern[1:]
        alternative = re.escape(rule.base + "/") + body if rule.base else body
        if runs and runs[-1][0] == rule.negate and isinstance(runs[-1][1][0], str):
            runs[-1][1].append(alternative)
        else:
            runs.append((rule.negate, [alternative]))
    plan = []
    for negate, members in reversed(runs):
        if isinstance(members[0], str):
            body = "(?:" + ")|(?:".join(members) + ")"
            plan.append((negate, re.compile(f"^(?:{body})", re.DOTALL)))
        else:
            plan.append((negate, members[0]))
    return tuple(plan)


def is_ignored(rel: str, is_dir: bool, rules: tuple[Rule, ...]) -> bool:
    """Whether `rel` (posix, relative to the scan root) is ignored; the last matching rule wins."""
    ignored = False
    rel = _byte_view(rel)
    for rule in rules:
        if rule.dir_only and not is_dir:
            continue
        if rule.base:
            prefix = rule.base + "/"
            if not rel.startswith(prefix):
                continue
            sub = rel[len(prefix) :]
        else:
            sub = rel
        if rule.regex.match(sub):
            ignored = not rule.negate
    return ignored
