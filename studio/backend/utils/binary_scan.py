# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memoised marker scans of llama.cpp / sd.cpp binaries and shared libraries.

Studio reads build features out of the prebuilt's files (env names, log strings, kernel names).
A launch plan asks dozens of such questions and libggml-cuda alone is hundreds of MB, so each
answer is kept per file version: (realpath, st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns).
An in-place rewrite moves mtime / size / ctime, a replace-by-rename moves the inode, so an
updated prebuilt is read again and an unchanged one never is. Only results are kept, never bytes.

A query is a bytes literal (``in``), a compiled bytes regex (``search``) or a regex whose first
match's groups are wanted (``groups``). Every query a file is reached through is remembered under
its ``family`` (the glob set it was found by), so a new version of that file answers every query
seen so far in one mapping. That mapping is walked once, in windows: literal markers (and regexes
that are only literal bytes) use ``bytes.find``, literals sharing their first bytes share one
search, and bounded regexes run on each window, so N markers do not cost N passes over a 475 MB
libggml-cuda. Unreadable files fail closed: False, or None for ``groups``.
"""

from __future__ import annotations

import mmap
import os
import re
import stat
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Hashable, Iterable, Optional, Union

Query = Union[bytes, "re.Pattern[bytes]"]

# Entries are a few hundred bytes; a launch touches well under a hundred files and dirs.
_MAX_FILES = 512
_MAX_KEYS_PER_FILE = 4096
_MAX_DIRS = 512
_MAX_FAMILY_KEYS = 1024

_lock = threading.Lock()
# Held while a file is mapped, so two threads asking about one new version read it once.
_scan_lock = threading.Lock()
_results: "OrderedDict[tuple, dict]" = OrderedDict()
_failed: "OrderedDict[tuple, None]" = OrderedDict()
_globs: "OrderedDict[tuple, tuple]" = OrderedDict()
_families: dict[Hashable, dict] = {}
# Files mapped since import (tests and benchmarks read it).
maps = 0


def file_identity(path: Union[str, os.PathLike]) -> Optional[tuple]:
    """(realpath, dev, ino, size, mtime_ns, ctime_ns) of a regular file; None if missing or not a file."""
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except (OSError, ValueError):
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (
        real,
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        getattr(st, "st_ctime_ns", 0),
    )


def _key(query: Query, kind: str) -> tuple:
    if isinstance(query, (bytes, bytearray)):
        if kind != "in":
            raise TypeError("a bytes query only supports containment")
        return ("in", bytes(query))
    return (kind, query.pattern, query.flags)


try:  # Python 3.11+
    from re import _parser as _sre_parse
except ImportError:  # pragma: no cover - 3.10
    import sre_parse as _sre_parse  # type: ignore[no-redef]

# Files are scanned in windows this size: every pending query runs over a window while it is
# in CPU cache, so N queries cost one trip through the file instead of N.
_WINDOW = 4 << 20
# A regex wider than this (or unbounded, like ``\w*``) runs over the whole mapping instead.
_MAX_WINDOWED_WIDTH = 1 << 16
_plans: dict = {}


def _plan(kind: str, query) -> tuple:
    """("lit", bytes) for a regex that is only literal bytes (``bytes.find`` is ~2x faster than
    ``re``), ("win", pattern, width) for a bounded-width regex, ("whole", pattern) otherwise."""
    if kind == "in":
        return ("lit", query, len(query))
    key = (kind, query.pattern, query.flags)
    plan = _plans.get(key)
    if plan is not None:
        return plan
    plan = ("whole", query, 0)
    try:
        parsed = _sre_parse.parse(query.pattern, query.flags)
        literal = all(op == _sre_parse.LITERAL for op, _arg in parsed)
        if kind == "search" and literal and parsed and not (query.flags & re.IGNORECASE):
            raw = bytes(arg for _op, arg in parsed)
            plan = ("lit", raw, len(raw))
        else:
            width = parsed.getwidth()[1]
            if width <= _MAX_WINDOWED_WIDTH:
                plan = ("win", query, int(width))
    except Exception:  # noqa: BLE001 - an unparsable plan just runs as a whole-file regex
        pass
    _plans[key] = plan
    return plan


def _answer(kind: str, match):
    if kind == "groups":
        return match.groups() if match is not None else None
    return match is not None


_alternations: dict = {}


def _alternation(literals: tuple) -> "re.Pattern[bytes]":
    """One regex for literals sharing their first bytes: ``re`` skips ahead on the shared
    prefix, so ten ``GGML_CUDA_*`` names cost about one ``find``. Longest first, so a match
    at a position is the longest literal there and every shorter one is its prefix."""
    rx = _alternations.get(literals)
    if rx is None:
        ordered = sorted(literals, key = len, reverse = True)
        rx = re.compile(b"|".join(re.escape(lit) for lit in ordered))
        if len(_alternations) < 4096:
            _alternations[literals] = rx
    return rx


def _scan(data, size: int, todo: dict) -> dict:
    """Answers for ``todo`` {key: (kind, query)} over ``data`` (a read-only mmap) in one windowed
    pass: literals sharing a 4-byte prefix share one search, bounded regexes run per window."""
    found: dict = {}
    regexes: dict = {}
    literal_keys: dict = {}  # literal bytes -> keys asking for it
    for key, (kind, query) in todo.items():
        plan = _plan(kind, query)
        if plan[0] == "whole":
            found[key] = _answer(kind, query.search(data))
        elif plan[0] == "lit":
            literal_keys.setdefault(plan[1], []).append(key)
        else:
            regexes[key] = (kind, plan)
    groups: dict = {}
    for lit in literal_keys:
        groups.setdefault(lit[:4], []).append(lit)
    pending = {tuple(sorted(members)) for members in groups.values()}
    seen: set = set()
    widths = [len(lit) for lit in literal_keys] + [plan[2] for _k, plan in regexes.values()]
    overlap = max(max(widths, default = 1) - 1, 0)
    start = 0
    while (pending or regexes) and start < size:
        # A match starting in this window ends within ``overlap`` bytes past it.
        end = min(size, start + _WINDOW + overlap)
        for members in list(pending):
            if len(members) == 1:
                if data.find(members[0], start, end) >= 0:
                    seen.add(members[0])
            else:
                rx = _alternation(members)
                pos = start
                while True:
                    match = rx.search(data, pos, end)
                    if match is None:
                        break
                    text = match.group()
                    seen.update(lit for lit in members if text.startswith(lit))
                    pos = match.start() + 1
            if all(lit in seen for lit in members):
                pending.discard(members)
        for key, (kind, plan) in list(regexes.items()):
            match = plan[1].search(data, start, end)
            # ``endpos`` truncates the file: a match starting in the overlap tail may be cut
            # short (groups, lookahead), so it is left for the next window to find whole.
            if match is not None and (match.start() < start + _WINDOW or end == size):
                found[key] = _answer(kind, match)
                del regexes[key]
        start += _WINDOW
    for lit, keys in literal_keys.items():
        for key in keys:
            found[key] = lit in seen
    for key, (kind, _plan_) in regexes.items():
        found[key] = _answer(kind, None)
    return found


def _fail_value(kind: str):
    return None if kind == "groups" else False


def register(family: Hashable, *queries: Query) -> None:
    """Pre-register ``queries`` for files reached through ``family``; the first mapping of a version answers them all."""
    with _lock:
        _remember(family, [(_key(q, _kind_of(q)), _kind_of(q), q) for q in queries])


def _kind_of(query: Query) -> str:
    return "in" if isinstance(query, (bytes, bytearray)) else "search"


def _remember(family: Hashable, items) -> None:
    if family is None:
        return
    known = _families.setdefault(family, {})
    for key, kind, query in items:
        if key not in known and len(known) < _MAX_FAMILY_KEYS:
            known[key] = (kind, query)


def _lookup(ident: tuple, keys) -> Optional[list]:
    """Cached answers for ``keys`` under ``ident``, or None if any is missing. Caller holds ``_lock``."""
    if ident in _failed:
        return [_fail_value(k[0]) for k in keys]
    entry = _results.get(ident)
    if entry is None:
        return None
    out = []
    for key in keys:
        if key not in entry:
            return None
        out.append(entry[key])
    _results.move_to_end(ident)
    return out


def _query_many(
    path,
    items,
    family: Hashable = None,
) -> list:
    """Answers for ``items`` [(key, kind, query)] on the current version of ``path``."""
    ident = file_identity(path)
    if ident is None:
        return [_fail_value(kind) for _key_, kind, _q in items]
    keys = [key for key, _kind, _q in items]
    with _lock:
        _remember(family, items)
        hit = _lookup(ident, keys)
    if hit is not None:
        return hit
    global maps
    with _scan_lock:
        with _lock:
            hit = _lookup(ident, keys)
            if hit is not None:
                return hit
            done = _results.get(ident, {})
            todo = {key: (kind, q) for key, kind, q in items if key not in done}
            for key, value in _families.get(family, {}).items() if family is not None else ():
                if key not in done:
                    todo.setdefault(key, value)
        found: dict = {}
        failed = False
        try:
            with (
                open(ident[0], "rb") as f,
                mmap.mmap(f.fileno(), 0, access = mmap.ACCESS_READ) as data,
            ):
                maps += 1
                # The mapping must still be the version ``ident`` names; a swap mid-read re-keys.
                st = os.fstat(f.fileno())
                if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != (
                    ident[1],
                    ident[2],
                    ident[3],
                    ident[4],
                ):
                    ident = (
                        ident[0],
                        st.st_dev,
                        st.st_ino,
                        st.st_size,
                        st.st_mtime_ns,
                        getattr(st, "st_ctime_ns", 0),
                    )
                    todo = {key: (kind, q) for key, kind, q in items}
                found = _scan(data, len(data), todo)
        except (OSError, ValueError):
            failed = True
        with _lock:
            if failed:
                _failed[ident] = None
                while len(_failed) > _MAX_FILES:
                    _failed.popitem(last = False)
                return [_fail_value(kind) for _key_, kind, _q in items]
            entry = _results.setdefault(ident, {})
            entry.update(found)
            while len(entry) > _MAX_KEYS_PER_FILE:
                entry.pop(next(iter(entry)))
            _results.move_to_end(ident)
            while len(_results) > _MAX_FILES:
                _results.popitem(last = False)
            return [entry.get(key, found.get(key, _fail_value(key[0]))) for key in keys]


def contains(
    path,
    query: Query,
    family: Hashable = None,
) -> bool:
    """Whether the file at ``path`` holds ``query`` (bytes literal or compiled bytes regex); fails closed."""
    kind = _kind_of(query)
    return bool(_query_many(path, [(_key(query, kind), kind, query)], family)[0])


def contains_each(
    path,
    queries: Iterable[Query],
    family: Hashable = None,
) -> list[bool]:
    """``contains`` for several queries, answered from one mapping of a new file version."""
    items = []
    for q in queries:
        kind = _kind_of(q)
        items.append((_key(q, kind), kind, q))
    return [bool(v) for v in _query_many(path, items, family)] if items else []


def search_groups(path, pattern: "re.Pattern[bytes]") -> Optional[tuple]:
    """``pattern.search(file).groups()`` for the file at ``path``; None if absent or unreadable."""
    return _query_many(path, [(_key(pattern, "groups"), "groups", pattern)])[0]


_derived: "OrderedDict[tuple, object]" = OrderedDict()


def derived(path, name: Hashable, compute):
    """``compute(path)`` memoised per (name, file version): for small reads such as a script's
    first line, read on every call otherwise. ``compute`` keeps its own error handling; a path
    that cannot be stat'ed is computed uncached."""
    try:
        st = os.stat(path)
    except (OSError, ValueError, TypeError):
        return compute(path)
    key = (
        name,
        os.fspath(path),
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        getattr(st, "st_ctime_ns", 0),
    )
    with _lock:
        if key in _derived:
            _derived.move_to_end(key)
            return _derived[key]
    value = compute(path)
    with _lock:
        _derived[key] = value
        while len(_derived) > _MAX_FILES:
            _derived.popitem(last = False)
    return value


def glob_dir(directory: Union[str, os.PathLike], pattern: str) -> list[Path]:
    """``sorted(Path(directory).glob(pattern))`` for a flat pattern, cached on the directory's
    (dev, ino, mtime_ns, ctime_ns): adding, removing or renaming an entry moves its mtime."""
    directory = Path(directory)
    try:
        st = os.stat(directory)
        stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, getattr(st, "st_ctime_ns", 0))
    except (OSError, ValueError):
        stamp = None
    key = (os.fspath(directory), pattern)
    if stamp is not None:
        with _lock:
            cached = _globs.get(key)
            if cached is not None and cached[0] == stamp:
                _globs.move_to_end(key)
                return list(cached[1])
    listed = sorted(directory.glob(pattern))
    if stamp is not None:
        with _lock:
            _globs[key] = (stamp, tuple(listed))
            while len(_globs) > _MAX_DIRS:
                _globs.popitem(last = False)
    return listed


def clear() -> None:
    """Forget every cached answer and directory listing (registered queries stay)."""
    with _lock:
        _results.clear()
        _failed.clear()
        _globs.clear()
        _derived.clear()
