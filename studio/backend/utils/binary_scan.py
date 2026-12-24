# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memoised marker scans and probe outputs of llama.cpp / sd.cpp / audio.cpp binaries: answers kept per file version, never bytes; unreadable files fail closed."""

from __future__ import annotations

import fnmatch
import mmap
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Hashable, Iterable, Optional, Union

Query = Union[bytes, "re.Pattern[bytes]"]

_MAX_FILES = 512
_MAX_KEYS_PER_FILE = 4096
_MAX_DIRS = 512
_MAX_FAMILY_KEYS = 1024
_MAX_FAMILIES = 1024
_RACY_NS = 2_000_000_000

_lock = threading.Lock()
_scan_lock = threading.Lock()
_results: "OrderedDict[tuple, dict]" = OrderedDict()
_failed: "OrderedDict[tuple, None]" = OrderedDict()
_globs: "OrderedDict[tuple, tuple]" = OrderedDict()
_families: dict[Hashable, dict] = {}
maps = 0
probes = 0
# Full-file maps per realpath (diagnostic: a load should map each library at most once).
map_counts: dict[str, int] = {}


def file_identity(path: Union[str, os.PathLike]) -> Optional[tuple]:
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


try:
    from re import _parser as _sre_parse
except ImportError:  # pragma: no cover
    import sre_parse as _sre_parse  # type: ignore[no-redef]

_WINDOW = 4 << 20
_MAX_WINDOWED_WIDTH = 1 << 16
_plans: dict = {}


def _plan(kind: str, query) -> tuple:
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
    except Exception:  # noqa: BLE001
        pass
    _plans[key] = plan
    return plan


def _answer(kind: str, match):
    if kind == "groups":
        return match.groups() if match is not None else None
    return match is not None


_alternations: dict = {}


def _alternation(literals: tuple) -> "re.Pattern[bytes]":
    """Regex over literals sharing a prefix; longest first, so a match is the longest literal there."""
    rx = _alternations.get(literals)
    if rx is None:
        ordered = sorted(literals, key = len, reverse = True)
        rx = re.compile(b"|".join(re.escape(lit) for lit in ordered))
        if len(_alternations) < 4096:
            _alternations[literals] = rx
    return rx


def _scan(data, size: int, todo: dict) -> dict:
    found: dict = {}
    regexes: dict = {}
    literal_keys: dict = {}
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
            # endpos can cut a match that starts in the overlap tail short: leave it to the next window.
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
    """Queries answered by the same read as any query on ``family``; a family that is a tuple of
    file-name globs also joins every scan of a file those globs name, whoever asks."""
    with _lock:
        _remember(family, [(_key(q, _kind_of(q)), _kind_of(q), q) for q in queries])


def register_groups(family: Hashable, *patterns: "re.Pattern[bytes]") -> None:
    """``register`` for ``search_groups`` patterns."""
    with _lock:
        _remember(family, [(_key(p, "groups"), "groups", p) for p in patterns])


def _kind_of(query: Query) -> str:
    return "in" if isinstance(query, (bytes, bytearray)) else "search"


def _remember(family: Hashable, items) -> None:
    if family is None:
        return
    if family not in _families and len(_families) >= _MAX_FAMILIES:
        oldest = next((f for f in _families if isinstance(f, tuple) and f[:1] == ("path",)), None)
        if oldest is None:
            return
        del _families[oldest]
    known = _families.setdefault(family, {})
    for key, kind, query in items:
        if key not in known and len(known) < _MAX_FAMILY_KEYS:
            known[key] = (kind, query)


def _families_for(path, real: str, family: Hashable) -> list:
    """The caller's family, this path's own history, and every glob family naming the file."""
    names = {os.path.basename(os.fspath(path)), os.path.basename(real)}
    out = [f for f in (family, ("path", real)) if f is not None and f in _families]
    for fam in _families:
        if (
            fam not in out
            and isinstance(fam, tuple)
            and fam
            and fam[:1] != ("path",)
            and all(isinstance(g, str) for g in fam)
            and any(fnmatch.fnmatchcase(n, g) for n in names for g in fam)
        ):
            out.append(fam)
    return out


def _lookup(ident: tuple, keys) -> Optional[list]:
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
    return _query_status(path, items, family)[0]


def _query_status(
    path,
    items,
    family: Hashable = None,
) -> tuple[list, bool]:
    """(answers, readable); an unreadable file answers every query with its fail value."""
    ident = file_identity(path)
    if ident is None:
        return [_fail_value(kind) for _key_, kind, _q in items], False
    keys = [key for key, _kind, _q in items]
    with _lock:
        _remember(family, items)
        # Every query ever asked of this path joins its next scan, so an updated binary is read once.
        _remember(("path", ident[0]), items)
        hit = _lookup(ident, keys)
        readable = ident not in _failed
    if hit is not None:
        return hit, readable
    global maps
    with _scan_lock:
        with _lock:
            hit = _lookup(ident, keys)
            if hit is not None:
                return hit, ident not in _failed
            done = _results.get(ident, {})
            todo = {key: (kind, q) for key, kind, q in items if key not in done}
            for fam in _families_for(path, ident[0], family):
                for key, value in _families[fam].items():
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
                if len(map_counts) >= _MAX_FILES and ident[0] not in map_counts:
                    map_counts.clear()
                map_counts[ident[0]] = map_counts.get(ident[0], 0) + 1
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
                # Never kept: a transient read error or a repaired file answers on the next ask.
                return [_fail_value(kind) for _key_, kind, _q in items], False
            entry = _results.setdefault(ident, {})
            entry.update(found)
            while len(entry) > _MAX_KEYS_PER_FILE:
                entry.pop(next(iter(entry)))
            _results.move_to_end(ident)
            while len(_results) > _MAX_FILES:
                _results.popitem(last = False)
            return [entry.get(key, found.get(key, _fail_value(key[0]))) for key in keys], True


def contains(
    path,
    query: Query,
    family: Hashable = None,
) -> bool:
    kind = _kind_of(query)
    return bool(_query_many(path, [(_key(query, kind), kind, query)], family)[0])


def contains_each(
    path,
    queries: Iterable[Query],
    family: Hashable = None,
) -> list[bool]:
    items = []
    for q in queries:
        kind = _kind_of(q)
        items.append((_key(q, kind), kind, q))
    return [bool(v) for v in _query_many(path, items, family)] if items else []


def contains_each_or_none(
    path,
    queries: Iterable[Query],
    family: Hashable = None,
) -> Optional[list[bool]]:
    """``contains_each``, but None when the file is missing or unreadable, for callers that pass an unreadable file."""
    items = []
    for q in queries:
        kind = _kind_of(q)
        items.append((_key(q, kind), kind, q))
    values, readable = _query_status(path, items, family)
    return [bool(v) for v in values] if readable else None


def search_groups(path, pattern: "re.Pattern[bytes]") -> Optional[tuple]:
    return _query_many(path, [(_key(pattern, "groups"), "groups", pattern)])[0]


_derived: "OrderedDict[tuple, object]" = OrderedDict()


def derived(
    path,
    name: Hashable,
    compute,
    *,
    keep = None,
):
    """``compute(path)`` once per file version; a value ``keep`` rejects is returned but not kept."""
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
    if keep is not None and not keep(value):
        return value
    with _lock:
        _derived[key] = value
        while len(_derived) > _MAX_FILES:
            _derived.popitem(last = False)
    return value


_probes: "OrderedDict[tuple, tuple]" = OrderedDict()


def env_key(env, names: Optional[Iterable[str]] = None) -> tuple:
    """Hashable view of the env a probe runs under: the named variables, or the whole mapping."""
    if env is None:
        return ()
    if names is None:
        return tuple(sorted((str(k), str(v)) for k, v in env.items()))
    return tuple((name, env.get(name)) for name in names)


def probe(
    path,
    name: Hashable,
    compute,
    *,
    extra: Hashable = (),
    ttl: Optional[float] = None,
    keep = None,
):
    """``compute()`` (spawning ``path`` to read its output) once per (name, binary version, extra).

    Keyed on the realpath's device, inode, size, mtime_ns and ctime_ns, so an update or replace re-probes;
    ``extra`` carries the env the answer depends on, ``ttl`` bounds answers that can drift without the
    binary changing, and ``keep(value)`` false leaves a value uncached (a failed probe retries). A bare
    name resolved through PATH is never cached, and an answer is dropped if the binary changed under it."""
    global probes
    if not os.path.dirname(os.fspath(path)):
        probes += 1
        return compute()
    ident = file_identity(path)
    if ident is None:
        probes += 1
        return compute()
    key = (name, ident, extra)
    now = time.monotonic()
    with _lock:
        cached = _probes.get(key)
        if cached is not None and (ttl is None or now - cached[1] <= ttl):
            _probes.move_to_end(key)
            return cached[0]
    probes += 1
    value = compute()
    if (keep is None or keep(value)) and file_identity(path) == ident:
        with _lock:
            for stale in [
                k
                for k in _probes
                if k[0] == name and k[1][0] == ident[0] and k != key and k[2] == extra
            ]:
                del _probes[stale]
            _probes[key] = (value, time.monotonic())
            _probes.move_to_end(key)
            while len(_probes) > _MAX_FILES:
                _probes.popitem(last = False)
    return value


def glob_dir(directory: Union[str, os.PathLike], pattern: str) -> list[Path]:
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
    # A directory changed within the timestamp tick can change again under the same stamp (racy-git):
    # list it again until its mtime is old enough to be trusted.
    if stamp is not None and time.time_ns() - stamp[2] > _RACY_NS:
        with _lock:
            _globs[key] = (stamp, tuple(listed))
            while len(_globs) > _MAX_DIRS:
                _globs.popitem(last = False)
    return listed


def clear() -> None:
    with _lock:
        _results.clear()
        _failed.clear()
        _globs.clear()
        _derived.clear()
        _probes.clear()
