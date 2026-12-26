# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
from typing import Callable, Hashable, TypeVar

T = TypeVar("T")

_lock = threading.Lock()
_inflight: dict[Hashable, dict] = {}
# Keyed by id(cache), outside the cache so it is never mistaken for an entry.
_generations: dict[int, int] = {}


def generation(cache: dict) -> int:
    """Read before a slow fill; store only if unchanged after."""
    with _lock:
        return _generations.get(id(cache), 0)


def invalidate(cache: dict) -> None:
    with _lock:
        _generations[id(cache)] = _generations.get(id(cache), 0) + 1
        cache.clear()


def run(key: Hashable, fn: Callable[[], T]) -> T:
    me = threading.get_ident()
    with _lock:
        entry = _inflight.get(key)
        reentrant = entry is not None and entry["thread"] == me
        leader = entry is None
        if leader:
            entry = {"done": threading.Event(), "value": None, "error": None, "thread": me}
            _inflight[key] = entry
    if reentrant:
        return fn()
    if not leader:
        entry["done"].wait()
        if entry["error"] is not None:
            raise entry["error"]
        return entry["value"]
    try:
        entry["value"] = fn()
    except BaseException as exc:
        entry["error"] = exc
        raise
    finally:
        with _lock:
            _inflight.pop(key, None)
        entry["done"].set()
    return entry["value"]
