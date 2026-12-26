# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Triton 3.2 / 3.3 resolve a JIT kernel's names in its module globals only, not in a factory's closure."""

from __future__ import annotations

import functools
from typing import Any, Callable


def _kernels_in(
    obj: Any,
    seen: set,
    depth: int = 0,
) -> list:
    if obj is None or depth > 6 or id(obj) in seen:
        return []
    seen.add(id(obj))
    fn = getattr(obj, "fn", None)
    if callable(fn) and hasattr(fn, "__code__") and hasattr(obj, "run"):
        out = [obj]
        for cell in fn.__closure__ or ():
            out += _kernels_in(cell.cell_contents, seen, depth + 1)
        return out
    if isinstance(obj, (tuple, list, set, frozenset)):
        return [k for o in obj for k in _kernels_in(o, seen, depth + 1)]
    if isinstance(obj, dict):
        return [k for o in obj.values() for k in _kernels_in(o, seen, depth + 1)]
    if hasattr(obj, "__code__"):
        return [
            k
            for c in getattr(obj, "__closure__", None) or ()
            for k in _kernels_in(c.cell_contents, seen, depth + 1)
        ]
    ns = getattr(obj, "__dict__", None)
    if isinstance(ns, dict) and type(obj).__module__ == "types":
        return [k for o in ns.values() for k in _kernels_in(o, seen, depth + 1)]
    return []


def publish(result: Any) -> Any:
    """Copies JIT kernels' closure names into module globals, keeping existing ones."""
    for kernel in _kernels_in(result, set()):
        fn = kernel.fn
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            try:
                fn.__globals__.setdefault(name, cell.cell_contents)
            except ValueError:
                continue
    return result


def publishes_closure_globals(factory: Callable) -> Callable:
    @functools.wraps(factory)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return publish(factory(*args, **kwargs))

    return wrapper
