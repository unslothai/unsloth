# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Not unsloth itself: many tests keep a stand-in for it."""

from __future__ import annotations

import sys
import warnings

GUARDED = ("unsloth.trainer",)
_REAL: dict = {}


def _is_real(module) -> bool:
    return module is not None and bool(getattr(module, "__file__", None))


def _remember() -> None:
    for name in GUARDED:
        module = sys.modules.get(name)
        if _is_real(module):
            _REAL[name] = module


def _restore() -> list[str]:
    replaced = []
    for name in GUARDED:
        real = _REAL.get(name)
        now = sys.modules.get(name)
        if real is None or now is real or (now is not None and _is_real(now)):
            continue
        if now is None:
            continue  # The next import reloads it.
        replaced.append(f"{name} -> {now!r}")
        sys.modules[name] = real
        parent, _, child = name.rpartition(".")
        if parent and _is_real(sys.modules.get(parent)):
            setattr(sys.modules[parent], child, real)
    return replaced


def before_test() -> None:
    replaced = _restore()
    if replaced:
        warnings.warn(
            "a stand-in module was left in sys.modules before this test (at collection, or by a test this guard "
            "did not see) and was replaced by the real one: " + "; ".join(replaced),
            stacklevel = 2,
        )
    _remember()


def after_test() -> None:
    replaced = _restore()
    _remember()
    if replaced:
        raise AssertionError(
            "this test left a file-less stand-in for unsloth.trainer in sys.modules, which every later "
            "`import unsloth.trainer` in the worker would get (use monkeypatch.setitem(sys.modules, ...) so it is "
            "undone, or import unsloth._cpu_init in a subprocess): " + "; ".join(replaced)
        )
