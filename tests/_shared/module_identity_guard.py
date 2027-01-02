# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Not unsloth itself: many tests keep a stand-in for it."""

from __future__ import annotations

import contextlib
import sys
import types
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


OWN = ("unsloth", "unsloth_zoo")
_ABSENT = object()


def _owners():
    """Every module of other packages and every class it defines, with the attributes they have now."""
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in OWN or not isinstance(module, types.ModuleType):
            continue
        attributes = dict(vars(module))
        yield module, attributes
        for value in attributes.values():
            if issubclass(type(value), type) and value.__module__ == name:
                yield value, dict(vars(value))


def _from_unsloth(value) -> bool:
    if isinstance(
        value, property
    ):  # getattr(value, "fget") on a torch.classes namespace raises RuntimeError
        value = value.fget
    elif isinstance(value, (classmethod, staticmethod, types.MethodType)):
        value = value.__func__
    if isinstance(
        value, types.FunctionType
    ):  # functools.wraps copies __module__, never the globals
        return str(value.__globals__.get("__name__")).split(".")[0] in OWN
    return issubclass(type(value), type) and str(value.__module__).split(".")[0] in OWN


@contextlib.contextmanager
def kept_unsloth_modules():
    """Puts the first import back, and what the second one patched in other packages: later tests patch the first."""

    def names():
        return [n for n in sys.modules if n.split(".")[0] in OWN]

    saved, others = {n: sys.modules[n] for n in names()}, list(_owners())
    try:
        yield
    finally:
        for name in names():
            del sys.modules[name]
        sys.modules.update(saved)
        for name, module in saved.items():
            package, _, child = name.rpartition(".")
            if isinstance(getattr(saved.get(package), "__dict__", {}).get(child), types.ModuleType):
                setattr(saved[package], child, module)
        for owner, before in others:
            for name, value in list(vars(owner).items()):
                # A flag like `_unsloth_x_patched = True` left behind would stop the next import from patching.
                old = before.get(name, _ABSENT)
                if value is old or not ("_unsloth" in name.lower() or _from_unsloth(value)):
                    continue
                if old is _ABSENT:
                    delattr(owner, name)
                else:
                    setattr(owner, name, old)
