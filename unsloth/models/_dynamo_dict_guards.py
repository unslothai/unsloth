# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Guards for reads of an object's own `__dict__` inside a compiled layer.

Dynamo puts a guard on every dict lookup except one: `obj.__dict__.get("name")` and `"name" in obj.__dict__`.
A graph traced while the key was absent therefore still fits after the key has appeared (and the other way
round), and the layer runs with a branch that is no longer true: right shapes, wrong gradients. Gemma 3n lost
the gradient of its shared K/V that way in one step of five.

`install()` gives these reads the guard every other dict has. A changed answer then traces a new graph."""

import functools
import os

_LOOKUPS = ("get", "__contains__", "__getitem__")


def _enabled():
    return os.environ.get("UNSLOTH_COMPILE_DICT_GUARDS", "1").strip() != "0"


def _guard_own_dict(tx, obj, key):
    """Guard that `key` stays in / stays out of `obj.__dict__`. Skipped when the traced code itself has set or
    deleted that key: the answer then comes from the trace and says nothing about the real dict."""
    from torch._dynamo.guards import GuardBuilder, install_guard
    from torch._dynamo.source import AttrSource

    if obj.source is None or not isinstance(key, str):
        return
    effects = tx.output.side_effects
    if effects.has_pending_mutation_of_attr(obj, key):
        return
    present = key in obj.value.__dict__
    source = AttrSource(obj.source, "__dict__")
    if hasattr(GuardBuilder, "DICT_NOT_CONTAINS"):
        kind = GuardBuilder.DICT_CONTAINS if present else GuardBuilder.DICT_NOT_CONTAINS
        guard = functools.partial(kind, key = key)
    else:
        guard = functools.partial(GuardBuilder.DICT_CONTAINS, key = key, invert = not present)
    install_guard(source.make_guard(guard))


def _install_on_dunder_dict(cls):
    # torch 2.12+: `obj.__dict__` is a dict variable whose guard methods are empty.
    original = cls.install_dict_contains_guard

    @functools.wraps(original)
    def install_dict_contains_guard(self, tx, key, *args, **kwargs):
        original(self, tx, key, *args, **kwargs)
        # The key: a list of one variable up to torch 2.15, a tracker holding the variable from 2.16 on.
        key = key[0] if isinstance(key, (list, tuple)) else getattr(key, "vt", key)
        obj = getattr(self.items, "item", None)
        if obj is not None and hasattr(obj, "value") and key.is_python_constant():
            _guard_own_dict(tx, obj, key.as_python_constant())

    install_dict_contains_guard._unsloth_dict_guards = True
    cls.install_dict_contains_guard = install_dict_contains_guard


def _install_on_getattr(cls):
    # Older torch: `obj.__dict__` stays an attribute access that answers the lookup itself.
    original = cls.call_method

    @functools.wraps(original)
    def call_method(self, tx, name, args, kwargs):
        if (
            self.name == "__dict__"
            and name in _LOOKUPS
            and args
            and not kwargs
            and args[0].is_python_constant()
            and hasattr(self.obj, "has_key_in_generic_dict")
            and hasattr(self.obj, "value")
        ):
            _guard_own_dict(tx, self.obj, args[0].as_python_constant())
        return original(self, tx, name, args, kwargs)

    call_method._unsloth_dict_guards = True
    cls.call_method = call_method


def install():
    """Patch the installed Dynamo once. Returns whether these reads are guarded."""
    if not _enabled():
        return False
    try:
        from torch._dynamo.variables import dicts, misc

        cls = getattr(dicts, "DunderDictVariable", None)
        if cls is not None:
            name, patch = "install_dict_contains_guard", _install_on_dunder_dict
        else:
            cls, name, patch = misc.GetAttrVariable, "call_method", _install_on_getattr
        if not getattr(getattr(cls, name), "_unsloth_dict_guards", False):
            patch(cls)
        return True
    except Exception:
        return False
