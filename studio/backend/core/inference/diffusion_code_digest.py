# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Code identity equal across processes: not marshal (refcount-dependent bytes), not repr (addresses, set order)."""

from __future__ import annotations

import hashlib
import types
from typing import Any

_PLAIN = (bool, int, float, complex, str, bytes, type(None), type(Ellipsis))


def _constant(value: Any) -> tuple:
    if isinstance(value, types.CodeType):
        return ("code", _parts(value))
    kind = type(value)
    if kind is tuple:
        return ("tuple", tuple(_constant(v) for v in value))
    if kind is frozenset:
        return ("frozenset", tuple(sorted(repr(_constant(v)) for v in value)))
    if kind is slice:  # a constant since Python 3.14
        return ("slice", tuple(_constant(v) for v in (value.start, value.stop, value.step)))
    if kind in _PLAIN:
        return (kind.__name__, repr(value))
    raise TypeError(f"constant of type {kind.__name__} has no stable identity")


def _parts(code: types.CodeType) -> tuple:
    return (
        code.co_name,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        code.co_code,
        getattr(code, "co_exceptiontable", b""),
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        tuple(_constant(c) for c in code.co_consts),
    )


def code_digest(code: types.CodeType) -> str:
    return hashlib.sha256(repr(_parts(code)).encode("utf-8")).hexdigest()
