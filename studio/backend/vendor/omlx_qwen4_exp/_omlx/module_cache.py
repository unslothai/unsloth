# SPDX-License-Identifier: Apache-2.0
"""Per-module caches of static decode decisions.

One-token decode re-asks the same layout questions of every layer on every
step (quantization signatures, shapes, dtypes of weights that never change).
``cached_per_module`` answers them once per module and keeps the answer in
the module's ``__dict__``. The entry is keyed on the identity of every value
of the module and of its child modules down to ``depth`` levels (submodules,
weights, scales, biases) and the module's training flag:
reassigning any of them rebuilds the entry on the next call. The entry keeps
the keyed objects alive, so an identity match cannot come from a new object
reusing a freed one's address. Plain configuration attributes of children
(bits, group_size, eps, ...) are construction-time constants and are not
re-checked.

Identities are compared with ``operator.is_`` rather than ``id()``: once an
audit hook is installed (mlx-vlm's imports install one), every ``id()`` call
raises an audit event and costs several times more.

Built values must not reference ``module`` itself (only its children and
tensors), so the entry creates no reference cycle through the module.
"""

from __future__ import annotations

from itertools import chain
from operator import is_
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn


def _children(module: nn.Module, depth: int) -> list:
    children: list = []
    level = [module]
    for _ in range(depth):
        level = [
            value
            for parent in level
            for value in dict.values(parent)
            if isinstance(value, nn.Module)
        ]
        children.extend(level)
    return children


def cached_per_module(
    module: nn.Module,
    slot: str,
    build: Callable[[nn.Module], Any],
    *,
    depth: int = 1,
) -> Any:
    """``build(module)``, cached in ``module.__dict__[slot]`` (see module docstring)."""
    state = module._training
    entry = module.__dict__.get(slot)
    if entry is not None:
        children, refs, cached_state, value = entry
        if cached_state == state:
            current = tuple(chain(dict.values(module), *map(dict.values, children)))
            if len(current) == len(refs) and all(map(is_, current, refs)):
                return value
    value = build(module)
    children = _children(module, depth)
    refs = tuple(chain(dict.values(module), *map(dict.values, children)))
    module.__dict__[slot] = (children, refs, state, value)
    return value


def stacked_weights(
    linears: Sequence[nn.Module], slot: str
) -> tuple[mx.array, list[int]]:
    """The ``linears``' weights stacked by rows, and the row offsets to split them.

    The stack is built once and each linear's weight becomes a view of it, so
    the projections hold their weights once. It is cached in the first linear's
    ``__dict__[slot]`` until any of those weights is replaced.
    """
    first = linears[0]
    current = tuple(linear.weight for linear in linears)
    entry = first.__dict__.get(slot)
    if entry is not None and all(map(is_, entry[0], current)):
        return entry[1], entry[2]
    stacked = mx.concatenate(current, axis=0)
    mx.eval(stacked)
    offsets = []
    offset = 0
    for linear in linears:
        rows = linear.weight.shape[0]
        linear.weight = stacked[offset : offset + rows]
        offset += rows
        offsets.append(offset)
    offsets.pop()
    views = tuple(linear.weight for linear in linears)
    mx.eval(views)
    mx.clear_cache()
    first.__dict__[slot] = (views, stacked, offsets)
    return stacked, offsets


__all__ = ["cached_per_module", "stacked_weights"]
