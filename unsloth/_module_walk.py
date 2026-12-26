# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The modules of a model, without walking the tree again when it did not change.

A GRPO step switches the model between generation and training several times, and each switch asks every module a few
questions. model.modules() recurses through all levels for each module, so on a small model these walks were 5% of a
step (Qwen3-0.6B on an RTX 3090)."""

import weakref
from itertools import chain
from operator import attrgetter

import torch

_Module = torch.nn.Module
_KEPT = 8
# id(root): (its modules as weak references in modules() order, how many children each has, the ids of all children).
_WALKS = {}
_children = attrgetter("_modules")


def _plain(module):
    cls = type(module)
    return (
        cls.modules is _Module.modules
        and cls.named_modules is _Module.named_modules
        and "modules" not in module.__dict__
        and "named_modules" not in module.__dict__
        and isinstance(module._modules, dict)
    )


def _shape(modules):
    # C loops only: this runs instead of the walk.
    children = list(map(_children, modules))
    return list(map(len, children)), list(map(id, chain.from_iterable(map(dict.values, children))))


def walk_modules(model):
    """list(model.modules()). The last list is used again only after every module still has the same children."""
    if not isinstance(model, _Module):
        return list(model.modules())
    key = id(model)
    known = _WALKS.pop(key, None)
    if known is not None:
        modules = [ref() for ref in known[0]]
        if modules[0] is model and None not in modules and _shape(modules) == known[1]:
            _WALKS[key] = known
            return modules
    modules = list(model.modules())
    if modules and modules[0] is model and all(map(_plain, modules)):
        while len(_WALKS) >= _KEPT:
            _WALKS.pop(next(iter(_WALKS)), None)
        _WALKS[key] = [weakref.ref(module) for module in modules], _shape(modules)
    return modules
