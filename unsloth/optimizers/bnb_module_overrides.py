# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Stops bitsandbytes' GlobalOptimManager from keeping deleted models' embedding tables on the GPU."""

import functools
import sys
import weakref
from collections.abc import MutableSequence


class _Weight:
    """Stands in for a module that was replaced while its weight is still trained."""


class ModuleOverrides(MutableSequence):
    """An entry lasts while its module or weight lives; it holds neither strongly."""

    def __init__(
        self,
        manager,
        entries = (),
    ):
        self._manager = weakref.ref(manager)
        self._entries = [self._weak(entry) for entry in entries]

    def _live(self):
        live = [(self._holder(*entry), entry[2], entry[3]) for entry in self._entries]
        if any(holder is None for holder, _, _ in live):
            self._forget({id(c): c for h, _, c in live if h is None}, live)
            self._entries = [
                e for e, (holder, _, _) in zip(self._entries, live) if holder is not None
            ]
            live = [entry for entry in live if entry[0] is not None]
        return live

    @staticmethod
    def _holder(module, weight, attr, config):
        holder = module()
        if holder is None and weight is not None and (weight := weight()) is not None:
            holder = _Weight()
            setattr(holder, attr, weight)
        return holder

    def _forget(self, gone, live):
        # Stale configs under a parameter's id or position would be inherited by the next model's parameters.
        for holder, _, config in live:
            if holder is not None:
                gone.pop(id(config), None)
        manager = self._manager()
        for table in (getattr(manager, "pid2config", None), getattr(manager, "index2config", None)):
            for key in [k for k, config in (table or {}).items() if id(config) in gone]:
                del table[key]

    def __len__(self):
        return len(self._live())

    def __iter__(self):
        return iter(self._live())

    def __getitem__(self, index):
        return self._live()[index]

    def __delitem__(self, index):
        self._live()
        del self._entries[index]

    def __setitem__(self, index, entry):
        self._live()
        self._entries[index] = self._weak(self._own(entry))

    def insert(self, index, entry):
        self._live()
        self._entries.insert(index, self._weak(self._own(entry)))

    @staticmethod
    def _own(entry):
        # _forget goes by identity, and the caller may pass the same dict to override_config.
        module, attr, config = entry
        return module, attr, dict(config)

    @staticmethod
    def _weak(entry):
        module, attr, config = entry
        weight = getattr(module, attr, None)
        return weakref.ref(module), None if weight is None else weakref.ref(weight), attr, config

    def __repr__(self):
        return repr(self._live())


def hold_module_overrides_weakly():
    """Idempotent; covers bitsandbytes and Unsloth's stand-in for it. Never imports either."""
    optimizer = sys.modules.get("bitsandbytes.optim.optimizer")
    manager = getattr(optimizer, "GlobalOptimManager", None)
    initialize = getattr(manager, "initialize", None)
    if initialize is None:
        return False
    if not getattr(initialize, "_unsloth_weak_modules", False):

        @functools.wraps(initialize)
        def _initialize(self, *args, **kwargs):
            out = initialize(self, *args, **kwargs)
            _convert(self)
            return out

        _initialize._unsloth_weak_modules = True
        manager.initialize = _initialize
    if getattr(manager, "_instance", None) is not None:
        _convert(manager._instance)
    return True


def _convert(manager):
    entries = getattr(manager, "module_weight_config_triple", None)
    if type(entries) is list:
        manager.module_weight_config_triple = ModuleOverrides(manager, entries)
