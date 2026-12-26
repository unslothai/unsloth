# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""bitsandbytes' optimizer overrides without keeping deleted models in memory.

With an 8-bit Adam / AdamW the Trainer registers every nn.Embedding in bitsandbytes' process-wide GlobalOptimManager,
which never drops one: each training left its model's embedding table on the GPU after `del trainer, model`."""

import functools
import sys
import weakref
from collections.abc import MutableSequence


class _Weight:
    """Stands in for a module that was replaced while its weight is still trained."""


class ModuleOverrides(MutableSequence):
    """The manager's list of (module, parameter name, config), holding neither the modules nor their weights. An entry
    lasts as long as one of the two lives."""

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
        # check_overrides copied these configs under the parameter's id and position: the next model's parameters
        # would inherit them.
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
