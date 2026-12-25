# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Build a TRL trainer when its class or config is first read. At import instead for SFT (unsloth.trainer subclasses
it), multi-rank runs (ranks must generate the same files) and UNSLOTH_LAZY_TRAINERS=0. Never after `import unsloth`:
the CPU backend loads this code late, for example for `unsloth.save`, when the script already has a config whose class a
later build would replace, and pickle would refuse it at the next checkpoint."""

import contextlib
import importlib
import os
import sys
import threading
import types

__all__ = ["build_all", "build_trainer", "lazy_trainers_enabled", "watch_trainer", "when_built"]

_LOCK = threading.RLock()
_PENDING = {}
_WATCHED = "_unsloth_pending_trainers"
_CLASSES = {}


def lazy_trainers_enabled():
    value = os.environ.get("UNSLOTH_LAZY_TRAINERS", "1").strip().lower()
    if value in ("0", "off", "false", "no"):
        return False
    if not getattr(sys.modules.get("unsloth"), "_import_runs", False):
        return False
    try:
        return int(os.environ.get("WORLD_SIZE", "1") or 1) <= 1
    except ValueError:
        return False


def _trainer_methods():
    from transformers import Trainer
    return Trainer, dict(vars(Trainer))


@contextlib.contextmanager
def _trainer_as_before(methods):
    """Show a build the Trainer methods it would have seen at import, not those Unsloth wrapped later."""
    trainer, now = _trainer_methods()
    changed = {
        name: now[name]
        for name, method in methods.items()
        if name in now and now[name] is not method and callable(method) and name[:2] != "__"
    }
    for name in changed:
        setattr(trainer, name, methods[name])
    try:
        yield
    finally:
        for name, method in changed.items():
            setattr(trainer, name, method)


class _Pending:
    def __init__(self, file, names, modules, build):
        self.file, self.names, self.modules, self.build = file, names, modules, build
        self.after = []
        self.methods = _trainer_methods()[1]
        self.building = False

    def run(self):
        with _LOCK:
            if self.building or _PENDING.get(self.file) is not self:
                return  # the build itself reads these names, or another thread has just finished
            self.building = True
            try:
                with _trainer_as_before(self.methods):
                    self.build()
                for step in list(self.after):
                    step()
            finally:
                _PENDING.pop(self.file, None)
                for module in self.modules:
                    _unwatch(module, self)


def _watching_class(base):
    found = _CLASSES.get(base)
    if found is not None:
        return found

    def __getattribute__(self, name):
        if name[:1] != "_":
            pending = types.ModuleType.__getattribute__(self, "__dict__").get(_WATCHED)
            pending = pending.get(name) if pending else None
            if pending is not None:
                pending.run()
        return base.__getattribute__(self, name)

    def __setattr__(self, name, value):
        # Built first: a later build would replace the class a script puts here.
        pending = types.ModuleType.__getattribute__(self, "__dict__").get(_WATCHED)
        pending = pending.get(name) if pending else None
        if pending is not None:
            pending.run()
        base.__setattr__(self, name, value)

    def __reduce_ex__(self, protocol):
        if base is types.ModuleType:
            return importlib.import_module, (self.__name__,)
        # TRL's lazy module names its class: the plain one, so the dataset cache hashes of a function that uses it hold.
        reduced = base.__reduce_ex__(self, protocol)
        return (base, *reduced[1:]) if reduced[0] is type(self) else reduced

    found = _CLASSES[base] = type(
        base.__name__,
        (base,),
        {
            "__getattribute__": __getattribute__,
            "__setattr__": __setattr__,
            "__reduce_ex__": __reduce_ex__,
            "__module__": base.__module__,
            "_unsloth_watches": base,
        },
    )
    return found


def _watch(module, pending):
    names = vars(module).get(_WATCHED)
    if names is None:
        names = vars(module)[_WATCHED] = {}
    names.update(dict.fromkeys(pending.names, pending))
    if not hasattr(type(module), "_unsloth_watches"):
        module.__class__ = _watching_class(type(module))


def _unwatch(module, pending):
    names = vars(module).get(_WATCHED)
    if names is None:
        return
    for name in [name for name, owner in names.items() if owner is pending]:
        del names[name]
    if not names:
        del vars(module)[_WATCHED]
        module.__class__ = type(module)._unsloth_watches


def watch_trainer(
    file,
    module,
    build,
    owners = (),
):
    prefix = file.split("_")[0]
    names = [
        name
        for name in dir(module)
        if name.endswith(("Trainer", "Config"))
        and name not in ("Trainer", "Config")
        and not name.startswith("_")
        and prefix in name.lower()
    ]
    if not any(name.endswith("Trainer") for name in names):
        return False
    modules = [module, *(owner for owner in owners if owner is not None)]
    with _LOCK:
        if file in _PENDING:
            return True
        pending = _Pending(file, names, modules, build)
        try:
            for owner in modules:
                _watch(owner, pending)
        except TypeError:
            for owner in modules:
                _unwatch(owner, pending)
            return False
        _PENDING[file] = pending
    return True


def when_built(module, name, step):
    with _LOCK:
        pending = (vars(module).get(_WATCHED) or {}).get(name)
        if pending is None or pending.building:
            return False
        pending.after.append(step)
        return True


def build_trainer(file):
    pending = _PENDING.get(file)
    if pending is not None:
        pending.run()


def build_all():
    for file in list(_PENDING):
        build_trainer(file)


def config_module_of(module, file):
    package = module.__name__.rpartition(".")[0]
    return sys.modules.get(f"{package}.{file.replace('_trainer', '_config')}")
