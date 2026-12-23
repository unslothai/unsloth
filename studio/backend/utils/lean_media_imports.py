# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps scikit-learn, pandas and SciPy (over 1,000 of the 3,800 modules of a first image or video load) out of the load.

transformers, diffusers and xformers import them at module level for a few functions no render calls. Only the import
statements of the modules listed here change: they get a stand-in that imports the real function on its first call.
UNSLOTH_STUDIO_LEAN_IMPORTS=0 keeps the stock imports."""

import builtins
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys
import threading
from types import ModuleType
from typing import Any, Optional

logger = logging.getLogger(__name__)

LEAN_IMPORTS_ENV_VAR = "UNSLOTH_STUDIO_LEAN_IMPORTS"

# importing module (a trailing dot matches a package's modules) -> package module -> names it only ever calls.
# None: ``import scipy.stats``, the package itself behind a stand-in; names of a bare package are its submodules.
_DEFERRED: dict[str, dict[str, Optional[frozenset[str]]]] = {
    "transformers.generation.candidate_generator": {"sklearn.metrics": frozenset({"roc_curve"})},
    "transformers.loss.": {"scipy.optimize": frozenset({"linear_sum_assignment"})},
    "xformers.checkpoint": {"scipy.optimize": frozenset({"Bounds", "LinearConstraint", "milp"})},
    "diffusers.schedulers.": {"scipy.stats": None, "scipy": frozenset({"integrate"})},
}
_lock = threading.Lock()
_finder: Optional["_LeanFinder"] = None
_scan_shared = False


def _rules(name: str) -> Optional[dict[str, Optional[frozenset[str]]]]:
    rules = _DEFERRED.get(name)
    if rules is None and name.count(".") >= 2:
        rules = _DEFERRED.get(name.rpartition(".")[0] + ".")
    return rules


def _deferred_call(module: str, attr: str) -> Any:
    def call(*args: Any, **kwargs: Any) -> Any:
        return getattr(importlib.import_module(module), attr)(*args, **kwargs)

    call.__name__ = call.__qualname__ = attr
    return call


class _DeferredModule(ModuleType):
    """``scipy`` as ``import scipy.stats`` binds it, or a submodule; the first attribute read imports the real one."""

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("__") and attr != "__version__":
            raise AttributeError(attr)
        real = importlib.import_module(self.__name__)
        try:
            return getattr(real, attr)
        except AttributeError:
            try:
                return importlib.import_module(f"{self.__name__}.{attr}")
            except ModuleNotFoundError:
                raise AttributeError(attr) from None


def _installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def _import_with(rules: dict[str, Optional[frozenset[str]]]) -> Any:
    def lean_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if level == 0 and name in rules and name not in sys.modules:
            allowed = rules[name]
            package = name.partition(".")[0]
            if allowed is None and not fromlist and _installed(package):
                return _DeferredModule(package)
            if (
                allowed is not None
                and fromlist
                and allowed.issuperset(fromlist)
                and _installed(package)
            ):
                stand_in = ModuleType(name)
                whole = name == package
                for attr in fromlist:
                    setattr(
                        stand_in,
                        attr,
                        _DeferredModule(f"{name}.{attr}") if whole else _deferred_call(name, attr),
                    )
                return stand_in
        return builtins.__import__(name, globals, locals, fromlist, level)

    return lean_import


class _LeanLoader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module: ModuleType) -> None:
        namespace = module.__dict__
        namespace["__builtins__"] = {
            **vars(builtins),
            "__import__": _import_with(_rules(module.__name__) or {}),
        }
        try:
            super().exec_module(module)
        finally:
            namespace["__builtins__"] = vars(builtins)


class _LeanFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        if _rules(fullname) is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or type(spec.loader) is not importlib.machinery.SourceFileLoader:
            return None
        spec.loader = _LeanLoader(spec.loader.name, spec.loader.path)
        return spec


def _share_package_scan() -> None:
    """transformers and diffusers each list every installed package at import; the second takes the first one's result.
    unsloth's own cache (it sees an install or removal), loaded by path: the package would run unsloth's whole init."""
    root = importlib.util.find_spec("unsloth")
    for folder in list(getattr(root, "submodule_search_locations", None) or ()):
        path = os.path.join(folder, "_import_metadata_cache.py")
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_unsloth_studio_import_scan_cache", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.install()
            return


def install_lean_media_imports() -> bool:
    """Call before the first transformers / diffusers import of a process. Repeats are free; never raises."""
    global _finder, _scan_shared
    if os.environ.get(LEAN_IMPORTS_ENV_VAR, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    with _lock:
        if _finder is None or _finder not in sys.meta_path:
            _finder = _LeanFinder()
            sys.meta_path.insert(0, _finder)
        if not _scan_shared:
            _scan_shared = True
            try:
                _share_package_scan()
            except Exception as exc:  # noqa: BLE001 -- both packages scan for themselves, as before
                logger.debug("shared package scan unavailable: %r", exc)
    return True
