# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Data Designer imports jsonpath-rust-bindings at start for one template filter. Windows (Smart App Control) refuses
that library on some PCs, which stopped every recipe. So it loads when the filter is first used."""

from __future__ import annotations

import importlib
import importlib.machinery
import sys
import threading
import types

from utils.code_integrity import refused_library_message

_LIBRARY = "jsonpath_rust_bindings"
_LOCK = threading.Lock()
_error: str | None = None


class _Placeholder(types.ModuleType):
    pass


def _library() -> types.ModuleType:
    global _error
    with _LOCK:
        module = sys.modules.get(_LIBRARY)
        if module is not None and not isinstance(module, _Placeholder):
            return module
        # The filter runs once per row and each refused load can show a Windows notification, so one try per run.
        if _error is None:
            sys.modules.pop(_LIBRARY, None)
            try:
                return importlib.import_module("jsonpath_rust_bindings")
            except ImportError as exc:
                if module is not None:
                    sys.modules[_LIBRARY] = module
                _error = (
                    refused_library_message(exc, "The jsonpath filter")
                    or f"The jsonpath filter is not available: {exc}"
                )
        raise RuntimeError(_error)


class _Finder:
    def __new__(cls, *args, **kwargs):
        return _library().Finder(*args, **kwargs)


def load_jsonpath_on_first_use() -> None:
    if _LIBRARY not in sys.modules:
        module = _Placeholder(_LIBRARY)
        module.__spec__ = importlib.machinery.ModuleSpec(_LIBRARY, None)
        module.Finder = _Finder
        sys.modules[_LIBRARY] = module
