# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch 2.13 has no flag per thread (pytorch#184614)."""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Any

_TLS = threading.local()
_OPEN = [0]
_LOCK = threading.Lock()
_STATE: dict = {"torch": None, "installed": False, "per_thread": False}
_WRAPPERS: dict = {}


def _session_wrapper(orig: Any) -> Any:
    @contextlib.contextmanager
    def _thread_counted_session(*args: Any, **kwargs: Any):
        _TLS.depth = getattr(_TLS, "depth", 0) + 1
        with _LOCK:
            _OPEN[0] += 1
        try:
            with orig(*args, **kwargs):
                yield
        finally:
            with _LOCK:
                _OPEN[0] -= 1
            _TLS.depth -= 1

    _thread_counted_session._unsloth_thread_counted = True  # type: ignore[attr-defined]
    _thread_counted_session.__wrapped__ = orig  # type: ignore[attr-defined]
    return _thread_counted_session


def install() -> bool:
    if _STATE["installed"]:
        return True
    import torch

    _STATE["torch"] = torch
    compiler = getattr(torch, "compiler", None)
    orig = getattr(compiler, "_compile_session_context", None)
    with _LOCK:
        if _STATE["installed"]:
            return True
        if orig is None:
            return False
        # Later torch has no process-wide flag.
        _STATE["per_thread"] = not hasattr(compiler, "_is_compiling_flag")
        if not getattr(orig, "_unsloth_thread_counted", False):
            compiler._compile_session_context = _session_wrapper(orig)
        _STATE["installed"] = True
    return True


def thread_compiling() -> bool:
    return getattr(_TLS, "depth", 0) > 0


def is_compiling() -> bool:
    torch = _STATE["torch"]
    if torch is None:
        import torch
    compiler = torch.compiler
    if compiler.is_dynamo_compiling():
        return True
    if _STATE["torch"] is None:
        install()  # Dynamo cannot take install()'s lock.
    if not compiler.is_compiling():
        return False
    return _STATE["per_thread"] or getattr(_TLS, "depth", 0) > 0 or _OPEN[0] == 0


def one_wrapper(make: Any, stock: Any, *args: Any) -> Any:
    """``make(stock, *args)``, built once: Dynamo guards on the function object, so a new one per load
    recompiles every block and, after enough loads, passes recompile_limit and drops to eager."""
    key = (make, stock, *args)
    wrapper = _WRAPPERS.get(key)
    if wrapper is None:
        wrapper = _WRAPPERS.setdefault(key, make(stock, *args))
    return wrapper


if "torch" in sys.modules:
    install()  # Must precede compiles

__all__ = ["install", "is_compiling", "one_wrapper", "thread_compiling"]
