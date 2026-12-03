# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-thread ``is_compiling()``: torch 2.13 holds one process-wide flag for a whole compile session (pytorch#184614),
which every other thread then reads as True (pytorch#202042). ``install()`` counts each thread's open sessions, so the
flag is trusted only on a thread holding one, or when no counted session is open (export; pre-install sessions)."""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Any

_TLS = threading.local()
_OPEN = [0]
_LOCK = threading.Lock()
_STATE: dict = {"torch": None, "installed": False}


def _session_wrapper(orig: Any) -> Any:
    @contextlib.contextmanager
    def _thread_counted_session(*args: Any, **kwargs: Any):
        # Counted around orig: the global flag is never True while this session is uncounted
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
            return False  # torch <= 2.12: the flag is never set for a whole session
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
        install()  # never under a trace: dynamo cannot enter its lock
    if not compiler.is_compiling():
        return False
    return getattr(_TLS, "depth", 0) > 0 or _OPEN[0] == 0


if "torch" in sys.modules:
    install()  # before any compile, so each session is counted

__all__ = ["install", "is_compiling", "thread_compiling"]
