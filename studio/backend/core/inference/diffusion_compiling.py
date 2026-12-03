# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``torch.compiler.is_compiling()`` answered for the calling thread.

torch 2.13 (pytorch#184614) holds one process-wide flag for a whole ``torch.compile`` session, so while any thread
compiles every other thread reads True (pytorch#202042; 2.12 reads False). The idle-only background compile parks its
thread inside that session for the whole of a render, so the render thread took the traced branch of every
``is_compiling()`` check: no CFG row batching, no fused eager kernels. ``install()`` wraps torch's session context to
count the sessions each thread has open; ``is_compiling()`` then reads the global flag only on a thread that has one open
(or when no counted session is open: an export or a session from before ``install()`` sets the flag itself).
"""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Any

_TLS = threading.local()
_OPEN = [0]  # counted sessions open on any thread
_LOCK = threading.Lock()
_STATE: dict = {"torch": None, "installed": False}


def _session_wrapper(orig: Any) -> Any:
    @contextlib.contextmanager
    def _thread_counted_session(*args: Any, **kwargs: Any):
        with orig(*args, **kwargs):
            _TLS.depth = getattr(_TLS, "depth", 0) + 1
            with _LOCK:
                _OPEN[0] += 1
            try:
                yield
            finally:
                with _LOCK:
                    _OPEN[0] -= 1
                _TLS.depth -= 1

    _thread_counted_session._unsloth_thread_counted = True  # type: ignore[attr-defined]
    _thread_counted_session.__wrapped__ = orig  # type: ignore[attr-defined]
    return _thread_counted_session


def install() -> bool:
    """Count compile sessions per thread (torch with ``_compile_session_context``; a no-op elsewhere)."""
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
    """True when the calling thread has a counted compile session open."""
    return getattr(_TLS, "depth", 0) > 0


def is_compiling() -> bool:
    """``torch.compiler.is_compiling()`` for this thread: False on a thread that is not inside the compile another
    thread holds open. Under Dynamo tracing this folds to True."""
    torch = _STATE["torch"]
    if torch is None:
        install()
        torch = _STATE["torch"]
    compiler = torch.compiler
    if compiler.is_dynamo_compiling():
        return True
    if not compiler.is_compiling():
        return False
    return getattr(_TLS, "depth", 0) > 0 or _OPEN[0] == 0


if "torch" in sys.modules:
    install()  # before any compile: the bg compile's session must be counted

__all__ = ["install", "is_compiling", "thread_compiling"]
