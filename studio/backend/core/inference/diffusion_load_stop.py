# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lets the code that copies weights layer by layer into pinned host memory ask whether its load was cancelled.

Cancel waits for the loader to leave its current step, and one step can copy tens of GB. The pin loops ask here before
each copy, so they need no parameter through every placement function. Outside a load, in threads the load did not hand
its context to, and once the load returned, nothing is asked."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
from typing import Any, Callable, Iterator, Optional

# "0": a cancelled load finishes the copies of its current placement step first.
LOAD_STOP_ENV = "UNSLOTH_DIFFUSION_LOAD_STOP"


class _Scope:
    __slots__ = ("check",)

    def __init__(self, check: Callable[[], None]) -> None:
        self.check: Optional[Callable[[], None]] = check


_SCOPE: contextvars.ContextVar[Optional[_Scope]] = contextvars.ContextVar(
    "unsloth_diffusion_load_stop", default = None
)


@contextlib.contextmanager
def load_stop_scope(check: Callable[[], None]) -> Iterator[None]:
    """``check`` raises once this load is cancelled."""
    if (os.environ.get(LOAD_STOP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        yield
        return
    scope = _Scope(check)
    token = _SCOPE.set(scope)
    try:
        yield
    finally:
        # a worker that copied this context outlives the load: it must not see a later unload as its cancel
        scope.check = None
        _SCOPE.reset(token)


def raise_if_load_stopped() -> None:
    """Raise the load's own cancel error. It keeps raising, so a fallback after a stopped copy stops as well."""
    scope = _SCOPE.get()
    check = scope.check if scope is not None else None
    if check is not None:
        check()


def stops_between_layers(check: Callable[[Any, Any], None]) -> Callable[..., Any]:
    """Decorate a backend's ``load_pipeline``: ``check(self, token)`` raises once ``_load_token`` is outdated."""

    def decorate(load: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(load)
        def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            token = kwargs.get("_load_token")
            if token is None:
                return load(self, *args, **kwargs)
            with load_stop_scope(lambda: check(self, token)):
                return load(self, *args, **kwargs)

        return wrapped

    return decorate
