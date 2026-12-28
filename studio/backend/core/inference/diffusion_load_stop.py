# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib
import os
from typing import Any, Callable, Iterator, Optional

LOAD_STOP_ENV = "UNSLOTH_DIFFUSION_LOAD_STOP"


class _Scope:
    __slots__ = ("check",)

    def __init__(self, check: Callable[[], None]) -> None:
        self.check: Optional[Callable[[], None]] = check


_SCOPE: contextvars.ContextVar[Optional[_Scope]] = contextvars.ContextVar(
    "unsloth_diffusion_load_stop", default = None
)


# The function that puts one tensor in place, per library and version.
_LIBRARY_STEPS = (
    ("diffusers.models.model_loading_utils", "set_module_tensor_to_device"),
    ("transformers.core_model_loading", "set_param_for_module"),
    ("transformers.modeling_utils", "_load_parameter_into_model"),  # transformers 4
)


def _stop_in_from_pretrained() -> None:
    """``from_pretrained`` reads and converts whole shards; stays installed, and does nothing outside a load."""
    for module_name, name in _LIBRARY_STEPS:
        try:
            module = importlib.import_module(module_name)
            step = getattr(module, name, None)
            if not callable(step) or getattr(step, "_unsloth_load_stop", False):
                continue

            @functools.wraps(step)
            def checked(
                *args: Any,
                _step: Callable[..., Any] = step,
                **kwargs: Any,
            ) -> Any:
                raise_if_load_stopped()
                return _step(*args, **kwargs)

            checked._unsloth_load_stop = True
            setattr(module, name, checked)
        except Exception:  # noqa: BLE001 -- another library version: its read ends as before
            continue


@contextlib.contextmanager
def load_stop_scope(check: Callable[[], None]) -> Iterator[None]:
    if (os.environ.get(LOAD_STOP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        yield
        return
    _stop_in_from_pretrained()
    scope = _Scope(check)
    token = _SCOPE.set(scope)
    try:
        yield
    finally:
        # a worker holding this context must not see a later unload as its cancel
        scope.check = None
        _SCOPE.reset(token)


def raise_if_load_stopped() -> None:
    """Raises the load's cancel error on every call, so a fallback after a stopped copy stops too."""
    scope = _SCOPE.get()
    check = scope.check if scope is not None else None
    if check is not None:
        check()


def stops_between_layers(check: Callable[[Any, Any], None]) -> Callable[..., Any]:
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
