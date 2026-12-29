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


_LIBRARY_STEPS = (
    ("diffusers.models.model_loading_utils", "set_module_tensor_to_device"),
    ("transformers.core_model_loading", "set_param_for_module"),
    ("transformers.modeling_utils", "_load_parameter_into_model"),
)


def _stop_in_from_pretrained() -> None:
    """``from_pretrained`` reads whole shards, so each tensor step checks for a stop; stays installed."""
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
        except Exception:  # noqa: BLE001 -- other library versions: skip that step
            continue


@contextlib.contextmanager
def load_stop_scope(check: Callable[[], None]) -> Iterator[None]:
    if (os.environ.get(LOAD_STOP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        yield
        return
    _stop_in_from_pretrained()
    _stop_in_module_moves()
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


_ONTO_A_CARD: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_load_onto_a_card", default = False
)


def _stop_in_module_moves() -> None:
    """``Module.to(card)`` copies a whole model in one call, so each layer checks for a stop; stays installed."""
    try:
        import torch
    except ImportError:
        return
    module = torch.nn.Module
    move, apply = getattr(module, "to", None), getattr(module, "_apply", None)
    if move is None or apply is None or getattr(move, "_unsloth_load_stop", False):
        return

    def onto_a_card(args: tuple, kwargs: dict) -> bool:
        try:
            device = torch._C._nn._parse_to(*args, **kwargs)[0]
        except Exception:  # noqa: BLE001 -- the call itself reports it
            return False
        return device is not None and device.type not in ("cpu", "meta")

    @functools.wraps(move)
    def checked_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _SCOPE.get() is None:
            return move(self, *args, **kwargs)
        # Moves to the host are often a cleanup, which must run to its end.
        token = _ONTO_A_CARD.set(onto_a_card(args, kwargs))
        try:
            return move(self, *args, **kwargs)
        finally:
            _ONTO_A_CARD.reset(token)

    @functools.wraps(apply)
    def checked_apply(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _ONTO_A_CARD.get():
            raise_if_load_stopped()
        return apply(self, *args, **kwargs)

    checked_to._unsloth_load_stop = True
    module.to, module._apply = checked_to, checked_apply
