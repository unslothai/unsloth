# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Z-Image, Krea 2 and FLUX.2 klein prompt encodes without a K/V cache, keeping only the hidden states they read."""

from __future__ import annotations

import functools
import inspect
import os
from typing import Any, Callable, Optional

_ENV = "UNSLOTH_DIFFUSION_TE_NO_KV"
_MARK = "_unsloth_te_lean"


def _klein_layers(pipe: Any, kwargs: dict) -> tuple:
    layers = kwargs.get("hidden_states_layers")
    if layers is None:
        stock = inspect.signature(getattr(type(pipe), "_get_qwen3_prompt_embeds"))
        layers = stock.parameters["hidden_states_layers"].default
    return tuple(layers)


# (method, source needles, indices from the pipe and the call's keywords)
_TARGETS: tuple[tuple[str, tuple[str, ...], Callable[[Any, dict], Any]], ...] = (
    (
        "_encode_prompt",
        ("output_hidden_states=True", ").hidden_states[-2]"),
        lambda pipe, kwargs: (-2,),
    ),
    (
        "get_text_hidden_states",
        (
            "output_hidden_states=True",
            "outputs.hidden_states[i] for i in self.text_encoder_select_layers",
        ),
        lambda pipe, kwargs: tuple(getattr(pipe, "text_encoder_select_layers", None) or ()),
    ),
    (
        "_get_qwen3_prompt_embeds",
        ("output_hidden_states=True", "output.hidden_states[k] for k in hidden_states_layers"),
        _klein_layers,
    ),
)


def _enabled() -> bool:
    return (os.environ.get(_ENV) or "1").strip().lower() not in ("0", "false", "off", "no")


def _no_cache(module: Any, args: tuple, kwargs: dict) -> tuple:
    kwargs["use_cache"] = False
    return args, kwargs


def _target(pipe: Any) -> Optional[tuple[str, Callable[[Any, dict], Any]]]:
    for name, needles, indices in _TARGETS:
        method = inspect.getattr_static(type(pipe), name, None)
        if not callable(method):
            continue
        try:
            source = inspect.getsource(method)
        except Exception:  # noqa: BLE001
            continue
        if all(needle in source for needle in needles):
            return name, indices
    return None


def lean_text_encode(pipe: Any, logger: Any = None) -> bool:
    if not _enabled() or pipe is None:
        return False
    found = _target(pipe)
    if found is None:
        return False
    name, indices_of = found
    original = getattr(pipe, name, None)
    if not callable(original) or getattr(pipe, "text_encoder", None) is None:
        return False
    if getattr(original, _MARK, False):
        return True

    from .diffusion_prompt_cache import is_transparent_wrapper, mark_transparent_wrapper
    from .diffusion_te_select import run_selected

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # read at call time: a later load step may swap in a quantised copy
        current = getattr(pipe, "text_encoder", None)
        if not hasattr(current, "register_forward_pre_hook"):
            return original(*args, **kwargs)
        handle = current.register_forward_pre_hook(_no_cache, with_kwargs = True)
        try:
            indices = indices_of(pipe, kwargs)
            if not indices:
                return original(*args, **kwargs)
            return run_selected(current, indices, lambda: original(*args, **kwargs))
        finally:
            handle.remove()

    setattr(wrapper, _MARK, True)
    stock = inspect.getattr_static(type(pipe), name, None)
    if is_transparent_wrapper(original) or (
        getattr(original, "__self__", None) is pipe and getattr(original, "__func__", None) is stock
    ):
        mark_transparent_wrapper(wrapper)
    setattr(pipe, name, wrapper)
    if logger is not None:
        logger.info(
            "diffusion.te_lean: %s.%s skips the text encoder's unused K/V cache and keeps only the hidden "
            "states it reads",
            type(pipe).__name__,
            name,
        )
    return True


__all__ = ["lean_text_encode"]
