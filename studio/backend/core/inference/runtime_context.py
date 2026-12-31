# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Mapping
from itertools import chain
from typing import Any, Optional

MAX_REQUESTABLE_CONTEXT = 1048576

UNSET_GENERATION_BUDGET = 2048

# A chat the model reads again within this time is not saved: its file, often gigabytes, would only wear the SSD out.
_SLOT_SAVE_MIN_READ_ENV = "UNSLOTH_SLOT_SAVE_MIN_READ_SECONDS"
_SLOT_SAVE_MIN_READ_S = 20.0


def slot_save_min_read_s() -> float:
    try:
        seconds = float(os.environ.get(_SLOT_SAVE_MIN_READ_ENV) or _SLOT_SAVE_MIN_READ_S)
    except ValueError:
        return _SLOT_SAVE_MIN_READ_S
    return seconds if math.isfinite(seconds) else _SLOT_SAVE_MIN_READ_S


def _field(source: Any, name: str) -> Any:
    """mlx.nn.Module is a dict, so try key and attribute."""
    try:
        if isinstance(source, Mapping) and name in source:
            return source[name]
        return getattr(source, name, None)
    except Exception:
        return None


def _attached_window(model: Any) -> Any:
    try:
        return getattr(model, "max_seq_length", None)
    except Exception:
        return None


def _declared_context_lengths(model: Any) -> Iterator[Any]:
    holders = (
        model,
        _field(model, "config"),
        _field(model, "_config"),
        _field(model, "args"),
    )
    for holder in holders:
        if holder is None:
            continue
        for source in (holder, _field(holder, "text_config")):
            if source is None:
                continue
            value = _field(source, "max_position_embeddings")
            if value is not None:
                yield value


def runtime_context_length(model: Any, fallback: Optional[int] = None) -> Optional[int]:
    candidates = chain(
        (_attached_window(model), fallback),
        _declared_context_lengths(model),
    )
    for value in candidates:
        if isinstance(value, bool):
            continue
        try:
            value_int = int(value)
        # json.loads turns a bare Infinity into a float that int() rejects with OverflowError.
        except (TypeError, ValueError, OverflowError):
            continue
        if value_int > 0:
            return value_int
    return None


def generation_budget_for_window(
    window: Optional[int], prompt_length: int, max_new_tokens: Optional[int]
) -> Optional[int]:
    if max_new_tokens is not None:
        return max_new_tokens
    if not window:
        return UNSET_GENERATION_BUDGET
    free = int(window) - int(prompt_length)
    # A floor of 1 would pass the overflow check on a model loaded narrower than its checkpoint.
    return free if free > 0 else UNSET_GENERATION_BUDGET


def generation_budget_within_context(
    model: Any, prompt_length: int, max_new_tokens: Optional[int]
) -> Optional[int]:
    return generation_budget_for_window(
        runtime_context_length(model), prompt_length, max_new_tokens
    )
