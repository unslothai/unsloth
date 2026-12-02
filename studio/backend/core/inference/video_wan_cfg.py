# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-expert CFG for Wan 2.2 dual-DiT pipelines; diffusers gates CFG on guidance_scale, dropping guidance_scale_2."""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator, Optional

_STAGED: dict[type, type] = {}
_STAGED_LOCK = threading.Lock()


def _guided(scale: Any) -> bool:
    return float(scale) > 1.0


def needs_stage_cfg(guidance: Any, guidance_2: Any) -> bool:
    if guidance is None or guidance_2 is None:
        return False
    return _guided(guidance) != _guided(guidance_2)


def request_uses_cfg(guidance: Any, guidance_2: Any = None) -> bool:
    return _guided(guidance) or (guidance_2 is not None and _guided(guidance_2))


def _staged_class(base: type) -> type:
    with _STAGED_LOCK:
        staged = _STAGED.get(base)
        if staged is None:

            def do_classifier_free_guidance(self: Any) -> bool:
                gate = self.__dict__.get("_unsloth_wan_stage_cfg")
                if gate is None:
                    return base.do_classifier_free_guidance.fget(self)
                high, low, boundary = gate
                t = getattr(self, "_current_timestep", None)
                # Prompt encoding has no timestep: keep CFG on so the negative prompt is encoded.
                if t is None:
                    return True
                return high if bool(t >= boundary) else low

            staged = type(
                base.__name__,
                (base,),
                {
                    "do_classifier_free_guidance": property(do_classifier_free_guidance),
                    "__module__": base.__module__,
                    "__qualname__": base.__qualname__,
                },
            )
            _STAGED[base] = staged
        return staged


@contextlib.contextmanager
def wan_stage_cfg(pipe: Any, guidance: Any, guidance_2: Optional[Any]) -> Iterator[bool]:
    """No-op (yields False) unless exactly one scale is above 1 on a two-stage Wan pipeline."""
    base = type(pipe)
    boundary_ratio = getattr(getattr(pipe, "config", None), "boundary_ratio", None)
    num_train = getattr(
        getattr(getattr(pipe, "scheduler", None), "config", None), "num_train_timesteps", None
    )
    if (
        not needs_stage_cfg(guidance, guidance_2)
        or boundary_ratio is None
        or num_train is None
        or not isinstance(getattr(base, "do_classifier_free_guidance", None), property)
    ):
        yield False
        return
    boundary = float(boundary_ratio) * num_train
    pipe.__dict__["_unsloth_wan_stage_cfg"] = (_guided(guidance), _guided(guidance_2), boundary)
    pipe.__class__ = _staged_class(base)
    try:
        yield True
    finally:
        pipe.__class__ = base
        pipe.__dict__.pop("_unsloth_wan_stage_cfg", None)
