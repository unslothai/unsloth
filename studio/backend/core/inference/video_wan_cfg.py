# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-expert CFG for the Wan 2.2 dual-DiT (A14B) pipelines.

Diffusers' WanPipeline / WanImageToVideoPipeline gate CFG for the whole render on the first scale alone
(``do_classifier_free_guidance`` is ``guidance_scale > 1``) while the low-noise expert reads
``guidance_scale_2``. A 1.0 / 3.5 request therefore never encodes the negative prompt and runs the low-noise
stage unguided. ``wan_stage_cfg`` gates CFG per stage instead: the stage whose own scale is above 1 runs it.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator, Optional

_STAGED: dict[type, type] = {}
_STAGED_LOCK = threading.Lock()


def _guided(scale: Any) -> bool:
    return float(scale) > 1.0


def needs_stage_cfg(guidance: Any, guidance_2: Any) -> bool:
    """True when exactly one expert's scale is above 1 (the split diffusers' single gate gets wrong)."""
    if guidance is None or guidance_2 is None:
        return False
    return _guided(guidance) != _guided(guidance_2)


def request_uses_cfg(guidance: Any, guidance_2: Any = None) -> bool:
    """Any denoise step runs an unconditional pass (the memory calibration's ``cfg`` key)."""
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
                # Prompt encoding (before the loop): one stage guides, so the negative prompt must be encoded.
                if t is None:
                    return True
                # The pipeline's own stage split: t >= boundary is the high-noise expert.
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
    """Within the block, ``pipe`` runs CFG only in the expert stage whose scale is above 1.

    A no-op (yields False) unless exactly one scale is above 1 and the pipeline is a two-stage Wan pipeline
    whose ``do_classifier_free_guidance`` is the plain property this overrides.
    """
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
