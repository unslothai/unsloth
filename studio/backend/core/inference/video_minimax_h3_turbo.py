# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional

H3_TURBO_RECIPE_ENV = "UNSLOTH_H3_TURBO_RECIPE"

# "_4step_", "-3Step-", "4-step". "step600" and "epoch-3-step-120" are training steps, "v1.4-steps" a version.
_STEPS = re.compile(
    r"(?<![a-z0-9])(?<![0-9]\.)(1[0-2]|[2-9])(?:-?steps|step|-step(?![-_ ]?[0-9]))(?![a-z0-9])",
    re.IGNORECASE,
)
_V4_TURBO = re.compile(r"minimax_h3_(?:turbo|larryvrh)_v4_", re.IGNORECASE)
_V4_TURBO_STEPS = 8
# Shift 6 for LightX2V's FL2V 768p and Pika's FL2VA files; the 8-step v1.2 went back to 12.
_SHIFT_6 = re.compile(
    r"fl2v_(?:lightx2v_)?turbo_(?!8step_(?:alpha\d+_)?v1\.2_)\d+step_.*768p"
    r"|pika_h3_flex_turbo_\d+step_(?:hd_)?fl2va",
    re.IGNORECASE,
)


class H3TurboRecipe(NamedTuple):
    steps: int
    flow_shift: Optional[float]


def h3_turbo_recipe_enabled() -> bool:
    return (os.environ.get(H3_TURBO_RECIPE_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def recipe_of_name(name: str) -> Optional[H3TurboRecipe]:
    stated = _STEPS.search(name)
    if stated is None and not _V4_TURBO.search(name):
        return None
    steps = int(stated.group(1)) if stated else _V4_TURBO_STEPS
    return H3TurboRecipe(steps, 6.0 if _SHIFT_6.search(name) else None)


def h3_turbo_recipe(pipe: Any) -> Optional[H3TurboRecipe]:
    from . import video_lora

    applied = getattr(pipe, video_lora.LORAS_ATTR, ()) if pipe is not None else ()
    if not applied or not h3_turbo_recipe_enabled():
        return None
    from .video_minimax_h3_pdd import pipe_h3_pdd_heads

    if pipe_h3_pdd_heads(pipe):
        return None
    ids = [str(i) for (i, _w) in getattr(pipe, video_lora.BAKED_SPECS_ATTR, ()) or ()]
    files = [Path(str(path)).name for (_name, path, weight) in applied if weight]
    return next((r for r in map(recipe_of_name, [*files, *ids]) if r is not None), None)
