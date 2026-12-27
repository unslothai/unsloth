# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import json
import math
import os
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional

H3_TURBO_RECIPE_ENV = "UNSLOTH_H3_TURBO_RECIPE"

# "_4step_", "-3Step-", "4-step"; not "step600", "epoch-3-step-120" (training) or "v1.4-steps" (version).
_STEPS = re.compile(
    r"(?<![a-z0-9])(?<![0-9]\.)(1[0-2]|[2-9])(?:-?steps|step|-step(?![-_ ]?[0-9]))(?![a-z0-9])",
    re.IGNORECASE,
)
_V4_TURBO = re.compile(r"minimax_h3_(?:turbo|larryvrh)_v4_", re.IGNORECASE)
_V4_TURBO_STEPS = 8
# Shift 6 for LightX2V's FL2V 768p and Pika's FL2VA files; the 8-step v1.2 is back at 12.
_SHIFT_6 = re.compile(
    r"fl2v_(?:lightx2v_)?turbo_(?!8step_(?:alpha\d+_)?v1\.2_)\d+step_.*768p"
    r"|pika_h3_flex_turbo_\d+step_(?:hd_)?fl2va",
    re.IGNORECASE,
)


class H3TurboRecipe(NamedTuple):
    steps: int
    flow_shift: Optional[float]


class H3RenoiseRecipe(NamedTuple):
    """Re-noising: every step predicts the clean clip, then adds fresh noise for the next of ``knots``."""

    knots: tuple[float, ...]
    flow_shift: Optional[float]

    @property
    def steps(self) -> int:
        return len(self.knots) - 1


# fl2va/manifest.json and ref2va/manifest.json of Pika-Labs/Pika-H3-Flex, for its files that come without one.
_PIKA_FLEX = H3RenoiseRecipe((1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0), 12.0)
_PIKA_FLEX_FILE = re.compile(r"pika[-_]h3[-_]flex[-_](?:fl2va|ref2va)(?![a-z0-9])", re.IGNORECASE)
_PIKA_FLEX_REPO = re.compile(r"pika-labs/pika-h3-flex(?::|$)", re.IGNORECASE)
_MANIFEST_MAX_BYTES = 65536
_MANIFEST_MAX_STEPS = 50
# The sound's shift is the family's own; no published adapter asks for another.
_AUDIO_SHIFT = 3.0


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


def recipe_of_manifest(manifest: Any) -> Optional[H3RenoiseRecipe]:
    sampling = manifest.get("sampling") if isinstance(manifest, dict) else None
    if not isinstance(sampling, dict) or sampling.get("method") != "renoise":
        return None
    knots = sampling.get("knots")
    if not isinstance(knots, list) or not 2 <= len(knots) <= _MANIFEST_MAX_STEPS + 1:
        return None
    try:
        numbers = [float(k) for k in knots]
        shift = float(sampling.get("video_shift"))
        audio_shift = float(sampling.get("audio_shift"))
    except (OverflowError, TypeError, ValueError):
        return None
    if (
        numbers[0] != 1000.0
        or numbers[-1] != 0.0
        or not all(a > b for a, b in zip(numbers, numbers[1:]))
        or not (math.isfinite(shift) and 0.0 < shift <= 100.0)
        or audio_shift != _AUDIO_SHIFT
    ):
        return None
    return H3RenoiseRecipe(tuple(k / 1000.0 for k in numbers), shift)


@functools.lru_cache(maxsize = 32)
def _read_manifest(path: str, _changed_ns: int) -> Optional[H3RenoiseRecipe]:
    try:
        with open(path, "rb") as f:
            raw = f.read(_MANIFEST_MAX_BYTES + 1)
        return recipe_of_manifest(json.loads(raw)) if len(raw) <= _MANIFEST_MAX_BYTES else None
    except (OSError, RecursionError, ValueError):
        return None


def _recipe_beside(path: Path) -> Optional[H3RenoiseRecipe]:
    manifest = path.with_name("manifest.json")
    try:
        return _read_manifest(str(manifest), manifest.stat().st_mtime_ns)
    except OSError:
        return None


def h3_turbo_recipe(pipe: Any) -> Optional[H3TurboRecipe | H3RenoiseRecipe]:
    from . import video_lora

    applied = getattr(pipe, video_lora.LORAS_ATTR, ()) if pipe is not None else ()
    if not applied or not h3_turbo_recipe_enabled():
        return None
    from .video_minimax_h3_pdd import pipe_h3_pdd_heads

    if pipe_h3_pdd_heads(pipe):
        return None
    ids = [str(i) for (i, _w) in getattr(pipe, video_lora.BAKED_SPECS_ATTR, ()) or ()]
    paths = [Path(str(path)) for (_name, path, weight) in applied if weight]
    # A LoRA that names its steps goes first: a fast LoRA stacked on Pika's keeps its own sampler.
    named = next((r for r in map(recipe_of_name, [*(p.name for p in paths), *ids]) if r), None)
    if named is not None:
        return named
    stated = next(filter(None, (_recipe_beside(p) for p in paths if p.stem == "adapter")), None)
    if stated is not None:
        return stated
    pika = any(_PIKA_FLEX_FILE.search(p.name) for p in paths) or any(
        map(_PIKA_FLEX_REPO.match, ids)
    )
    return _PIKA_FLEX if pika else None
