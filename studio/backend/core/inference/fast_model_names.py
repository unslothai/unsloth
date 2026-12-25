# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Few-step checkpoints told by their own name ("...-Lightning-8step"); recipes.ts reads names the same way."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Optional

from .family_name_match import _LOCAL_PATH, _WEIGHT_FILE_SUFFIXES, model_identity

# Steps when the name gives no count: what the publishers run, per kind; first match wins.
FAST_NAMES: dict[str, tuple[tuple[str, int], ...]] = {
    "image": (
        ("schnell", 4),
        ("dmd", 4),
        ("lightning", 6),
        ("lcm", 6),
        ("turbo", 8),
        ("hyper", 8),
        ("flash", 8),
        ("distilled", 8),
    ),
    "video": (
        ("dmd", 4),
        ("lightning", 4),
        ("lcm", 4),
        ("turbo", 4),
        ("hyper", 8),
        ("flash", 8),
        ("distilled", 8),
    ),
}
# A row below this already is a fast recipe, so a name never changes it.
FULL_LENGTH_STEPS = 20

# Civitai spells names as one word: juggernautXL_v9Rdphoto2Lightning.
_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# "epoch-5-step-12000" counts training steps.
_STEP_COUNT = re.compile(
    r"(?<![a-z0-9.])([1-9]|1[0-6])(?:steps?(?![a-z0-9])|[-_ ]steps?(?![a-z0-9]|[-_ ]\d))"
)
# De-Turbo is undistilled again; cfg-distilled keeps its full step count.
_NEGATED = re.compile(r"(?<![a-z0-9])(?:de|un|non|no|not|pre|cfg|guidance)[^a-z0-9]+$")
# "Hyper" and "Flash" are also plain words (Hyper-Realistic, flash photo).
_PLAIN_WORDS = ("hyper", "flash")
_NAME_ENDS = (
    r"(?=[^a-z0-9]*$|[^a-z0-9]+"
    r"(?:sd|flux|gguf|diffusers|lora|merged?|unet|v?\d|i?q\d|fp?\d|bf\d|int\d))"
)


def _name_pattern(name: str) -> re.Pattern:
    word = "dmd2?" if name == "dmd" else name
    ends = _NAME_ENDS if name in _PLAIN_WORDS else ""
    return re.compile(rf"(?<![a-z0-9]){word}(?![a-z0-9]){ends}")


_NAME_PATTERNS = {name: _name_pattern(name) for rows in FAST_NAMES.values() for name, _ in rows}


def _name_segments(identifier: Optional[str]) -> list[str]:
    """File, then folders or repo name; a Hub owner says nothing about the checkpoint."""
    text = identifier or ""
    parts = [part for part in re.split(r"[/\\]+", model_identity(text)) if part]
    local = _LOCAL_PATH.match(text) and "models--" not in text.lower()
    return list(reversed(parts if local or len(parts) < 2 else parts[1:]))


@lru_cache(maxsize = 1024)
def _segment_steps(segment: str, kind: str) -> Optional[int]:
    for suffix in _WEIGHT_FILE_SUFFIXES:
        if segment.lower().endswith(suffix):
            segment = segment[: -len(suffix)]
            break
    name = _CAMEL_CASE.sub("-", segment).lower()
    count = _STEP_COUNT.search(name)
    if count:
        return int(count[1])
    for word, steps in FAST_NAMES[kind]:
        hits = _NAME_PATTERNS[word].finditer(name)
        if any(not _NEGATED.search(name[: hit.start()]) for hit in hits):
            return steps
    return None


def fast_name_steps(
    kind: str, identifiers: tuple[Optional[str], ...], names_model: Callable[[str], bool]
) -> Optional[int]:
    """The step count of the first name that says it is fast, or None. A name of a model without a hint ends the
    search: a folder of turbo files can hold the base one, and a companion base repo is another checkpoint."""
    for identifier in identifiers:
        for segment in _name_segments(identifier):
            steps = _segment_steps(segment, kind)
            if steps is not None:
                return steps
            if names_model(segment):
                return None
    return None
