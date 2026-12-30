# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Optional

from .family_name_match import _LOCAL_PATH, _WEIGHT_FILE_SUFFIXES, model_identity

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
FULL_LENGTH_STEPS = 20

_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# In "epoch-5-step-12000" the 5 is an epoch, not a step count.
_STEP_COUNT = re.compile(
    r"(?<![a-z0-9.])([1-9]|1[0-6])(?:steps?(?![a-z0-9])|[-_ ]steps?(?![a-z0-9]|[-_ ]\d))"
)
# "Lightning4steps": the count is joined to the speed word.
_JOINED_COUNT = re.compile(
    r"(schnell|dmd|lightning|lcm|turbo|hyper|flash|distilled)"
    r"(?=(?:[1-9]|1[0-6])(?:steps?(?![a-z0-9])|[-_ ]steps?(?![a-z0-9]|[-_ ]\d)))"
)
_NEGATED = re.compile(r"(?<![a-z0-9])(?:de|un|non|no|not|pre|cfg|guidance)[^a-z0-9]+$")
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
    text = identifier or ""
    parts = [part for part in re.split(r"[/\\]+", model_identity(text)) if part]
    local = _LOCAL_PATH.match(text) and "models--" not in text.lower()
    return list(reversed(parts if local or len(parts) < 2 else parts[1:]))


@lru_cache(maxsize = 1024)
def _segment_steps(segment: str, kind: str) -> Optional[int]:
    lower = segment.lower()
    for suffix in _WEIGHT_FILE_SUFFIXES:
        if lower.endswith(suffix):
            segment = segment[: -len(suffix)]
            break
    name = _JOINED_COUNT.sub(r"\1-", _CAMEL_CASE.sub("-", segment).lower())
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
    """A model name without a hint ends the search: a turbo folder can hold the base file, a base repo is another checkpoint."""
    for identifier in identifiers:
        for segment in _name_segments(identifier):
            steps = _segment_steps(segment, kind)
            if steps is not None:
                return steps
            if names_model(segment):
                return None
    return None
