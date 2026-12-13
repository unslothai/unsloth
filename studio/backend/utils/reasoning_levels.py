# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Named thinking levels, and the one a model without the chosen level runs at."""

from __future__ import annotations

from typing import Iterable

EFFORT_SCALE = ("minimal", "low", "medium", "high", "xhigh", "max")


def offered_levels(levels: Iterable[str] | None) -> list[str]:
    """A model's levels in scale order, without "none" or names outside the scale."""
    offered = set(levels or ())
    return [level for level in EFFORT_SCALE if level in offered]


def closest_effort(effort: str, levels: Iterable[str] | None) -> str:
    """The nearest offered level below ``effort``, else the lowest one (the chat composer's clamp)."""
    offered = offered_levels(levels)
    if not offered or effort in offered or effort not in EFFORT_SCALE:
        return effort
    if effort == "xhigh" and "max" in offered:
        return "max"
    rank = EFFORT_SCALE.index(effort)
    below = [level for level in offered if EFFORT_SCALE.index(level) < rank]
    return below[-1] if below else offered[0]
