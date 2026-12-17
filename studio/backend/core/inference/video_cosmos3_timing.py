# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Presentation intervals shared by Cosmos3 continuation and Restyle."""

from __future__ import annotations

import os
from typing import Any


def frame_interval(frame: Any, relative: float, rate: float) -> tuple[float, float]:
    """Return the relative start and the duration to use if this is the final picture."""
    nominal = 1 / rate
    base = getattr(frame, "time_base", None)
    if not base or os.environ.get("UNSLOTH_COSMOS3_FRAME_TIMING", "1") == "0":
        return relative, nominal
    tick = float(base)
    # Matroska rounds e.g. frame 1 at 24 fps to 42 ms. Snap only within half a tick of a
    # nominal slot (not the decode index, which a dropped frame shifts); a gap still holds.
    expected = round(relative * rate) / rate
    rounded = 0 < tick < nominal / 2 and abs(relative - expected) <= tick / 2 + 1e-9
    if rounded:
        relative = expected
    # Other starts determine all preceding intervals. A VFR tail can last many ticks.
    ticks = getattr(frame, "duration", None)
    duration = float(ticks * base) if ticks and ticks > 0 else nominal
    if rounded and abs(duration - nominal) < tick - 1e-9:
        duration = nominal
    return relative, duration
