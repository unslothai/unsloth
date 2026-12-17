# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    # Matroska rounds frame times: snap to the nearest slot (not by decode index, which a dropped
    # frame shifts) within one tick, since this time and the first frame's are each rounded.
    expected = round(relative * rate) / rate
    rounded = 0 < tick < nominal / 2 and abs(relative - expected) <= tick + 1e-9
    if rounded:
        relative = expected
    ticks = getattr(frame, "duration", None)
    duration = float(ticks * base) if ticks and ticks > 0 else nominal
    if rounded and abs(duration - nominal) < tick - 1e-9:
        duration = nominal
    return relative, duration
