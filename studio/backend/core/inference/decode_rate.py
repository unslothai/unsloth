# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Iterable


def summed_decode_rate(passes: Iterable[dict]) -> float:
    """``predicted_ms`` excludes each pass's first token."""
    steps = seconds = 0.0
    for timings in passes:
        ms = timings.get("predicted_ms") or 0
        rate = timings.get("predicted_per_second")
        decoded = (timings.get("predicted_n") or 0) - 1 if rate is None else rate * ms / 1000.0
        if ms > 0 and decoded > 0:
            steps += decoded
            seconds += ms / 1000.0
    return steps / seconds if seconds else 0.0
