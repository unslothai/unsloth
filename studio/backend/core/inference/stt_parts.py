# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Split long recordings for speech engines that read a whole clip at once."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Iterator

PART_SECONDS = 5 * 60


def wav_parts(path: Path, part_seconds: int = PART_SECONDS) -> Iterator[tuple[float, float, bytes]]:
    """``(start_s, end_s, wav)`` pieces of a prepared 16 kHz mono 16-bit WAV, cut in a pause if one is near."""
    import numpy as np

    from core.inference.stt_sidecar import _stt_quiet_window_end

    with wave.open(str(path), "rb") as source:
        rate, total = source.getframerate(), source.getnframes()
        window = part_seconds * rate
        start = 0
        while start < total:
            source.setpos(start)
            # A short tail joins the last part: engines refuse or invent text for a sliver.
            left = total - start
            pcm = source.readframes(left if left <= window * 1.1 else window + 1)
            samples = np.frombuffer(pcm, dtype = "<i2")
            if not len(samples):
                return
            end = len(samples)
            if end < left:
                end = _stt_quiet_window_end(samples, 0, window) or window
            out = io.BytesIO()
            with wave.open(out, "wb") as part:
                part.setnchannels(1)
                part.setsampwidth(2)
                part.setframerate(rate)
                part.writeframes(pcm[: end * 2])
            yield start / rate, (start + end) / rate, out.getvalue()
            start += end
