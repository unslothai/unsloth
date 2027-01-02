# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""PyAV 18.1.1 resampler cycles keep FFmpeg threads until GC."""

from __future__ import annotations

import contextlib
import gc
from typing import Any


def first_aac_frame(av: Any, frame: Any) -> Any:
    # FFmpeg 9 can stall when sound follows an all-zero first AAC frame.
    if av.library_versions["libavcodec"][0] < 63:
        return frame
    samples = frame.to_ndarray()
    if samples.any():
        return frame
    samples.fill(1e-6)
    quiet = av.AudioFrame.from_ndarray(samples, format = frame.format.name, layout = frame.layout.name)
    quiet.sample_rate, quiet.pts, quiet.time_base = frame.sample_rate, frame.pts, frame.time_base
    return quiet


def free_resampler(owner: Any) -> None:
    for held in gc.get_referents(owner):
        kind = type(held).__name__
        if kind == "AudioResampler":
            free_resampler(held)
        elif kind == "Graph":
            for records in gc.get_referents(held):
                if isinstance(records, (dict, list)):
                    records.clear()


class AudioResampler:
    """Copied in unsloth/import_fixes.py: sync both."""

    def __init__(self, av: Any, **options: Any) -> None:
        self._resampler = av.AudioResampler(**options)

    def resample(self, frame: Any) -> list:
        return self._resampler.resample(frame)

    def __del__(self) -> None:
        free_resampler(self.__dict__.pop("_resampler", None))


@contextlib.contextmanager
def freed_encoders(container: Any) -> Any:
    with container:
        try:
            yield container
        finally:
            for stream in container.streams:
                free_resampler(getattr(stream, "codec_context", None))
