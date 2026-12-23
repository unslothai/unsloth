# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""From PyAV 18.1.1 a resampler's filter graph and filters hold each other: a dropped resampler keeps one FFmpeg thread per
CPU core and its audio until the garbage collector runs. An audio encoder holds a resampler of its own."""

from __future__ import annotations

import contextlib
import gc
from typing import Any


def free_resampler(owner: Any) -> None:
    """Break the graph of a PyAV resampler, or of the one inside a codec context. It cannot be used afterwards."""
    for held in gc.get_referents(owner):
        kind = type(held).__name__
        if kind == "AudioResampler":
            free_resampler(held)
        elif kind == "Graph":
            for records in gc.get_referents(held):
                if isinstance(records, (dict, list)):  # 18.1.1 also lists the input filters
                    records.clear()


class AudioResampler:
    """``av.AudioResampler``, freed with its last use. ``unsloth/import_fixes.py`` has a copy."""

    def __init__(self, av: Any, **options: Any) -> None:
        self._resampler = av.AudioResampler(**options)

    def resample(self, frame: Any) -> list:
        return self._resampler.resample(frame)

    def __del__(self) -> None:
        free_resampler(self.__dict__.pop("_resampler", None))


@contextlib.contextmanager
def freed_encoders(container: Any) -> Any:
    """``container`` opened for writing: closed on exit, its audio encoders' resamplers freed."""
    with container:
        try:
            yield container
        finally:
            for stream in container.streams:
                free_resampler(stream.codec_context)
