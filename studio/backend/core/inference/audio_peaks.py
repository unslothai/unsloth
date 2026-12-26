# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Waveform bars for recordings too long to decode in a browser tab: an hour takes 2.6 GB there."""

from __future__ import annotations

import math
import os
import wave
from typing import BinaryIO

import numpy as np

from core.inference.audio_inputs import AudioInputError, _av_open, _decoded_frames

# As WAVEFORM_BARS and computePeaks in the frontend's waveform-peaks.ts.
BARS = 240
_SILENCE = 0.001
_READ_FRAMES = 1 << 18
_CACHE_MAX = 256
_cache: dict[tuple[int, int, int, int], list[float]] = {}


def file_peaks(handle: BinaryIO) -> list[float]:
    """0..1 per bar. Takes an open file, so the caller's ownership checks decide what is read."""
    stat = os.fstat(handle.fileno())
    key = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(key)
    if cached is None:
        cached = _scaled(_wav_peaks(handle) if _is_pcm16(handle) else _decoded_peaks(handle))
        if len(_cache) >= _CACHE_MAX:
            _cache.clear()
        _cache[key] = cached
    return cached


def _scaled(peaks: np.ndarray) -> list[float]:
    loudest = float(peaks.max())
    if not loudest >= _SILENCE:
        return [0.0] * BARS
    return [round(float(peak) / loudest, 4) for peak in peaks]


def _is_pcm16(handle: BinaryIO) -> bool:
    handle.seek(0)
    try:
        with wave.open(handle, "rb") as reader:
            return reader.getsampwidth() == 2
    except (wave.Error, EOFError):
        return False


def _wav_peaks(handle: BinaryIO) -> np.ndarray:
    peaks = np.zeros(BARS)
    handle.seek(0)
    with wave.open(handle, "rb") as reader:
        # A WAV written to a pipe names a length it does not have.
        size = os.fstat(handle.fileno()).st_size
        total = min(reader.getnframes(), size // reader.getnchannels() // 2)
        for bar in range(BARS if total else 0):
            at = bar * total // BARS
            end = max(at + 1, (bar + 1) * total // BARS)
            reader.setpos(at)
            while at < end:
                data = reader.readframes(min(_READ_FRAMES, end - at))
                block = np.frombuffer(data, dtype = "<i2", count = len(data) // 2)
                if not block.size:
                    break
                peaks[bar] = max(peaks[bar], int(block.max()), -int(block.min()))
                at += _READ_FRAMES
    return peaks / 32768


def _level(samples: np.ndarray) -> float:
    if samples.dtype == np.uint8:
        return float(np.abs(samples.astype(np.int16) - 128).max()) / 128
    peak = max(float(samples.max()), -float(samples.min()))
    return peak / -float(np.iinfo(samples.dtype).min) if samples.dtype.kind == "i" else peak


def _decoded_peaks(handle: BinaryIO) -> np.ndarray:
    import av

    levels: list[float] = []
    starts: list[int] = []
    total = 0
    handle.seek(0)
    try:
        with _av_open(av, handle) as container:
            if container.streams.audio:
                for frame in _decoded_frames(av, container):
                    if frame.samples:
                        starts.append(total)
                        levels.append(_level(frame.to_ndarray()))
                        total += frame.samples
    except Exception as exc:  # noqa: BLE001 - a corrupt end keeps what decoded, like transcode()
        if not total:
            raise AudioInputError(400, "This file is not audio Unsloth can read.") from exc
    peaks = np.zeros(BARS)
    for start, end, level in zip(starts, [*starts[1:], total], levels):
        for bar in range(start * BARS // total, (end - 1) * BARS // total + 1):
            if peaks[bar] < level < math.inf:
                peaks[bar] = level
    return peaks
