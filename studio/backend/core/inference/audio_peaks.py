# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import os
import time
import wave
from array import array
from typing import BinaryIO, Callable, TypeVar

import numpy as np
from anyio import CapacityLimiter, to_thread

from core.inference.audio_inputs import AudioInputError, _av_open, _decoded_frames, load_av
from utils.media_tracks import UnreadableTrack

# As WAVEFORM_BARS and computePeaks in the frontend's waveform-peaks.ts.
BARS = 240
T = TypeVar("T")
_SILENCE = 0.001
_READ_FRAMES = 1 << 18
_HEADER_CHUNKS_MAX = 64
_CACHE_MAX = 256
_cache: dict[tuple[int, int, int, int], tuple[list[float], float]] = {}
# A few MB of silent FLAC or empty RIFF chunks can keep a decoder busy for hours.
_MAX_SECONDS = 120
_ADMITTED_MAX = 32
_slots = CapacityLimiter(2)
_admitted: list[None] = []


async def limited(read: Callable[[], T]) -> T:
    # Counted here: run_sync yields before it queues, so a burst would pass a check of the queue.
    if len(_admitted) >= _ADMITTED_MAX:
        raise AudioInputError(429, "Too many waveforms are being drawn. Try again in a moment.")
    _admitted.append(None)
    try:
        return await to_thread.run_sync(read, limiter = _slots)
    finally:
        _admitted.pop()


class _Timed:
    def __init__(self, handle: BinaryIO):
        self._handle = handle
        self._until = time.monotonic() + _MAX_SECONDS
        self.name = str(getattr(handle, "name", ""))
        self.fileno, self.seek, self.tell = handle.fileno, handle.seek, handle.tell

    def read(self, size: int = -1) -> bytes:
        if time.monotonic() > self._until:
            raise AudioInputError(413, "This recording takes too long to draw.")
        return self._handle.read(size)


def file_peaks(handle: BinaryIO) -> list[float]:
    return file_outline(handle)[0]


def file_outline(handle: BinaryIO) -> tuple[list[float], float]:
    """0..1 per bar, and the seconds. No ownership check here: the caller must have made it."""
    stat = os.fstat(handle.fileno())
    key = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(key)
    if cached is None:
        handle = _Timed(handle)
        read = None
        if _is_pcm16(handle):
            try:
                read = _wav_peaks(handle)
            except (wave.Error, EOFError, RuntimeError):
                pass
        peaks, seconds = _decoded_peaks(handle) if read is None else read
        cached = _scaled(peaks), round(seconds, 3)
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
    handle.seek(12)
    # wave walks every chunk before the samples in Python; a million empty ones freeze all threads.
    for _ in range(_HEADER_CHUNKS_MAX):
        head = handle.read(8)
        if len(head) < 8:
            return False
        if head[:4] == b"data":
            break
        size = int.from_bytes(head[4:], "little")
        handle.seek(size + size % 2, os.SEEK_CUR)
    else:
        return False
    handle.seek(0)
    try:
        with wave.open(handle, "rb") as reader:
            return reader.getsampwidth() == 2
    except (wave.Error, EOFError, RuntimeError):
        return False


def _wav_peaks(handle: BinaryIO) -> tuple[np.ndarray, float]:
    peaks = np.zeros(BARS)
    handle.seek(0)
    with wave.open(handle, "rb") as reader:
        channels = reader.getnchannels()
        # A WAV written to a pipe names a length it does not have.
        size = os.fstat(handle.fileno()).st_size
        total = min(reader.getnframes(), size // channels // 2)
        heard = 0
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
                heard = at + block.size // channels
                at += _READ_FRAMES
        return peaks / 32768, heard / max(1, reader.getframerate())


def _level(samples: np.ndarray) -> float:
    if samples.dtype == np.uint8:
        return float(np.abs(samples.astype(np.int16) - 128).max()) / 128
    peak = max(float(samples.max()), -float(samples.min()))
    return peak / -float(np.iinfo(samples.dtype).min) if samples.dtype.kind == "i" else peak


def _decoded_peaks(handle: BinaryIO) -> tuple[np.ndarray, float]:
    av = load_av()
    levels, starts = array("d"), array("q")
    total = 0
    seconds = 0.0
    handle.seek(0)
    try:
        with _av_open(av, handle) as container:
            if container.streams.audio:
                for frame in _decoded_frames(av, container):
                    if frame.samples:
                        starts.append(total)
                        levels.append(_level(frame.to_ndarray()))
                        total += frame.samples
                        seconds += frame.samples / frame.sample_rate
    except AudioInputError:
        raise
    except UnreadableTrack as exc:
        raise AudioInputError(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - a corrupt end keeps what decoded, like transcode()
        if not total:
            raise AudioInputError(400, "This file is not audio Unsloth can read.") from exc
    peaks = np.zeros(BARS)
    for start, end, level in zip(starts, starts[1:] + array("q", [total]), levels):
        for bar in range(start * BARS // total, (end - 1) * BARS // total + 1):
            if peaks[bar] < level < math.inf:
                peaks[bar] = level
    return peaks, seconds
