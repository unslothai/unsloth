# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Trims, effects and joins for gallery clips. NumPy only: Studio installs no SciPy on Windows."""

from __future__ import annotations

import contextlib
import math
import tempfile
import uuid
import wave
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np

from core.inference.audio_inputs import (
    MAX_RATE,
    AudioInputError,
    _av_open,
    _decoded_frames,
    transcode,
)

EFFECTS = ("phone", "radio", "room", "hall", "far", "warm")
BACKGROUNDS = ("rain", "cafe", "hum")
DEFAULT_AMOUNT = 0.6
DEFAULT_BACKGROUND_LEVEL = 0.4
TAIL_SECONDS = {"room": 0.4, "far": 0.7, "hall": 1.8}

_UNREADABLE = "This clip could not be read."
_SPOOL_BYTES = 64 * 1024 * 1024
_HOPS_PER_BLOCK = 256
_WORK_RMS = 0.1
_CEILING = 0.97
_GATE = 1e-5
_LOOP_SECONDS = 20
# One 20 s loop at 48 kHz stereo is 7.7 MB; larger loops are not kept.
_KEPT_LOOP_SAMPLES = 2 * 48000 * _LOOP_SECONDS
_RAMP_SECONDS = 0.008
# WAV sizes are 32-bit.
_WAV_MAX_BYTES = (1 << 32) - (1 << 16)

Effect = Callable[[np.ndarray], np.ndarray]


class _Wave:
    def __init__(self, reader: wave.Wave_read):
        self._reader = reader
        self.rate = reader.getframerate()
        self.channels = reader.getnchannels()
        self.frames = reader.getnframes()

    def read(self, first: int, count: int) -> np.ndarray:
        self._reader.setpos(first)
        data = np.frombuffer(self._reader.readframes(count), dtype = "<i2")
        return data.reshape(-1, self.channels).astype(np.float32) / 32768


class _Spool:
    def __init__(self, handle: Any, rate: int, channels: int):
        self._handle = handle
        self.rate = rate
        self.channels = channels
        self.frames = 0

    def write(self, block: np.ndarray) -> None:
        self._handle.write(np.ascontiguousarray(block, dtype = np.float32).tobytes())
        self.frames += len(block)

    def read(self, first: int, count: int) -> np.ndarray:
        self._handle.seek(first * self.channels * 4)
        data = self._handle.read(max(0, min(count, self.frames - first)) * self.channels * 4)
        return np.frombuffer(data, dtype = np.float32).reshape(-1, self.channels)


def _spool_file(near: Path) -> Any:
    return tempfile.SpooledTemporaryFile(max_size = _SPOOL_BYTES, dir = str(near.parent))


def _frame_samples(frame: Any) -> np.ndarray:
    data = frame.to_ndarray()
    data = data.T if frame.format.is_planar else data.reshape(-1, len(frame.layout.channels))
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128) / 128
    if data.dtype.kind == "i":
        return data.astype(np.float32) / -float(np.iinfo(data.dtype).min)
    return data.astype(np.float32)


def _open_wave(path: Path) -> Optional[wave.Wave_read]:
    try:
        reader = wave.open(str(path), "rb")
    except (wave.Error, EOFError):
        return None
    if reader.getsampwidth() == 2:
        return reader
    reader.close()
    return None


@contextlib.contextmanager
def _samples(path: Path, near: Path) -> Iterator[Any]:
    reader = _open_wave(path)
    if reader is not None:
        with reader:
            yield _Wave(reader)
        return
    # Stems are float WAVs, which wave cannot read.
    import av

    with _spool_file(near) as handle:
        spool: Optional[_Spool] = None
        try:
            with _av_open(av, str(path)) as container:
                for frame in _decoded_frames(av, container):
                    if spool is None:
                        spool = _Spool(handle, frame.sample_rate, len(frame.layout.channels))
                    spool.write(_frame_samples(frame))
        except (av.error.FFmpegError, IndexError):
            pass
        if spool is None or not spool.rate:
            raise AudioInputError(400, _UNREADABLE)
        yield spool


def _hop(rate: int) -> int:
    return max(1, rate // 100)


def _hop_power(block: np.ndarray, rate: int) -> np.ndarray:
    power = np.square(block, dtype = np.float64).mean(axis = 1)
    starts = np.arange(0, len(power), _hop(rate))
    return np.add.reduceat(power, starts) / np.diff(np.append(starts, len(power)))


class _Loudness:
    def __init__(self) -> None:
        self._sum = 0.0
        self._count = 0

    def add(self, block: np.ndarray, rate: int) -> None:
        if len(block):
            power = _hop_power(block, rate)
            loud = power[power > _GATE]
            self._sum += float(loud.sum())
            self._count += len(loud)

    @property
    def rms(self) -> float:
        return math.sqrt(self._sum / self._count) if self._count else 0.0


class _Fir:
    def __init__(self, ir: np.ndarray, rate: int):
        ir = ir.reshape(len(ir), -1)
        self._over = len(ir) - 1
        self._size = 1 << (_hop(rate) * _HOPS_PER_BLOCK + self._over - 1).bit_length()
        self._response = np.fft.rfft(ir, self._size, axis = 0)
        self._tail: Optional[np.ndarray] = None

    def __call__(self, block: np.ndarray) -> np.ndarray:
        spectrum = np.fft.rfft(block, self._size, axis = 0) * self._response
        out = np.fft.irfft(spectrum, self._size, axis = 0)[: len(block) + self._over]
        if self._tail is not None:
            out[: self._over] += self._tail
        self._tail = out[len(block) :].copy()
        return out[: len(block)].astype(np.float32)


def _low_pass(freqs: np.ndarray, cutoff: float, order: int) -> np.ndarray:
    return 1 / np.sqrt(1 + (freqs / cutoff) ** (2 * order))


def _high_pass(freqs: np.ndarray, cutoff: float, order: int) -> np.ndarray:
    return 1 / np.sqrt(1 + (cutoff / np.maximum(freqs, 1e-3)) ** (2 * order))


def _shelf(freqs: np.ndarray, corner: float, low_db: float, high_db: float) -> np.ndarray:
    low, high = 10 ** (low_db / 20), 10 ** (high_db / 20)
    x = (freqs / corner) ** 2
    return np.sqrt((low**2 + high**2 * x) / (1 + x))


def _fir(rate: int, gain: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Minimum phase, so clips stay in time."""
    size, taps = 32768, 8192
    magnitude = np.maximum(gain(np.fft.rfftfreq(size, 1 / rate)), 1e-5)
    cepstrum = np.fft.irfft(np.log(magnitude), size)
    cepstrum[1 : size // 2] *= 2
    cepstrum[size // 2 + 1 :] = 0
    ir = np.fft.irfft(np.exp(np.fft.rfft(cepstrum)), size)[:taps]
    ir[taps // 2 :] *= np.cos(np.linspace(0, math.pi / 2, taps - taps // 2)) ** 2
    return ir


def _reverb(rate: int, channels: int, seconds: float, delay: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = int(seconds * 1.1 * rate)
    when = (np.arange(count) / rate)[:, None]
    spectrum = np.fft.rfft(rng.standard_normal((count, channels)), axis = 0)
    freqs = np.fft.rfftfreq(count, 1 / rate)
    ir = np.zeros((count, channels))
    edges = np.concatenate([[0], np.geomspace(200, 10000, 12), [math.inf]])
    for low, high in zip(edges, edges[1:]):
        middle = min(max(low, 200), 10000)
        gain = np.interp(middle, (200, 500, 1500, 10000), (0.4, 1.0, 1.0, 0.5))
        decay = np.interp(middle, (200, 1500, 5000, 10000), (1.0, 1.0, 0.7, 0.35))
        band = np.where(((freqs >= low) & (freqs < high))[:, None], spectrum, 0)
        ir += gain * np.fft.irfft(band, count, axis = 0) * 10 ** (-3 * when / (seconds * decay))
    ir *= 1 - np.exp(-when / (seconds * 0.01))
    peak = float(np.abs(ir).max()) or 1.0
    for channel in range(channels):
        at = (rng.uniform(0.002, 0.03 + seconds * 0.02, 8) * rate).astype(int)
        at = at[at < count]
        ir[at, channel] += peak * rng.uniform(0.6, 1.6, len(at)) * rng.choice((-1, 1), len(at))
    ir /= np.sqrt(np.square(ir).sum(axis = 0, keepdims = True))
    return np.concatenate([np.zeros((int(delay * rate), channels)), ir])


def _echo(dry: float, wet: float, reverb: np.ndarray) -> np.ndarray:
    ir = wet * reverb
    ir[0] += dry
    return ir


class _Compressor:
    def __init__(self, rate: int, amount: float):
        self._rate = rate
        self._slope = 0.75 * min(1.0, amount * 1.4)
        self._gain = 0.0

    def __call__(self, block: np.ndarray) -> np.ndarray:
        over = 10 * np.log10(_hop_power(block, self._rate) + 1e-12) + 32
        gains = [self._gain]
        for target in -self._slope * np.maximum(over, 0):
            pull = 0.7 if target < gains[-1] else 0.065
            gains.append(gains[-1] + pull * (float(target) - gains[-1]))
        self._gain = gains[-1]
        at = np.arange(len(block)) / _hop(self._rate)
        curve = 10 ** (np.interp(at, np.arange(len(gains)), gains) / 20)
        return (block * curve[:, None]).astype(np.float32)


def _saturated(block: np.ndarray, drive: float) -> np.ndarray:
    return np.tanh(block * drive) / drive


class _Loop:
    def __init__(self, tile: np.ndarray):
        self._tile = tile.astype(np.float32)
        self._tile.setflags(write = False)

    def at(self, first: int, count: int) -> np.ndarray:
        return np.take(self._tile, np.arange(first, first + count), axis = 0, mode = "wrap")


def _shaped_noise(
    rng: np.random.Generator, rate: int, channels: int, gain: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    count = _LOOP_SECONDS * rate
    spectrum = np.fft.rfft(rng.standard_normal((count, channels)), axis = 0)
    spectrum *= gain(np.fft.rfftfreq(count, 1 / rate))[:, None]
    return _level(np.fft.irfft(spectrum, count, axis = 0))


def _level(noise: np.ndarray) -> np.ndarray:
    return noise / (math.sqrt(float(np.square(noise).mean())) or 1.0)


def _wrapped(noise: np.ndarray, ir: np.ndarray) -> np.ndarray:
    count = len(noise)
    ir = ir.reshape(len(ir), -1)[:count]
    response = np.fft.rfft(ir, count, axis = 0)
    return np.fft.irfft(np.fft.rfft(noise, axis = 0) * response, count, axis = 0)


def _pings(
    rng: np.random.Generator,
    rate: int,
    channels: int,
    times: int,
    tones: tuple[float, float],
    decay: tuple[float, float],
) -> np.ndarray:
    count = _LOOP_SECONDS * rate
    out = np.zeros((count, channels))
    top = min(tones[1], rate * 0.45)
    for _ in range(times):
        fade = rng.uniform(*decay)
        when = np.arange(int(fade * 6 * rate)) / rate
        tone = rng.uniform(min(tones[0], top * 0.5), top)
        hit = np.sin(2 * math.pi * tone * when + rng.uniform(0, 6)) * np.exp(-when / fade)
        at = (int(rng.integers(count)) + np.arange(len(when))) % count
        out[at] += hit[:, None] * rng.exponential(1.0) * rng.uniform(0.4, 1.0, channels)
    return out


def _rain(rng: np.random.Generator, rate: int, channels: int) -> np.ndarray:
    def patter(freqs: np.ndarray) -> np.ndarray:
        tilt = (np.maximum(freqs, 200) / 1000) ** -0.35
        return _high_pass(freqs, 350, 1) * _low_pass(freqs, 9000, 1) * tilt

    drops = _level(_pings(rng, rate, channels, 1600, (1200, 7000), (0.0008, 0.004)))
    return _shaped_noise(rng, rate, channels, patter) + 0.45 * drops


def _murmur(rng: np.random.Generator, rate: int, channels: int) -> np.ndarray:
    count = _LOOP_SECONDS * rate
    out = np.zeros((count, channels))
    pitch, pan = rng.uniform(95, 220), rng.uniform(0.3, 1.0, channels)
    start = at = int(rng.integers(count))
    while at < start + count:
        if rng.random() < 0.12:
            at += int(rng.uniform(0.3, 1.4) * rate)
        size = int(rng.uniform(0.12, 0.3) * rate)
        glide = pitch * rng.uniform(0.85, 1.2) * np.linspace(1.05, 0.9, size)
        saw = 2 * (np.cumsum(glide) / rate % 1) - 1
        freqs = np.fft.rfftfreq(size, 1 / rate)
        throat = sum(
            gain / (1 + ((freqs - rng.uniform(*span)) / width) ** 2)
            for gain, span, width in ((1.0, (300, 800), 90), (0.45, (900, 2300), 160))
        )
        voiced = np.fft.irfft(np.fft.rfft(saw) * throat, size) * np.hanning(size)
        out[(at + np.arange(size)) % count] += voiced[:, None] * pan * rng.uniform(0.5, 1.0)
        at += int(size * rng.uniform(0.7, 0.95))
    return out


def _cafe(rng: np.random.Generator, rate: int, channels: int) -> np.ndarray:
    voices = _level(sum(_murmur(rng, rate, channels) for _ in range(9)))
    cups = _pings(rng, rate, channels, 14, (2400, 6500), (0.02, 0.09)) * 1.2
    room = _echo(0.5, 0.8, _reverb(rate, channels, 0.7, 0.008, 3))
    bed = _shaped_noise(rng, rate, channels, lambda freqs: _low_pass(freqs, 350, 1))
    soft = _fir(rate, lambda freqs: _low_pass(freqs, 3800, 1) * _high_pass(freqs, 110, 2))
    return _wrapped(_wrapped(voices + cups, room), soft) + 0.2 * bed


def _hum(rng: np.random.Generator, rate: int, channels: int) -> np.ndarray:
    when = np.arange(_LOOP_SECONDS * rate) / rate
    partials = ((60, 0.5), (120, 1.0), (180, 0.35), (240, 0.45), (360, 0.2), (480, 0.12))
    tone = sum(
        gain * np.sin(2 * math.pi * freq * when + rng.uniform(0, 6)) for freq, gain in partials
    )
    air = _shaped_noise(rng, rate, channels, lambda freqs: _low_pass(freqs, 260, 1))
    return _level(tone)[:, None] + 0.35 * air


_BACKGROUND_MAKERS = {"rain": _rain, "cafe": _cafe, "hum": _hum}


def _make_background(kind: str, rate: int, channels: int) -> _Loop:
    # Fixed, so the saved clip matches its preview.
    rng = np.random.default_rng(20)
    return _Loop(_level(_BACKGROUND_MAKERS[kind](rng, rate, channels)))


# One per kind: people try them all, then save.
_kept_background = lru_cache(maxsize = len(_BACKGROUND_MAKERS))(_make_background)


def _background(kind: str, rate: int, channels: int) -> _Loop:
    small = rate * channels * _LOOP_SECONDS <= _KEPT_LOOP_SAMPLES
    return (_kept_background if small else _make_background)(kind, rate, channels)


def _mixed(blocks: Effect, amount: float) -> Effect:
    mix = min(1.0, amount * 2)
    return lambda block: mix * blocks(block) + (1 - mix) * block


def _phone(rate: int, channels: int, amount: float) -> Effect:
    band = _fir(rate, lambda freqs: _high_pass(freqs, 300, 5) * _low_pass(freqs, 3400, 6))
    before, after = _Fir(band, rate), _Fir(band, rate)
    return _mixed(lambda block: after(_saturated(before(block), 1 + 4 * amount)), amount)


def _radio(rate: int, channels: int, amount: float) -> Effect:
    band = _fir(rate, lambda freqs: _high_pass(freqs, 150, 4) * _low_pass(freqs, 5000, 4))
    before, after, squeeze = _Fir(band, rate), _Fir(band, rate), _Compressor(rate, amount)
    rng = np.random.default_rng(11)
    pops = _pings(rng, rate, channels, 6 * _LOOP_SECONDS, (900, 4500), (0.0002, 0.0012))
    hiss = _shaped_noise(rng, rate, channels, lambda freqs: _low_pass(freqs, 5000, 2))
    crackle = _Loop(amount * (0.05 * pops + 0.003 * hiss))
    position = 0

    def tuned(block: np.ndarray) -> np.ndarray:
        nonlocal position
        noise = crackle.at(position, len(block))
        position += len(block)
        return after(_saturated(squeeze(before(block)), 1 + 3 * amount) + noise)

    return _mixed(tuned, amount)


def _room(rate: int, channels: int, amount: float) -> Effect:
    return _Fir(_echo(1.0, 0.75 * amount, _reverb(rate, channels, 0.4, 0.003, 5)), rate)


def _hall(rate: int, channels: int, amount: float) -> Effect:
    return _Fir(_echo(1.0, 0.85 * amount, _reverb(rate, channels, 2.2, 0.025, 6)), rate)


def _far(rate: int, channels: int, amount: float) -> Effect:
    cutoff = 7000 * (1800 / 7000) ** amount
    dull = _fir(rate, lambda freqs: _low_pass(freqs, cutoff, 2) * _high_pass(freqs, 120, 1))
    air = _Fir(dull * 10 ** (-13 * amount / 20), rate)
    space = _Fir(
        _echo(1 - 0.6 * amount, 0.8 * amount, _reverb(rate, channels, 0.7, 0.012, 8)), rate
    )
    return lambda block: space(air(block))


def _warm(rate: int, channels: int, amount: float) -> Effect:
    tone = _Fir(
        _fir(
            rate,
            lambda freqs: (
                _shelf(freqs, 260, 7 * amount, 0)
                * _shelf(freqs, 5500, 0, -5 * amount)
                * _high_pass(freqs, 30, 2)
            ),
        ),
        rate,
    )
    return lambda block: _saturated(tone(block), 1 + 2.5 * amount)


_EFFECT_MAKERS = {
    "phone": _phone,
    "radio": _radio,
    "room": _room,
    "hall": _hall,
    "far": _far,
    "warm": _warm,
}
_SAME_LOUDNESS = frozenset(("phone", "radio", "warm"))


def _faded(block: np.ndarray, first: int, total: int, fade_in: int, fade_out: int) -> np.ndarray:
    if first >= fade_in and first + len(block) <= total - fade_out:
        return block
    at = np.arange(first, first + len(block), dtype = np.float64)
    gain = np.ones(len(block))
    if fade_in:
        gain *= np.sin(math.pi / 2 * np.clip(at / fade_in, 0, 1)) ** 2
    if fade_out:
        gain *= np.sin(math.pi / 2 * np.clip((total - 1 - at) / fade_out, 0, 1)) ** 2
    return block * gain[:, None].astype(np.float32)


def _pcm16(block: np.ndarray) -> bytes:
    return np.clip(np.rint(block * 32768), -32768, 32767).astype("<i2").tobytes()


def trim_range(duration_s: float, start_s: Optional[float], end_s: Optional[float]) -> tuple:
    start = float(start_s or 0.0)
    end = duration_s if end_s is None else min(float(end_s), duration_s)
    if start >= duration_s:
        raise AudioInputError(400, f"The cut starts after the clip ends ({duration_s:.2f} s).")
    if end - start < min(0.01, duration_s):
        raise AudioInputError(400, "Keep at least a moment of the clip.")
    return start, end


def process(
    src: Path,
    dst: Path,
    spec: dict[str, Any],
    check: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """``check`` runs before each block and may raise to stop."""
    effect = spec.get("effect")
    amount = float(DEFAULT_AMOUNT if spec.get("amount") is None else spec["amount"])
    background = spec.get("background")
    level = spec.get("background_level")
    level = float(DEFAULT_BACKGROUND_LEVEL if level is None else level)
    effect = effect if amount > 0 else None
    background = background if level > 0 else None
    with contextlib.ExitStack() as stack:
        source = stack.enter_context(_samples(src, dst))
        rate, channels = source.rate, source.channels
        if not source.frames:
            raise AudioInputError(400, _UNREADABLE)
        length = source.frames / rate
        start, end = trim_range(length, spec.get("start_s"), spec.get("end_s"))
        first = min(source.frames - 1, round(start * rate))
        kept = max(1, min(source.frames, round(end * rate)) - first)
        step = _hop(rate) * _HOPS_PER_BLOCK

        ramp = round(_RAMP_SECONDS * rate)
        cuts = (ramp if first else 0, ramp if first + kept < source.frames else 0)

        def blocks(total: int) -> Iterator[tuple[int, int]]:
            for at in range(0, total, step):
                check()
                yield at, min(step, total - at)

        def voice(at: int, count: int) -> np.ndarray:
            return _faded(source.read(first + at, count), at, kept, *cuts)

        loudness = _Loudness()
        if effect or background:
            for at, count in blocks(kept):
                loudness.add(voice(at, count), rate)
        total, dry, gain, heard = kept, voice, 1.0, loudness.rms
        if effect:
            pre = _WORK_RMS / loudness.rms if loudness.rms else 1.0
            total = kept + int(TAIL_SECONDS.get(effect, 0.0) * rate)
            run = _EFFECT_MAKERS[effect](rate, channels, amount)
            spool = _Spool(stack.enter_context(_spool_file(dst)), rate, channels)
            after = _Loudness()
            for at, count in blocks(total):
                block = np.zeros((count, channels), dtype = np.float32)
                if at < kept:
                    part = voice(at, min(count, kept - at))
                    block[: len(part)] = part * pre
                block = run(block)
                after.add(block, rate)
                spool.write(block)
            gain = 1 / pre
            if effect in _SAME_LOUDNESS and loudness.rms and after.rms:
                gain = loudness.rms / after.rms
            dry, heard = spool.read, heard and after.rms * gain
        noise = _background(background, rate, channels) if background else None
        noise_gain = 0.5 * level * (heard or 0.05)
        fades = (
            min(total, round(float(spec.get("fade_in_s") or 0) * rate)),
            min(total, round(float(spec.get("fade_out_s") or 0) * rate)),
        )

        def mixed(at: int, count: int) -> np.ndarray:
            block = dry(at, count) * np.float32(gain)
            if noise is not None:
                behind = noise.at(at, len(block)) * np.float32(noise_gain)
                block = block + _faded(behind, at, total, ramp, ramp)
            return _faded(block, at, total, *fades)

        scale = 1.0
        if effect or background:
            peak = max(float(np.abs(mixed(at, count)).max()) for at, count in blocks(total))
            scale = min(1.0, _CEILING / peak) if peak else 1.0
        with wave.open(str(dst), "wb") as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(rate)
            for at, count in blocks(total):
                out.writeframesraw(_pcm16(mixed(at, count) * np.float32(scale)))
    return {
        "duration_s": round(total / rate, 3),
        "sample_rate": rate,
        "channels": channels,
        "kept": (start, end),
        # Saved lengths are rounded to 1 ms.
        "cut": start > 0 or length - end > 0.001,
    }


def shifted_lines(lines: Any, start_s: float, end_s: float) -> Any:
    if not isinstance(lines, list):
        return lines
    kept = []
    for line in lines:
        if not isinstance(line, dict):
            continue
        times = line.get("start_s"), line.get("end_s")
        if not all(isinstance(value, (int, float)) for value in times):
            continue
        begin, finish = max(times[0], start_s), min(times[1], end_s)
        if finish > begin:
            spoken = {"start_s": round(begin - start_s, 4), "end_s": round(finish - start_s, 4)}
            kept.append({**line, **spoken})
    return kept


class JoinPart(NamedTuple):
    path: Path
    gap_s: float
    voice: Optional[str] = None


def _levels(parts: list[JoinPart], near: Path) -> dict[Optional[str], float]:
    """A gain per voice: one model's own voices lie 12 dB apart."""
    heard: dict[str, _Loudness] = {}
    peaks: dict[str, float] = {}
    for path, voice in {(part.path, part.voice) for part in parts}:
        if voice is None:
            continue
        loudness = heard.setdefault(voice, _Loudness())
        with _samples(path, near) as source:
            step = _hop(source.rate) * _HOPS_PER_BLOCK
            for at in range(0, source.frames, step):
                block = source.read(at, step)
                loudness.add(block, source.rate)
                peaks[voice] = max(peaks.get(voice, 0.0), float(np.abs(block).max()))
    levels = {voice: loudness.rms for voice, loudness in heard.items() if loudness.rms}
    if len(levels) < 2:
        return {}
    together = math.exp(sum(map(math.log, levels.values())) / len(levels))
    return {
        voice: min(max(together / level, 0.5), 4.0, _CEILING / peaks[voice])
        for voice, level in levels.items()
    }


def _louder(data: bytes, gain: float) -> bytes:
    samples = np.rint(np.frombuffer(data, dtype = "<i2") * gain)
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def _shape(path: Path) -> tuple[int, int, bool]:
    reader = _open_wave(path)
    if reader is not None:
        with reader:
            return reader.getframerate(), reader.getnchannels(), True
    import av

    try:
        with _av_open(av, str(path)) as container:
            stream = container.streams.audio[0]
            return int(stream.rate), int(stream.channels), False
    except (av.error.FFmpegError, IndexError) as exc:
        raise AudioInputError(400, _UNREADABLE) from exc


def join(parts: list[JoinPart], dst: Path) -> tuple[dict[str, Any], list[tuple[float, float]]]:
    """Returns each part's times too."""
    shapes = {path: _shape(path) for path in {part.path for part in parts}}
    rate = min(MAX_RATE, max(shape[0] for shape in shapes.values()))
    channels = min(2, max(shape[1] for shape in shapes.values()))
    scratch = dst.with_name(f".{uuid.uuid4().hex}.join.tmp")
    levels = _levels(parts, dst)
    spans, frames = [], 0
    try:
        with wave.open(str(dst), "wb") as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(rate)
            for index, part in enumerate(parts):
                path = part.path
                own_rate, own_channels, plain = shapes[path]
                if (own_rate, plain) != (rate, True) or own_channels > channels:
                    transcode(
                        path,
                        scratch,
                        rate = rate,
                        mono = own_channels == 1,
                        stereo = own_channels > 1,
                        max_seconds = _WAV_MAX_BYTES / (2 * rate),
                        cut = True,
                    )
                    path = scratch
                gap = 0 if index == len(parts) - 1 else round(part.gap_s * rate)
                with wave.open(str(path), "rb") as reader:
                    count = reader.getnframes()
                    if (frames + count + gap) * channels * 2 > _WAV_MAX_BYTES:
                        raise AudioInputError(
                            400, "Together these lines are too long for one file. Join fewer."
                        )
                    # FFmpeg makes mono parts 3 dB quieter.
                    doubled = reader.getnchannels() < channels
                    gain = levels.get(part.voice, 1.0)
                    while data := reader.readframes(1 << 18):
                        if gain != 1.0:
                            data = _louder(data, gain)
                        if doubled:
                            data = np.repeat(np.frombuffer(data, dtype = "<i2"), 2).tobytes()
                        out.writeframesraw(data)
                spans.append((round(frames / rate, 4), round((frames + count) / rate, 4)))
                out.writeframesraw(bytes(gap * channels * 2))
                frames += count + gap
    finally:
        scratch.unlink(missing_ok = True)
    info = {"duration_s": round(frames / rate, 3), "sample_rate": rate, "channels": channels}
    return info, spans
