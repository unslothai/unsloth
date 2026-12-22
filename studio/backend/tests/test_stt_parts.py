# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Long recordings are split in a pause, and the parts hold every sample once."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from core.inference.stt_parts import wav_parts

RATE = 16000


def _wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.astype("<i2").tobytes())
    return path


def _samples(raw):
    with wave.open(io.BytesIO(raw)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, RATE)
        return np.frombuffer(w.readframes(w.getnframes()), dtype = "<i2")


def _noise(seconds):
    return np.random.default_rng(3407).integers(-9000, 9000, int(seconds * RATE))


def test_parts_cut_in_the_pause_and_keep_every_sample(tmp_path):
    audio = _noise(23)
    audio[int(8.5 * RATE) : int(9.0 * RATE)] = 0
    parts = list(wav_parts(_wav(tmp_path / "a.wav", audio), 10))
    assert 8.5 <= parts[0][1] <= 9.0
    assert [p[0] for p in parts[1:]] == [p[1] for p in parts[:-1]]
    assert np.array_equal(np.concatenate([_samples(p[2]) for p in parts]), audio)


@pytest.mark.parametrize("seconds, count", [(4.0, 1), (10.0, 1), (10.5, 1), (20.001, 2)])
def test_a_short_tail_joins_the_last_part(tmp_path, seconds, count):
    parts = list(wav_parts(_wav(tmp_path / "a.wav", _noise(seconds)), 10))
    assert len(parts) == count and parts[-1][1] == pytest.approx(seconds, abs = 0.001)
