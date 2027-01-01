# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from core.inference import stt_ggml_sidecar, stt_sidecar

BACKEND = Path(__file__).resolve().parents[1]
SAMPLES = [0, 1, -1, 12345, -32768, 32767] * 400


def _wav(
    channels = 1,
    width = 2,
    rate = 16000,
    frames = None,
) -> bytes:
    data = b"".join(s.to_bytes(2, "little", signed = True) for s in SAMPLES)
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        clip.writeframes(data if frames is None else frames)
    return out.getvalue()


def test_the_samples_of_the_apps_own_recording_are_kept_exactly():
    pcm = stt_sidecar.plain_wav(_wav())
    assert pcm.tolist() == SAMPLES
    with wave.open(io.BytesIO(stt_ggml_sidecar._pcm_to_wav_bytes(pcm))) as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 16000)
        assert clip.readframes(clip.getnframes()) == bytes(pcm)


def test_pyav_reads_the_same_samples():
    pytest.importorskip("av")
    decoded = stt_sidecar._decode_audio_bounded(_wav())
    assert [round(float(s) * 32768) for s in decoded] == SAMPLES


@pytest.mark.parametrize(
    "audio",
    [
        b"",
        b"\x1aE\xdf\xa3webm",
        _wav()[:44],
        _wav()[:30],
        _wav(channels = 2),
        _wav(width = 1),
        _wav(rate = 48000),
        _wav(frames = b""),
        _wav().replace(b"fmt \x10\x00", b"fmt \x10\xc8"),
        _wav().replace(b"WAVEfmt \x10\x00\x00\x00\x01\x00", b"WAVEfmt \x10\x00\x00\x00\x03\x00"),
    ],
)
def test_everything_else_goes_to_pyav(audio):
    assert not stt_sidecar.plain_wav(audio)


def test_a_recording_over_the_limit_goes_to_pyav_which_refuses_it(monkeypatch):
    monkeypatch.setattr(stt_sidecar, "_MAX_AUDIO_SECONDS", 0.1)
    assert stt_sidecar.plain_wav(_wav()) is None


def test_dictation_of_a_wav_loads_no_pyav_and_no_numpy():
    code = """
import io, sys, wave
from core.inference import stt_ggml_sidecar as ggml
out = io.BytesIO()
with wave.open(out, "wb") as clip:
    clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    clip.writeframes(b"\\1\\0" * 16000)
sidecar = ggml.GgmlSttSidecar()
ggml.ensure_engine_available = lambda: "whisper-server"
sidecar._ensure_model_downloaded = lambda model: None
sidecar.load = lambda *args, **kwargs: None
sidecar._post_inference = lambda wav, *args, **kwargs: {"text": str(len(wav))}
result = sidecar.transcribe(out.getvalue(), language = "en")
assert (result["text"], result["duration"]) == ("32044", 1.0), result
assert not {"av", "numpy"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], cwd = BACKEND, check = True)
