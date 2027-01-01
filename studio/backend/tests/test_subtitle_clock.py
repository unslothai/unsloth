# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Subtitles stand where the words are spoken: a sound track that starts late, and a short word after a long silence."""

import io
import wave
from types import SimpleNamespace

import av
import numpy as np
import pytest

from core.inference import audio_inputs, stt_audiocpp_sidecar as stt, stt_ggml_sidecar as whisper


def late_microphone():
    # A screen recording. Pictures from 0 s. First microphone packet at 12 s.
    data = io.BytesIO()
    with av.open(data, "w", format = "webm") as mux:
        video = mux.add_stream("vp8", rate = 1)
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        mic = mux.add_stream("libopus", rate = 48000, layout = "mono")
        for t in range(15):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), "rgb24")
            frame.pts = t
            mux.mux(video.encode(frame))
        mux.mux(video.encode(None))
        samples = np.random.default_rng(23).integers(-12000, 12001, (1, 960), dtype = np.int16)
        for i in range(100):
            frame = av.AudioFrame.from_ndarray(samples, format = "s16", layout = "mono")
            frame.sample_rate = 48000
            frame.pts = 12 * 48000 + i * 960
            mux.mux(mic.encode(frame))
        mux.mux(mic.encode(None))
    return data.getvalue()


def test_translate_and_audio_keep_the_same_video_clock(monkeypatch, tmp_path):
    raw = late_microphone()
    video, wav = tmp_path / "demo.webm", tmp_path / "audio.wav"
    video.write_bytes(raw)
    # Audio upload keeps the original sample rate. The /source route prepares mono.
    audio_inputs.transcode(video, wav)
    monkeypatch.setattr(audio_inputs, "inputs_dir", lambda: tmp_path)
    source = audio_inputs.Source("input", "audio", wav, video.name)
    wav = audio_inputs.prepared_path(source, 16000)

    # Use a deterministic recognizer: one phrase beginning at the first sound.
    def recognize(blob, *args, **kwargs):
        with wave.open(io.BytesIO(blob)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype = "<i2")
            begin = int(np.flatnonzero(np.abs(pcm) > 500)[0]) / w.getframerate()
        return {"text": "Hello", "segments": [{"start": begin, "end": begin + 1, "text": "Hello"}]}

    side = whisper.GgmlSttSidecar()
    monkeypatch.setattr(whisper, "ensure_engine_available", lambda: None)
    for method in (
        "_raise_if_update_in_progress",
        "_ensure_model_downloaded",
        "load",
        "_schedule_idle_unload_locked",
    ):
        monkeypatch.setattr(side, method, lambda *a, **kw: None)
    monkeypatch.setattr(side, "_post_inference", recognize)
    page = side.transcribe(wav.read_bytes(), model = "small", timestamps = True)
    translate = side.transcribe(raw, model = "small", fast = True, timestamps = True)
    start = page["segments"][0]["start"]
    assert start == pytest.approx(12, abs = 0.04)
    assert translate["segments"][0]["start"] == pytest.approx(start, abs = 0.04)


def test_short_reply_after_mute_has_its_own_caption(tmp_path, monkeypatch):
    path = tmp_path / "countdown.wav"
    rate = 16000
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(b"\x01\x02" * rate + bytes(20 * rate * 2) + b"\x01\x02" * 5120)

    model = f"{stt.AUDIO_CPP_REPO}/Parakeet-TDT-0.6B-v3-GGUF"
    entry = SimpleNamespace(id = model, family = "parakeet_tdt", request_keys = None)
    side = stt.AudioCppSttSidecar()
    monkeypatch.setattr(stt, "resolve_audio_cpp_stt_model", lambda _: entry)
    monkeypatch.setattr(stt, "_stt_tmp_dir", lambda: tmp_path)
    monkeypatch.setattr(stt, "ensure_engine_available", lambda: None)
    monkeypatch.setattr(stt.audio_cpp_files, "is_downloaded", lambda _: True)
    for name in ("_raise_if_update_in_progress", "load", "_schedule_idle_unload_locked"):
        monkeypatch.setattr(side, name, lambda *a, **kw: None)

    def parakeet(short, *args, **kwargs):
        # Parakeet can time a word through the start of the next word.
        with wave.open(str(short)) as w:
            end = w.getnframes()
        assert end == 2 * rate + 5120
        return {
            "text": "Ready go!",
            "words": [
                {"word": "Ready", "start_sample": 0, "end_sample": 2 * rate},
                {"word": "go", "start_sample": 2 * rate, "end_sample": end},
            ],
        }

    monkeypatch.setattr(side, "_post_details", parakeet)
    result = side.transcribe_path(path, model, None)
    assert result["duration"] == 21.32
    assert result["words"][-1]["start"] == 21.0
    assert [(s["start"], s["end"], s["text"]) for s in result["segments"]] == [
        (0.0, 1.0, "Ready"),
        (21.0, 21.32, "go!"),
    ]
