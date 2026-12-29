# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 "From references" with sound, in an install without PyTorch."""

from __future__ import annotations

import base64
import io
import sys
import wave

import pytest

pytest.importorskip("av")

import numpy as np
from test_video_sd_cpp_native import _no_torch, _png, _wait, engine  # noqa: F401

from core.inference import (
    diffusion_detailer,
    diffusion_segment,
    video as v,
    video_minimax_h3 as h3,
    video_sd_cpp as native,
)
from core.inference.video_families import detect_video_family

H3_REFERENCES = ("unsloth/MiniMax-H3-GGUF", "minimax_h3_ref2va_pruned-Q4_K.gguf")
UNREADABLE = "could not be read. The file is damaged or not a supported format."


@pytest.fixture(autouse = True)
def _torch_cannot_be_imported(monkeypatch, _no_torch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "torch", None)


def _url(blob: bytes, kind: str) -> str:
    return f"data:{kind};base64,{base64.b64encode(blob).decode()}"


def _voice(rate = 48000, channels = 1) -> str:
    """Two seconds, silent but for one loud sample at half a second."""
    raw = np.zeros((2 * rate, channels), "<i2")
    raw[rate // 2] = 16000
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", ""))
        wav.writeframes(raw.tobytes())
    return _url(out.getvalue(), "audio/wav")


def _clip(sound = True) -> bytes:
    import av

    out = io.BytesIO()
    with av.open(out, "w", format = "mp4") as box:
        picture = box.add_stream("mpeg4", rate = 24)
        picture.width, picture.height, picture.pix_fmt = 128, 96, "yuv420p"
        track = box.add_stream("aac", rate = 48000, layout = "stereo") if sound else None
        for i in range(60):
            frame = av.VideoFrame.from_ndarray(np.full((96, 128, 3), i, np.uint8), format = "rgb24")
            frame.pts = i
            box.mux(picture.encode(frame))
            if track is not None:
                tone = np.sin(np.arange(i * 2000, (i + 1) * 2000) * 0.05, dtype = np.float32) * 0.5
                part = av.AudioFrame.from_ndarray(np.stack([tone, tone]), "fltp", "stereo")
                part.sample_rate, part.pts = 48000, i * 2000
                box.mux(track.encode(part))
        box.mux(picture.encode(None))
        if track is not None:
            box.mux(track.encode(None))
    return out.getvalue()


JUNK = _url(b"not a sound at all" * 50, "audio/wav")


def _references(**inputs):
    fields = dict.fromkeys(("reference_images", "reference_videos", "reference_audios"))
    return v.VideoBackend._resolve_references(
        detect_video_family(H3_REFERENCES[0]),
        h3.H3_TASK_REFERENCES,
        "sd_cpp",
        *{**fields, **inputs}.values(),
        None,
        864,
        480,
    )


@pytest.mark.parametrize("rate, channels", [(32000, 2), (44100, 1), (48000, 2), (44101, 1)])
def test_a_voice_reaches_the_engine_as_its_wav(tmp_path, rate, channels):
    found = _references(reference_images = [_png()], reference_audios = [_voice(rate, channels)])
    h3.write_h3_reference_wav(tmp_path / "voice.wav", *found.audios[0])
    with wave.open(str(tmp_path / "voice.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (32000, 2, 64000)
        left, right = np.frombuffer(wav.readframes(64000), "<i2").reshape(-1, 2).T
    assert np.argmax(np.abs(left)) == 16000 and np.array_equal(left, right)


def test_a_video_brings_its_own_sound_or_the_one_that_replaces_it():
    clip = _url(_clip(), "video/mp4")
    found = _references(reference_videos = [{"video": clip}, {"video": clip, "audio": _voice()}])
    (own, replaced) = (waveform for _frames, waveform, _rate in found.videos)
    assert own.shape == (80000, 2) and np.abs(own).max() > 0.3
    assert replaced.shape == (64000, 2) and np.argmax(np.abs(replaced[:, 0])) == 16000


@pytest.mark.parametrize(
    "inputs, what",
    [
        ({"reference_images": [_png()], "reference_audios": [JUNK]}, "sound"),
        ({"reference_videos": [{"video": _url(_clip(), "video/mp4"), "audio": JUNK}]}, "sound"),
        ({"reference_videos": [{"video": JUNK}]}, "video"),
        ({"reference_videos": [{"video": _url(_clip()[:3000], "video/mp4")}]}, "video"),
    ],
    ids = ["voice", "replacement", "video", "cut-off video"],
)
def test_an_unreadable_file_is_named_in_plain_words(inputs, what):
    with pytest.raises(ValueError) as refusal:
        _references(**inputs)
    assert str(refusal.value) == f"That reference {what} {UNREADABLE}"


def test_out_of_memory_is_not_blamed_on_the_file():
    from av.error import FFmpegError, MemoryError as AvMemoryError

    with pytest.raises(MemoryError), h3._named_when_unreadable("sound"):
        raise AvMemoryError(12, "Cannot allocate memory")
    with pytest.raises(ValueError, match = "could not be read") as refusal:
        with h3._named_when_unreadable("sound"):
            raise FFmpegError(5, "Input/output error")
    assert isinstance(refusal.value.__cause__, FFmpegError)


def test_the_page_renders_with_sound_and_refuses_what_it_cannot_read(engine, monkeypatch):  # noqa: F811
    from core.inference import sd_cpp_backend
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import video as routes

    monkeypatch.setattr(native, "host_device", lambda: "cpu")
    monkeypatch.setattr(v, "get_video_backend", lambda: engine.backend)
    monkeypatch.setattr(sd_cpp_backend, "ensure_h3_sd_cpp_binary", lambda **_: str(engine.cli))
    monkeypatch.setattr(sd_cpp_backend, "sd_cpp_binary_vets_for_h3", lambda *_a, **_k: True)
    assert engine.load(H3_REFERENCES)["supports_references"]
    app = FastAPI()
    app.include_router(routes.router, prefix = "/api/inference")
    app.dependency_overrides[routes.get_current_subject] = lambda: "owner"
    app.dependency_overrides[routes.authenticated_via_api_key] = lambda: False
    clip = _url(_clip(), "video/mp4")
    with TestClient(app, raise_server_exceptions = False) as client:

        def generate(**inputs):
            body = dict(prompt = "Two people talk", steps = 2, seed = 5, **inputs)
            return client.post("/api/inference/video/generate", json = body)

        for inputs, flag in (
            (dict(reference_videos = [dict(video = clip)]), "--ref-video-audio"),
            (dict(reference_videos = [dict(video = clip, audio = _voice())]), "--ref-video-audio"),
            (dict(reference_images = [_png()], reference_audios = [_voice()]), "--ref-audio"),
        ):
            answer = generate(**inputs)
            assert answer.status_code == 200, answer.text
            progress = engine.backend.generate_progress
            _wait(lambda: progress().get("phase") in ("completed", "failed"))
            assert progress()["phase"] == "completed", progress()
            assert flag in engine.argv()[-1]
        answer = generate(reference_images = [_png()], reference_audios = [JUNK])
    assert (answer.status_code, answer.json()["detail"]) == (
        400,
        f"That reference sound {UNREADABLE}",
    )


def test_finding_a_face_or_an_object_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(diffusion_segment, "torch_absent", lambda: True)
    with pytest.raises(diffusion_segment.SegmenterUnavailableError, match = "needs PyTorch, which"):
        diffusion_segment.segment_image(_png(), "cat")
    with pytest.raises(ValueError, match = "The Detailer needs PyTorch, which this install"):
        diffusion_detailer.check_available({"loaded": True, "workflows": ["inpaint"]})
