# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import av
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.inference.audio_gallery as gallery
import utils.upload_limits as limits
from auth.authentication import get_current_subject
from core.inference import audio_inputs
from utils.api_errors import install_api_error_handlers

INPUTS = "/api/inference/audio/inputs"


@pytest.fixture(autouse = True)
def _tmp_gallery(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "studio_root", lambda: tmp_path)


def encode(
    fmt: str,
    codec: str,
    rate: int,
    layout: str,
    seconds: float,
    freq: float = 440.0,
) -> bytes:
    channels = {"stereo": 2, "5.1": 6}.get(layout, 1)
    count = int(round(rate * seconds))
    tone = (0.3 * np.sin(2 * math.pi * freq * np.arange(count) / rate) * 32767).astype(np.int16)
    packed = np.repeat(tone, channels).reshape(1, -1)
    buf = io.BytesIO()
    with av.open(buf, mode = "w", format = fmt) as out:
        stream = out.add_stream(codec, rate = rate, layout = layout)
        step = rate // 50
        for start in range(0, count, step):
            chunk = packed[:, start * channels : min(count, start + step) * channels]
            arr = np.ascontiguousarray(chunk)
            frame = av.AudioFrame.from_ndarray(arr, format = "s16", layout = layout)
            frame.sample_rate, frame.pts = rate, start
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def wav_bytes(seconds = 1.0, rate = 16000) -> bytes:
    return encode("wav", "pcm_s16le", rate, "mono", seconds)


async def _chunks(parts, seen = None):
    for part in parts:
        if seen is not None:
            seen.append(len(part))
        yield part


def _save(data: bytes, name = "clip.wav") -> dict:
    return asyncio.run(audio_inputs.save_stream(_chunks([data]), name))[0]


def _clip(rate = 16000, audio_type = "snac") -> dict:
    meta = {"prompt": "p", "model": "m", "audio_type": audio_type, "sample_rate": rate}
    meta.update(duration_s = 1.0, created_at = "2026-10-02T00:00:00Z")
    return gallery.save(wav_bytes(rate = rate), meta)


def _frames(path) -> tuple[int, int, int]:
    with wave.open(str(path)) as w:
        return w.getframerate(), w.getnchannels(), w.getnframes()


def test_transcode_writes_the_wav_header_sizes_once_at_close(tmp_path, monkeypatch):
    src = tmp_path / "clip.wav"
    src.write_bytes(encode("wav", "pcm_s16le", 44100, "stereo", 1.5))
    patches = []
    real = wave.Wave_write._patchheader

    def patch(self):
        patches.append(self._datawritten)
        return real(self)

    monkeypatch.setattr(wave.Wave_write, "_patchheader", patch)
    dst = tmp_path / "out.wav"
    info = audio_inputs.transcode(src, dst)
    assert patches == [os.path.getsize(dst) - 44]
    assert _frames(dst) == (44100, 2, int(round(44100 * 1.5)))
    assert info == {"duration_s": 1.5, "sample_rate": 44100, "channels": 2}


@pytest.fixture
def client():
    from routes import inference

    app = FastAPI()
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    app.include_router(inference.router, prefix = "/api/inference")
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(inference.router, prefix = "/v1")
    yield TestClient(app)


def _upload(client, data: bytes, name: str):
    headers = {"Content-Type": "application/octet-stream"}
    return client.post(INPUTS, params = {"name": name}, content = data, headers = headers)


def _video_without_audio() -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode = "w", format = "matroska") as out:
        stream = out.add_stream("ffv1", rate = 1)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype = np.uint8), format = "rgb24")
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize(
    "fmt, codec, rate, layout, name, channels",
    [
        ("webm", "libopus", 48000, "stereo", "recording.webm", 2),
        ("mp3", "libmp3lame", 44100, "mono", "voice.mp3", 1),
        ("wav", "pcm_s16le", 16000, "mono", "voice.wav", 1),
        ("wav", "pcm_s16le", 24000, "5.1", "surround.wav", 2),
        ("flac", "flac", 96000, "stereo", "hires.flac", 2),
    ],
)
def test_an_upload_decodes_dedupes_and_deletes(client, fmt, codec, rate, layout, name, channels):
    data = encode(fmt, codec, rate, layout, 2.0)
    response = _upload(client, data, f"C:\\Users\\me\\{name}")
    assert response.status_code == 201, response.text
    record = response.json()
    assert set(record) == set("id name duration_s sample_rate channels url expires_at".split())
    got = (record["name"], record["sample_rate"], record["channels"], round(record["duration_s"]))
    rate = min(rate, audio_inputs.MAX_RATE)
    assert got == (name, rate, channels, 2)
    assert record["url"] == f"{INPUTS}/{record['id']}/file"
    served = client.get(record["url"])
    assert served.status_code == 200 and served.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(served.content)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (rate, channels, 2)
    assert (directory := audio_inputs.inputs_dir()) == gallery.gallery_dir() / "inputs"
    again = _upload(client, data, "other.wav")
    assert again.status_code == 200
    # A re-upload refreshes the expiry, which can cross a second boundary.
    reused = again.json()
    assert reused.pop("expires_at") >= record["expires_at"]
    assert reused == {k: v for k, v in record.items() if k != "expires_at"}
    assert len(list(directory.glob("*.json"))) == 1
    assert audio_inputs.prepare_reference({"input_id": record["id"]})[1].is_file()
    assert client.delete(f"{INPUTS}/{record['id']}").json() == {"removed": True}
    assert client.get(record["url"]).status_code == 404
    assert client.delete(f"{INPUTS}/{record['id']}").status_code == 404
    assert not list(directory.iterdir())


def test_an_upload_with_a_damaged_frame_keeps_the_audio_after_it(client):
    data = bytearray(encode("mp3", "libmp3lame", 44100, "mono", 20.0))
    middle = len(data) // 2
    data[middle : middle + 2048] = bytes(range(256)) * 8
    response = _upload(client, bytes(data), "damaged.mp3")
    assert response.status_code == 201, response.text
    assert response.json()["duration_s"] > 19


@pytest.mark.parametrize("rate, layout", [(48000, "mono"), (44100, "stereo")])
def test_an_mp3_that_changes_format_midstream_keeps_all_its_audio(client, rate, layout):
    data = encode("mp3", "libmp3lame", 44100, "mono", 2.0) + encode(
        "mp3", "libmp3lame", rate, layout, 2.0, freq = 880.0
    )
    response = _upload(client, data, "two-parts.mp3")
    assert response.status_code == 201, response.text
    assert response.json()["duration_s"] > 3.9
    with wave.open(io.BytesIO(client.get(response.json()["url"]).content)) as w:
        tail = np.frombuffer(w.readframes(w.getnframes()), dtype = np.int16)[-44100:]
    assert abs(np.fft.rfftfreq(len(tail), 1 / 44100)[np.abs(np.fft.rfft(tail)).argmax()] - 880) < 5


def test_an_oversize_body_is_refused_while_streaming():
    seen: list[int] = []
    with pytest.raises(audio_inputs.AudioInputError) as refused:
        body = _chunks([b"\x00" * 1024] * 100, seen)
        asyncio.run(audio_inputs.save_stream(body, "big.wav", max_bytes = 4096))
    assert (refused.value.status, refused.value.detail) == (413, "Audio is too large.")
    assert len(seen) == 5
    assert not list(audio_inputs.inputs_dir().iterdir())


def _two_tracks(default: int) -> bytes:
    buf = io.BytesIO()
    tracks = [(440, "mono", 1), (880, "stereo", 2)]
    with av.open(buf, mode = "w", format = "mp4") as out:
        streams = [out.add_stream("aac", rate = 16000, layout = layout) for _, layout, _ in tracks]
        for index, stream in enumerate(streams):
            stream.disposition = av.stream.Disposition.default.value if index == default else 0
        for stream, (freq, layout, seconds) in zip(streams, tracks):
            count = 16000 * seconds
            t = np.arange(count) / 16000
            tone = (0.3 * np.sin(2 * math.pi * freq * t) * 32767).astype(np.int16)
            channels = 2 if layout == "stereo" else 1
            packed = np.repeat(tone, channels).reshape(1, -1)
            for start in range(0, count, 1024):
                chunk = np.ascontiguousarray(
                    packed[:, start * channels : (start + 1024) * channels]
                )
                frame = av.AudioFrame.from_ndarray(chunk, format = "s16", layout = layout)
                frame.sample_rate, frame.pts = 16000, start
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode(None):
                out.mux(packet)
    return buf.getvalue()


def _pitch(samples, rate) -> int:
    window = np.asarray(samples[rate // 4 : rate * 3 // 4], dtype = np.float64)
    return round(np.fft.rfftfreq(len(window), 1 / rate)[np.abs(np.fft.rfft(window)).argmax()])


@pytest.mark.parametrize("default, freq, channels, seconds", [(0, 440, 1, 1), (1, 880, 2, 2)])
def test_every_audio_decode_takes_the_default_track(
    client, tmp_path, default, freq, channels, seconds
):
    from core.inference import stt_sidecar
    from routes.inference import _decode_audio_mono_with_av, _probe_audio_with_av

    data = _two_tracks(default)
    record = _upload(client, data, "film.mp4").json()
    assert (record["channels"], round(record["duration_s"])) == (channels, seconds)
    with wave.open(io.BytesIO(client.get(record["url"]).content)) as w:
        saved = np.frombuffer(w.readframes(w.getnframes()), np.int16)[:: w.getnchannels()]
        assert _pitch(saved, w.getframerate()) == freq
    assert _pitch(*_decode_audio_mono_with_av(data)) == freq
    assert _pitch(stt_sidecar._decode_audio_bounded(data), 16000) == freq
    (path := tmp_path / "film.mp4").write_bytes(data)
    probed_channels, probed_seconds, _ = _probe_audio_with_av(path)
    assert (probed_channels, round(probed_seconds)) == (channels, seconds)


@pytest.mark.parametrize(
    "patches, make, status, detail",
    [
        (
            {"audio_input_max_bytes": lambda: 2048},
            lambda: wav_bytes(2.0),
            413,
            "Audio is too large.",
        ),
        (
            {"transcribe_max_seconds": lambda: 1},
            lambda: wav_bytes(2.0),
            413,
            "Audio is longer than 0 minutes.",
        ),
        ({}, lambda: b"", 400, "Audio is empty."),
        ({}, lambda: b"not audio " * 120, 400, "This file is not audio Unsloth can read."),
        ({}, _video_without_audio, 400, "This file has no audio stream."),
    ],
)
def test_bad_or_over_cap_uploads_are_refused(client, monkeypatch, patches, make, status, detail):
    for attr, value in patches.items():
        monkeypatch.setattr(audio_inputs, attr, value)
        monkeypatch.setattr(limits, attr, value, raising = False)
    response = _upload(client, make(), "clip.mkv")
    assert response.status_code == status and response.json()["detail"] == detail
    assert not list(audio_inputs.inputs_dir().glob("*.wav"))


def test_the_body_middleware_passes_the_upload_through_at_its_own_cap(monkeypatch):
    import main

    monkeypatch.delenv(limits.AUDIO_INPUT_MAX_UPLOAD_MB_ENV, raising = False)
    assert limits.AUDIO_INPUT_MAX_BYTES == 200 * 1024 * 1024
    for path in (INPUTS, f"{INPUTS}/"):
        cap = main._get_upload_passthrough_request_max_bytes(path)
        assert cap == limits.audio_input_max_bytes()
    assert f"{INPUTS}/x/transcribe" not in main._BODY_UPLOAD_PASSTHROUGH_EXACT_PATHS


@pytest.fixture
def kib_limits(monkeypatch):
    """Upload limits in KiB rather than MiB, so a few seconds of WAV crosses them."""
    monkeypatch.delenv(limits.AUDIO_INPUT_MAX_UPLOAD_MB_ENV, raising = False)
    monkeypatch.setattr(limits, "_BYTES_PER_MB", 1024)
    monkeypatch.setattr(limits, "AUDIO_INPUT_MAX_BYTES", 200 * 1024)
    setting = {"mb": 300}
    monkeypatch.setattr(limits, "get_upload_limit_mb", lambda: setting["mb"])
    return setting


@pytest.mark.parametrize("setting, cap", [(300, 300 * 1024), (100, 200 * 1024)])
def test_the_audio_cap_follows_the_upload_setting_above_its_floor(client, kib_limits, setting, cap):
    import main

    kib_limits["mb"] = setting
    assert limits.audio_input_max_bytes() == cap
    assert main._get_upload_passthrough_request_max_bytes(INPUTS) == cap
    fits, over_floor = wav_bytes(6.0), wav_bytes(9.0)  # ~188 KiB and ~281 KiB
    assert len(fits) < 200 * 1024 < len(over_floor) < 300 * 1024
    assert _upload(client, fits, "a.wav").status_code == 201
    response = _upload(client, over_floor, "b.wav")
    assert response.status_code == (201 if setting == 300 else 413), response.text
    with pytest.raises(audio_inputs.AudioInputError) as refused:
        asyncio.run(audio_inputs.save_stream(_chunks([b"\x00" * (cap + 1)]), "d.wav"))
    assert (refused.value.status, refused.value.detail) == (413, "Audio is too large.")


@pytest.mark.parametrize(
    "env, cap",
    [("0", None), ("2", 2 * 1024), ("abc", 300 * 1024), ("-1", 300 * 1024), ("", 300 * 1024)],
)
def test_the_audio_cap_env_overrides_the_setting_exactly(kib_limits, monkeypatch, env, cap):
    import sys

    import main
    from routes.settings import _upload_limit_response

    monkeypatch.setenv(limits.AUDIO_INPUT_MAX_UPLOAD_MB_ENV, env)
    assert limits.audio_input_max_bytes() == cap
    passthrough = main._get_upload_passthrough_request_max_bytes(INPUTS)
    assert passthrough == (sys.maxsize if cap is None else cap)
    assert _upload_limit_response(300).audio_input_max_bytes == cap


def test_no_audio_cap_takes_any_size(client, kib_limits, monkeypatch):
    monkeypatch.setenv(limits.AUDIO_INPUT_MAX_UPLOAD_MB_ENV, "0")
    big = wav_bytes(20.0)
    assert len(big) > 300 * 1024
    assert _upload(client, big, "big.wav").status_code == 201


def test_the_upload_limit_settings_name_the_audio_cap(monkeypatch):
    from routes.settings import _upload_limit_response

    monkeypatch.delenv(limits.AUDIO_INPUT_MAX_UPLOAD_MB_ENV, raising = False)
    assert _upload_limit_response(1000).audio_input_max_bytes == 1000 * 1024 * 1024
    assert _upload_limit_response(100).audio_input_max_bytes == 200 * 1024 * 1024


@pytest.mark.parametrize(
    "env, seconds", [("90", 5400), ("10", 1800), ("abc", 14400), ("0", 14400), ("-5", 14400)]
)
def test_the_longest_upload_reads_its_env_in_minutes(monkeypatch, env, seconds):
    monkeypatch.setenv(audio_inputs.TRANSCRIBE_MAX_MINUTES_ENV, env)
    assert audio_inputs.transcribe_max_seconds() == seconds


@pytest.mark.parametrize(
    "seconds, words",
    [
        (14400, "4 hours"),
        (3600, "1 hour"),
        (5400, "90 minutes"),
        (1800, "30 minutes"),
        (1, "0 minutes"),
    ],
)
def test_lengths_read_in_hours_or_minutes(seconds, words):
    assert audio_inputs.length_words(seconds) == words


def test_an_upload_past_the_old_30_minutes_is_kept(client, monkeypatch):
    monkeypatch.delenv(audio_inputs.TRANSCRIBE_MAX_MINUTES_ENV, raising = False)
    monkeypatch.setattr(audio_inputs, "MAX_SECONDS", 1)
    response = _upload(client, wav_bytes(2.0), "long.wav")
    assert response.status_code == 201, response.text
    assert response.json()["duration_s"] == pytest.approx(2.0)


def test_an_upload_whose_wav_would_pass_the_store_cap_is_refused(client, monkeypatch):
    monkeypatch.setattr(audio_inputs, "BYTE_CAP", 20000)
    response = _upload(client, wav_bytes(1.0), "big.wav")
    assert response.status_code == 413
    assert response.json()["detail"].startswith("This audio is too long to keep: its WAV copy")
    assert not list(audio_inputs.inputs_dir().iterdir())
    monkeypatch.setattr(audio_inputs, "BYTE_CAP", 64000)
    assert _upload(client, wav_bytes(1.0), "fits.wav").status_code == 201


def test_the_store_cap_reads_in_gb():
    assert audio_inputs._size_words(audio_inputs.BYTE_CAP) == "2 GB"


def test_media_audio_keeps_the_30_minute_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_inputs, "MAX_SECONDS", 1)
    src = tmp_path / "clip.wav"
    src.write_bytes(wav_bytes(2.0))
    with pytest.raises(audio_inputs.AudioInputError) as refused:
        audio_inputs.save_from_media(src, "clip")
    assert refused.value.status == 413


def test_the_sweep_drops_the_oldest_past_the_byte_cap_then_all_past_the_ttl(client, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])
    ids = []
    for freq in (300.0, 500.0, 700.0):
        ids.append(_save(encode("wav", "pcm_s16le", 16000, "mono", 0.5, freq), "a.wav")["id"])
        clock[0] += 10
    one = (audio_inputs.inputs_dir() / f"{ids[0]}.wav").stat().st_size
    assert audio_inputs.sweep(byte_cap = int(one * 2.5)) == 1
    assert [audio_inputs.input_path(i) is not None for i in ids] == [False, True, True]
    assert audio_inputs.prepare_reference({"input_id": ids[1]})[1].is_file()
    clock[0] += audio_inputs.TTL_SECONDS + 1
    assert client.get(f"{INPUTS}/{ids[2]}/file").status_code == 404
    assert audio_inputs.sweep() == 2
    assert not list(audio_inputs.inputs_dir().iterdir())


def test_expired_inputs_are_swept_without_waiting_for_another_upload(monkeypatch, tmp_path):
    from auth import storage

    clock = [1_000_000.0]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])
    input_id = _save(wav_bytes(0.5), "a.wav")["id"]
    clock[0] += audio_inputs.TTL_SECONDS + 1
    other = {"account_id": "acct-b", "username": "bob", "role": "user"}
    monkeypatch.setattr(storage, "list_accounts", lambda: [other])
    monkeypatch.setattr(audio_inputs, "account_path", lambda rel: tmp_path / "acct-b" / rel)
    assert audio_inputs.sweep_all_accounts() == 1
    assert audio_inputs.input_path(input_id) is None
    assert not (tmp_path / "acct-b").exists()


def test_a_prepared_reference_is_24k_mono_cut_to_thirty_seconds_and_cached():
    record = _save(wav_bytes(seconds = 31.0, rate = 8000), "long.wav")
    source, path = audio_inputs.prepare_reference({"input_id": record["id"]})
    assert (source.kind, source.name) == ("input", "long.wav")
    assert _frames(path) == (24000, 1, 30 * 24000)
    assert path.parent == audio_inputs.inputs_dir() and path.name.startswith(record["id"])
    made = path.stat().st_ino
    assert audio_inputs.prepare_reference({"input_id": record["id"]})[1].stat().st_ino == made
    assert _frames(audio_inputs.prepared_path(source, 24000, max_seconds = 1.0))[2] == 24000


def test_preparing_a_clip_copy_sweeps_expired_copies_without_an_upload(tmp_path):
    directory = audio_inputs.inputs_dir()
    stale = directory / "c-old.24000.mono.m30.wav"
    stale.write_bytes(wav_bytes(0.2))
    old = time.time() - audio_inputs.TTL_SECONDS - 60
    os.utime(stale, (old, old))
    clip = tmp_path / "clip.wav"
    clip.write_bytes(wav_bytes(0.5))
    source = audio_inputs.Source(kind = "clip", id = "fresh", path = clip, name = "clip.wav")
    fresh = audio_inputs.prepared_path(source, 24000, max_seconds = 30.0)
    assert fresh.is_file() and not stale.exists()


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..", "x" * 129, "name.wav", ""])
def test_unsafe_ids_resolve_to_nothing(client, bad):
    assert audio_inputs.input_path(bad) is None
    assert audio_inputs.delete(bad) is False
    with pytest.raises(audio_inputs.AudioInputError) as refused:
        audio_inputs.resolve_source({"input_id": bad or None})
    assert refused.value.status in (400, 404)
    if bad:
        assert client.get(f"{INPUTS}/{quote(bad, safe = '')}/file").status_code == 404
        assert client.delete(f"{INPUTS}/{quote(bad, safe = '')}").status_code == 404


@pytest.mark.parametrize(
    "prompt, name",
    [
        ("", "Clip"),
        ("  a   short\n prompt ", "a short prompt"),
        ("x" * 60, "x" * 60),
        ("word " * 11 + "y" * 10, ("word " * 11 + "y" * 10)[:59].rstrip() + "\u2026"),
        ("ab " * 30, ("ab " * 30)[:59].rstrip() + "\u2026"),
    ],
)
def test_a_clip_source_name_is_its_prompt_cut_with_an_ellipsis(prompt, name):
    meta = {"prompt": prompt, "model": "m", "audio_type": "snac", "sample_rate": 16000}
    clip = gallery.save(
        wav_bytes(), meta | {"duration_s": 1.0, "created_at": "2026-10-02T00:00:00Z"}
    )
    source = audio_inputs.resolve_source({"clip_id": clip["id"]})
    assert source.name == name
    assert len(source.name) <= 60


def test_transcribe_sends_a_16k_mono_copy_and_saves_nothing(client, monkeypatch):
    from routes import inference

    calls, model = [], "audio-cpp/audio.cpp-gguf/Qwen3-ASR-0.6B-GGUF"

    async def fake_transcribe(
        raw,
        model,
        language,
        fast,
        engine,
        request,
        device,
        *,
        context_length = 0,
        temporary = False,
    ):
        with wave.open(io.BytesIO(raw)) as w:
            calls.append(
                (
                    w.getframerate(),
                    w.getnchannels(),
                    model,
                    language,
                    engine,
                    device,
                    context_length,
                    temporary,
                )
            )
        return {"text": " Okay, I'm Cemo. ", "language": "English"}

    monkeypatch.setattr(inference, "_transcribe_audio_result", fake_transcribe)
    record = _upload(client, encode("webm", "libopus", 48000, "stereo", 1.0), "r.webm").json()
    url = f"{INPUTS}/{record['id']}/transcribe"
    response = client.post(url, json = {"model": model, "device": "cpu", "context_length": 4096})
    assert response.json() == {"text": "Okay, I'm Cemo.", "language": "English", "model": model}
    assert calls == [(16000, 1, model, None, None, "cpu", 4096, False)]
    source, clip_q = f"{INPUTS}/source/transcribe", {"clip_id": _clip()["id"]}
    assert client.post(source, params = clip_q, json = {"model": "m"}).status_code == 200
    assert client.post(url, params = clip_q, json = {"model": "m"}).status_code == 400
    assert client.post(source, json = {"model": "m"}).status_code == 400
    assert client.post(url, json = {"model": "m", "path": "/etc/passwd"}).status_code == 422
    assert [r["id"] for r in gallery.list_audio()] == [clip_q["clip_id"]]


def test_a_convert_source_is_transcribed_past_the_clone_reference_cap(client, monkeypatch):
    from routes import inference

    seconds = []

    async def fake_transcribe(
        raw,
        *args,
        temporary = False,
        **kwargs,
    ):
        with wave.open(io.BytesIO(raw)) as w:
            seconds.append((round(w.getnframes() / w.getframerate()), temporary))
        return {"text": "words"}

    monkeypatch.setattr(inference, "_transcribe_audio_result", fake_transcribe)
    record = _upload(client, encode("wav", "pcm_s16le", 16000, "mono", 40.0), "long.wav").json()
    url = f"{INPUTS}/{record['id']}/transcribe"
    for purpose in ("reference", "convert", "edit"):
        response = client.post(url, json = {"model": "m", "purpose": purpose})
        assert response.status_code == 200, response.text
    assert client.post(url, json = {"model": "m", "purpose": "other"}).status_code == 422
    assert seconds == [(30, False), (40, False), (30, True)]


def test_the_byte_cap_counts_only_kept_inputs(client, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])
    small = _save(encode("wav", "pcm_s16le", 16000, "mono", 0.5, 300.0), "s.wav")["id"]
    clock[0] += 10
    big = _save(encode("wav", "pcm_s16le", 16000, "mono", 2.0, 500.0), "b.wav")["id"]
    clock[0] += 10
    new = _save(encode("wav", "pcm_s16le", 16000, "mono", 0.5, 700.0), "n.wav")["id"]
    size = lambda i: (audio_inputs.inputs_dir() / f"{i}.wav").stat().st_size
    cap = size(new) + size(small) + 10
    assert audio_inputs.sweep(byte_cap = cap) == 1
    assert [audio_inputs.input_path(i) is not None for i in (small, big, new)] == [
        True,
        False,
        True,
    ]


def test_an_upload_prepared_for_audio_cpp_is_mono_at_the_rate_and_leaves_no_copy():
    from routes.inference import _prepared_upload

    path = _prepared_upload(encode("mp3", "libmp3lame", 44100, "stereo", 1.0), 24000)
    assert path.parent == audio_inputs.inputs_dir()
    rate, channels, frames = _frames(path)
    assert (rate, channels) == (24000, 1) and abs(frames - 24000) < 2400
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_an_upload_too_long_for_audio_cpp_is_refused_not_cut(monkeypatch):
    from routes.inference import _prepared_upload

    monkeypatch.setattr(audio_inputs, "MAX_SECONDS", 0.5)
    with pytest.raises(audio_inputs.AudioInputError) as refused:
        _prepared_upload(wav_bytes(1.0), 16000)
    assert refused.value.status == 413
    assert list(audio_inputs.inputs_dir().iterdir()) == []


def test_the_sweep_reaps_a_prepared_upload_a_crash_left_behind():
    from routes.inference import _prepared_upload

    stale = _prepared_upload(wav_bytes(0.2), 16000)
    waiting = _prepared_upload(wav_bytes(0.2), 16000)
    for path, age in ((stale, audio_inputs.TTL_SECONDS + 60), (waiting, 2 * 60 * 60)):
        os.utime(path, (time.time() - age, time.time() - age))
    audio_inputs.sweep()
    assert not stale.exists() and waiting.exists()


def _sidecar_for(directory, input_id, touched):
    import json
    meta = {
        "name": "a.wav",
        "duration_s": 1,
        "sample_rate": 16000,
        "channels": 1,
        "sha256": input_id,
        "created_at": "x",
        "touched_at": touched,
    }
    (directory / f"{input_id}.json").write_text(json.dumps(meta), encoding = "utf-8")


def test_the_sweep_lists_prepared_copies_once_for_every_live_input(monkeypatch):
    directory = audio_inputs.inputs_dir()
    now = time.time()
    for i in range(6):
        input_id = f"{i:032x}"
        (directory / f"{input_id}.wav").write_bytes(b"w" * 10)
        (directory / f"{input_id}.24000.mono.wav").write_bytes(b"d" * 10)
        _sidecar_for(directory, input_id, now)
    globs = []
    real = audio_inputs._derived
    monkeypatch.setattr(audio_inputs, "_derived", lambda d, s: globs.append(s) or real(d, s))
    assert audio_inputs.sweep() == 0
    assert globs == []


def test_uploads_never_push_out_a_transcripts_recording(monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])

    def save(freq, kept = False):
        clock[0] += 10
        made = _save(encode("wav", "pcm_s16le", 16000, "mono", 0.5, freq))["id"]
        if kept:
            audio_inputs.hold(made, True)
        return made

    def here(*ids):
        return [audio_inputs.input_path(i) is not None for i in ids]

    first, second = save(300.0, kept = True), save(400.0, kept = True)
    one = (audio_inputs.inputs_dir() / f"{first}.wav").stat().st_size
    monkeypatch.setattr(audio_inputs, "BYTE_CAP", int(one * 2.5))
    source, target = save(500.0), save(600.0)
    assert here(first, second, source, target) == [True] * 4
    clock[0] += audio_inputs._IN_USE_SECONDS
    newest = save(700.0)
    assert here(first, second, source, target, newest) == [True, True, False, False, True]
    third = save(800.0, kept = True)
    audio_inputs.sweep()
    assert here(first, second, third) == [False, True, True]


@pytest.fixture
def transcribed(monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])

    def save(
        seconds,
        freq = 300.0,
        copy = True,
    ):
        clock[0] += 10
        recording = _save(encode("wav", "pcm_s16le", 48000, "stereo", seconds, freq))["id"]
        source = audio_inputs.resolve_source({"input_id": recording})
        working = audio_inputs.prepared_path(source, 16000) if copy else None
        if working:
            os.utime(working, (clock[0], clock[0]))
        clock[0] += 10
        audio_inputs.hold(recording, True)
        return source.path, working

    save.clock = clock
    return save


def _bytes(*paths):
    return sum(path.stat().st_size for path in paths)


def test_a_saved_recording_stays_when_only_a_working_copy_is_too_much(transcribed):
    first, first_copy = transcribed(0.5, 300.0)
    second, second_copy = transcribed(0.5, 400.0)
    memo, _ = transcribed(0.1, 500.0, copy = False)
    cap = _bytes(first, second, second_copy, memo)
    assert audio_inputs.sweep(byte_cap = cap) == 0
    assert first.exists() and second.exists() and memo.exists()
    assert not first_copy.exists() and second_copy.exists()
    source = audio_inputs.resolve_source({"input_id": first.stem})
    assert audio_inputs.prepared_path(source, 16000) == first_copy and first_copy.is_file()

    assert audio_inputs.sweep(byte_cap = _bytes(first, second, memo)) == 0
    assert first.exists() and second.exists() and not second_copy.exists()


def test_recordings_that_do_not_fit_by_themselves_still_lose_the_oldest(transcribed):
    first, first_copy = transcribed(0.5, 300.0)
    second, second_copy = transcribed(0.5, 400.0)
    assert audio_inputs.sweep(byte_cap = _bytes(first, second) - 1) == 1
    assert not first.exists() and not first_copy.exists()
    assert second.exists() and second_copy.exists(), "no copy is given up for nothing"


def test_making_room_never_costs_a_smaller_recording_that_fits(transcribed):
    small, _ = transcribed(0.25, 300.0, copy = False)
    big, _ = transcribed(1.0, 400.0)
    newest, _ = transcribed(0.5, 500.0, copy = False)
    assert audio_inputs.sweep(byte_cap = _bytes(newest, big)) == 1
    assert small.exists() and newest.exists() and not big.exists()


def test_a_working_copy_that_a_run_reads_is_not_taken(transcribed):
    first, first_copy = transcribed(0.5, 300.0)
    second, second_copy = transcribed(0.5, 400.0)
    clock = transcribed.clock
    clock[0] += 60
    os.utime(first_copy, (clock[0], clock[0]))
    clock[0] += 60
    cap = _bytes(first, second) + 1000
    assert audio_inputs.sweep(byte_cap = cap) == 0
    assert first.exists() and first_copy.exists() and second.exists()
    assert not second_copy.exists()
    clock[0] += audio_inputs._IN_USE_SECONDS + 60
    assert audio_inputs.sweep(byte_cap = cap) == 0
    assert first.exists() and not first_copy.exists() and second.exists()


def test_a_copy_that_a_run_reads_costs_no_other_recording(transcribed):
    first, _ = transcribed(0.5, 300.0, copy = False)
    second, copy = transcribed(0.5, 400.0)
    clock = transcribed.clock
    clock[0] += 60
    os.utime(copy, (clock[0], clock[0]))
    cap = _bytes(first, second)
    assert audio_inputs.sweep(byte_cap = cap) == 0
    assert first.exists() and second.exists() and copy.exists()
    clock[0] += audio_inputs._IN_USE_SECONDS + 60
    assert audio_inputs.sweep(byte_cap = cap) == 0
    assert first.exists() and second.exists() and not copy.exists()


def test_a_working_copy_that_windows_will_not_delete_costs_no_recording(transcribed, monkeypatch):
    first, first_copy = transcribed(0.5, 300.0)
    second, second_copy = transcribed(0.5, 400.0)
    real = Path.unlink

    def unlink(path, *args, **kwargs):
        if path == first_copy:
            raise PermissionError("The process cannot access the file")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert audio_inputs.sweep(byte_cap = _bytes(first, second, second_copy)) == 0
    assert first.exists() and first_copy.exists() and second.exists()
    assert not second_copy.exists()


@pytest.mark.parametrize("together", [False, True])
def test_the_first_of_two_runs_to_finish_leaves_the_copy_to_the_other(monkeypatch, together):
    recording = _save(encode("wav", "pcm_s16le", 48000, "stereo", 0.5))["id"]
    source = audio_inputs.resolve_source({"input_id": recording})
    real = audio_inputs.transcode
    inner = []

    def transcode(*args, **kwargs):
        if together and not inner:
            inner.append(True)
            audio_inputs.prepared_path(source, 16000)
        return real(*args, **kwargs)

    monkeypatch.setattr(audio_inputs, "transcode", transcode)
    copy = audio_inputs.prepared_path(source, 16000)
    if not together:
        assert audio_inputs.prepared_path(source, 16000) == copy
    clock = [time.time() + 10]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])
    audio_inputs.hold(recording, True)
    cap = _bytes(source.path)
    audio_inputs.sweep(byte_cap = cap)
    assert copy.exists()
    clock[0] += audio_inputs._IN_USE_SECONDS + 60
    audio_inputs.sweep(byte_cap = cap)
    assert not copy.exists() and source.path.exists()
    assert copy not in audio_inputs._SHARED | audio_inputs._MAKING


@pytest.mark.parametrize("kept", [False, True])
def test_the_same_file_uploaded_again_does_not_end_a_run(monkeypatch, kept):
    data = encode("wav", "pcm_s16le", 48000, "stereo", 0.5)
    clock = [time.time() - 30]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])
    recording = _save(data)["id"]
    if kept:
        audio_inputs.hold(recording, True)
    source = audio_inputs.resolve_source({"input_id": recording})
    copy = audio_inputs.prepared_path(source, 16000)
    clock[0] += 60
    assert _save(data)["id"] == recording
    if not kept:
        audio_inputs.prepared_path(source, 16000)
        audio_inputs.hold(recording, True)
    audio_inputs.sweep(byte_cap = _bytes(source.path))
    assert source.path.exists() and copy.exists()


def test_working_copies_go_before_an_upload_without_a_transcript(transcribed):
    clock = transcribed.clock
    uploads = []
    for freq in (600.0, 700.0):
        made = _save(encode("wav", "pcm_s16le", 16000, "mono", 0.5, freq))["id"]
        uploads.append(audio_inputs.input_path(made))
    recording, copy = transcribed(0.5)
    clock[0] += audio_inputs._IN_USE_SECONDS + 60
    assert audio_inputs.sweep(byte_cap = _bytes(recording, *uploads)) == 0
    assert recording.exists() and all(path.exists() for path in uploads)
    assert not copy.exists()


def test_the_short_voice_copy_of_a_recording_is_not_dropped_for_room(transcribed):
    recording, copy = transcribed(0.5)
    voice = recording.with_name(f"{recording.stem}.voice.wav")
    voice.write_bytes(b"v" * 100)
    old = transcribed.clock[0] - 60
    os.utime(voice, (old, old))
    audio_inputs.sweep(byte_cap = _bytes(recording))
    assert recording.exists() and voice.exists() and not copy.exists()


def test_a_clock_that_jumps_back_does_not_take_the_copy_of_a_run(transcribed):
    recording, copy = transcribed(0.5)
    clock = transcribed.clock
    clock[0] -= 2 * 60 * 60
    os.utime(copy, (clock[0] - 5, clock[0] - 5))
    audio_inputs.sweep(byte_cap = _bytes(recording))
    assert recording.exists() and copy.exists()


def test_a_copy_that_another_studio_just_deleted_is_made_again(transcribed, monkeypatch):
    recording, copy = transcribed(0.5)
    source = audio_inputs.resolve_source({"input_id": recording.stem})
    real = os.utime

    def utime(path, *args, **kwargs):
        if path == copy:
            monkeypatch.setattr(os, "utime", real)
            copy.unlink()
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "utime", utime)
    assert audio_inputs.prepared_path(source, 16000) == copy and copy.is_file()


def test_the_sweep_reads_each_working_copy_from_the_disk_once(monkeypatch):
    directory = audio_inputs.inputs_dir()
    now = time.time()
    for i in range(6):
        input_id = f"{i:032x}"
        (directory / f"{input_id}.wav").write_bytes(b"w" * 10)
        copy = directory / f"{input_id}.16000.mono.wav"
        copy.write_bytes(b"d" * 10)
        os.utime(copy, (now - 20, now - 20))
        _sidecar_for(directory, input_id, now - 10)
        audio_inputs.hold(input_id, True)
    reads = []
    real = audio_inputs._stat
    monkeypatch.setattr(audio_inputs, "_stat", lambda p: reads.append(p) or real(p))
    assert audio_inputs.sweep(byte_cap = 60) == 0
    assert len(reads) == len(set(reads)) == 6
    assert len(list(directory.glob("*.wav"))) == 6


def test_a_kept_recording_lets_go_of_its_working_copy_after_a_day(monkeypatch):
    clock = [time.time()]
    monkeypatch.setattr(audio_inputs, "_now", lambda: clock[0])
    recording = _save(encode("wav", "pcm_s16le", 44100, "mono", 0.5))["id"]
    audio_inputs.hold(recording, True)
    source = audio_inputs.resolve_source({"input_id": recording})
    copy = audio_inputs.prepared_path(source, 16000, max_seconds = 30.0)
    os.utime(copy, (clock[0] - audio_inputs.TTL_SECONDS,) * 2)
    os.utime(source.path, (clock[0] - 2 * audio_inputs.TTL_SECONDS,) * 2)
    assert audio_inputs.prepared_path(source, 16000, max_seconds = 30.0) == copy
    audio_inputs.sweep()
    assert copy.is_file()
    clock[0] += audio_inputs.TTL_SECONDS + 60
    audio_inputs.sweep()
    assert not copy.exists() and audio_inputs.input_path(recording) == source.path
    assert audio_inputs.prepared_path(source, 16000, max_seconds = 30.0).is_file()


def test_the_sweep_sizes_prepared_copies_like_the_per_input_glob(monkeypatch):
    directory = audio_inputs.inputs_dir()
    now = time.time()
    names = {
        "aaaa": ["aaaa.24000.mono.wav", "aaaa..wav", "aaaa.x.y.wav", "aaaa.1.wav.tmp"],
        "aaaab": ["aaaab.1.wav"],
        "bbbb": ["bbbb.16000.stereo.m30.wav"],
        "cc-dd_1": ["cc-dd_1.24000.mono.wav", "cc-dd_1x.1.wav"],
    }
    for age, (input_id, derived) in enumerate(names.items()):
        (directory / f"{input_id}.wav").write_bytes(b"w" * 100)
        for name in derived:
            (directory / name).write_bytes(b"d" * 1000)
        _sidecar_for(directory, input_id, now - age)
    (directory / "zz.notes.wav").write_bytes(b"q")
    index = audio_inputs._derived_index(directory)
    for input_id in names:
        assert sorted(audio_inputs._derived_from(index, directory, input_id)) == sorted(
            audio_inputs._derived(directory, input_id)
        )
    # aaaa = 100 + 3 * 1000 (the .tmp is not a WAV), aaaab = 1100, bbbb = 1100, cc-dd_1 = 1100.
    assert audio_inputs.sweep(byte_cap = 3100 + 1100 + 1100) == 1
    assert not (directory / "cc-dd_1.wav").exists()
    assert (directory / "cc-dd_1x.1.wav").exists()
    assert (directory / "bbbb.wav").exists()


@pytest.mark.parametrize(
    "fmt, codec, rate, layout, start_s, end_s",
    [
        ("mp4", "aac", 44100, "stereo", 0.25, 1.1),
        ("wav", "pcm_s16le", 96000, "mono", 0.0, None),
        ("flac", "flac", 16000, "5.1", 0.5, None),
    ],
)
def test_a_media_cut_is_decoded_once_and_stored_as_cut(
    tmp_path, monkeypatch, fmt, codec, rate, layout, start_s, end_s
):
    src = tmp_path / f"clip.{fmt}"
    src.write_bytes(encode(fmt, codec, rate, layout, 1.5))
    whole = tmp_path / "whole.wav"
    audio_inputs.transcode(src, whole)
    with wave.open(str(whole)) as r:
        out_rate, channels, total = r.getframerate(), r.getnchannels(), r.getnframes()
        first = int(start_s * out_rate)
        last = total if end_s is None else min(total, int(end_s * out_rate))
        r.setpos(first)
        expected = io.BytesIO()
        with wave.open(expected, "wb") as w:
            w.setparams(r.getparams())
            w.writeframes(r.readframes(last - first))

    calls = []
    real = audio_inputs.transcode
    monkeypatch.setattr(audio_inputs, "transcode", lambda *a, **k: calls.append(a) or real(*a, **k))
    record, created = audio_inputs.save_from_media(src, "clip", start_s, end_s)
    assert created and len(calls) == 1
    stored = audio_inputs.inputs_dir() / f"{record['id']}.wav"
    assert stored.read_bytes() == expected.getvalue()
    assert record["sample_rate"] == out_rate and record["channels"] == channels
    assert record["duration_s"] == round((last - first) / out_rate, 3)
    meta = json.loads((audio_inputs.inputs_dir() / f"{record['id']}.json").read_text())
    assert meta["sha256"] == hashlib.sha256(expected.getvalue()).hexdigest()
    assert meta["bytes"] == len(expected.getvalue())

    again, created = audio_inputs.save_from_media(src, "clip", start_s, end_s)
    assert not created and again["id"] == record["id"]
    leftovers = [p.name for p in audio_inputs.inputs_dir().iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_a_refused_pyav_is_named_and_not_called_missing(client, monkeypatch, tmp_path):
    from core.inference import audio_peaks, video_gallery
    from routes.inference import _decode_audio_mono

    class Refuse:
        def find_spec(
            self,
            name,
            path = None,
            target = None,
        ):
            if name == "av":
                raise ImportError(
                    "DLL load failed while importing _bundle: "
                    "An Application Control policy has blocked this file."
                )

    clip = tmp_path / "clip.wav"
    clip.write_bytes(wav_bytes())
    for name in [name for name in sys.modules if name.partition(".")[0] == "av"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "librosa", None)
    monkeypatch.setattr(sys, "meta_path", [Refuse(), *sys.meta_path])

    upload = _upload(client, clip.read_bytes(), "clip.wav")
    assert upload.status_code == 501, upload.text
    assert "Windows blocked a library" in upload.text
    with clip.open("rb") as handle:
        for call in (
            lambda: audio_peaks._decoded_peaks(handle),
            lambda: video_gallery.first_frame_webp(clip),
            lambda: video_gallery.frame_png(clip, "first"),
            lambda: video_gallery._transcode_gif(clip),
            lambda: _decode_audio_mono(b"\0" * 4000),
        ):
            with pytest.raises((RuntimeError, ValueError), match = "Windows blocked a library"):
                call()


def _video(
    bursts,
    picture_start = 0,
    seconds = 8,
    codec = "libopus",
    fmt = "webm",
) -> bytes:
    rate = 48000
    buf = io.BytesIO()
    with av.open(buf, mode = "w", format = fmt) as out:
        if seconds:
            video = out.add_stream("vp8" if fmt == "webm" else "mpeg4", rate = 1)
            video.width = video.height = 16
            video.pix_fmt = "yuv420p"
        sound = out.add_stream(codec, rate = rate, layout = "mono")
        for t in range(picture_start, picture_start + seconds):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), dtype = np.uint8), "rgb24")
            frame.pts = t
            for packet in video.encode(frame):
                out.mux(packet)
        for packet in video.encode(None) if seconds else ():
            out.mux(packet)
        size = 1024 if codec == "aac" else 960
        noise = np.random.default_rng(7).integers(-8000, 8000, (1, size), dtype = np.int16)
        for t in bursts:
            for i in range(10):
                frame = av.AudioFrame.from_ndarray(noise, format = "s16", layout = "mono")
                frame.sample_rate, frame.pts = rate, t * rate + i * size
                for packet in sound.encode(frame):
                    out.mux(packet)
        for packet in sound.encode(None):
            out.mux(packet)
    return buf.getvalue()


def _heard(wav) -> list[float]:
    with wave.open(wav if isinstance(wav, io.BytesIO) else str(wav)) as reader:
        rate = reader.getframerate()
        pcm = np.frombuffer(reader.readframes(reader.getnframes()), dtype = "<i2")
    pcm = pcm[:: reader.getnchannels()]
    loud = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 1500) / rate
    return [round(float(s), 1) for s in loud[np.diff(loud, prepend = -1.0) > 0.3]]


@pytest.mark.parametrize("codec, fmt", [("libopus", "webm"), ("aac", "mp4"), ("aac", "mpegts")])
def test_the_sound_of_a_video_keeps_the_clock_of_its_picture(client, codec, fmt):
    data = _video([4, 5, 7], picture_start = 3, codec = codec, fmt = fmt)
    record = _upload(client, data, f"talk.{fmt}").json()
    assert record["duration_s"] == pytest.approx(4.2, abs = 0.05)
    assert "gaps" not in record
    source = audio_inputs.resolve_source({"input_id": record["id"]})
    assert _heard(io.BytesIO(client.get(record["url"]).content)) == [1.0, 2.0, 4.0]
    assert _heard(audio_inputs.prepared_path(source, 16000)) == [1.0, 2.0, 4.0]


def test_a_voice_sample_from_a_video_has_no_added_silence(client, tmp_path):
    src = tmp_path / "talk.webm"
    src.write_bytes(_video([4, 5, 7]))
    joined, sample = tmp_path / "joined.wav", tmp_path / "sample.wav"
    audio_inputs._transcode(src, joined, keep_clock = False)
    assert _heard(joined) == [0.0]
    audio_inputs.transcode(
        joined, sample, rate = audio_inputs.REFERENCE_RATE, mono = True, max_seconds = 30.0, cut = True
    )
    record = _save(src.read_bytes(), "talk.webm")
    ref = {"input_id": record["id"]}
    source, path = audio_inputs.prepare_reference(ref)
    assert (source.id, source.name) == (record["id"], "talk.webm")
    assert path.read_bytes() == sample.read_bytes()
    voice = client.post("/v1/audio/voices", json = {"name": "Ann", "source": ref}).json()
    assert voice["duration_s"] == pytest.approx(0.6, abs = 0.01)
    kept = audio_inputs.resolve_source(ref)
    whole = audio_inputs.prepared_path(kept, audio_inputs.REFERENCE_RATE, 30.0)
    assert whole != path and _heard(whole) == [4.0, 5.0, 7.0]
    assert audio_inputs.delete(record["id"])
    assert not list(audio_inputs.inputs_dir().glob(f"{record['id']}*"))


@pytest.mark.parametrize(
    "start_s, end_s, clock, sample",
    [
        (0.0, None, [40.0, 45.0, 50.0], [0.0]),
        (42.0, None, [3.0, 8.0], [0.0]),
        (40.1, 47.0, [0.0, 4.9], [0.0]),
    ],
)
def test_a_voice_sample_from_a_gallery_clip_has_no_added_silence(
    tmp_path, start_s, end_s, clock, sample
):
    src = tmp_path / "clip.webm"
    src.write_bytes(_video([40, 45, 50], seconds = 52))
    record, _created = audio_inputs.save_from_media(src, "clip", start_s, end_s)
    source, path = audio_inputs.prepare_reference({"input_id": record["id"]})
    assert _heard(audio_inputs.resolve_source({"input_id": record["id"]}).path) == clock
    assert _heard(path) == sample


def test_the_gaps_kept_for_a_voice_sample_start_with_the_cut():
    second = 1000
    gaps = [[n * 20 * second, 5 * second] for n in range(1, 50)]
    info = {"sample_rate": second, "gaps": gaps}
    assert audio_inputs._voice_gaps(info) == gaps[:1]
    assert audio_inputs._voice_gaps(info, 500 * second)[0] == [0, 5 * second]
    assert len(audio_inputs._voice_gaps(info, 500 * second)) == 3
    assert audio_inputs._voice_gaps(info, 42 * second, 44 * second) == [[0, 2 * second]]


def test_sound_before_the_picture_and_plain_audio_stay_as_they_are(tmp_path):
    dst = tmp_path / "out.wav"
    for name, data in (
        ("early.webm", _video([0, 1], picture_start = 1)),
        ("late.webm", _video([2, 3], seconds = 0)),
    ):
        (tmp_path / name).write_bytes(data)
        info = audio_inputs.transcode(tmp_path / name, dst)
        assert _heard(dst) == ([0.0, 1.0] if name == "early.webm" else [0.0])
        assert info["duration_s"] == pytest.approx(1.2 if name == "early.webm" else 0.4, abs = 0.02)


def test_the_silence_of_a_video_never_costs_the_upload(tmp_path):
    src, dst = tmp_path / "talk.webm", tmp_path / "out.wav"
    src.write_bytes(_video([1, 5]))
    for limit in ({"max_seconds": 2.0}, {"max_bytes": 96_000}):
        info = audio_inputs.transcode(src, dst, **limit)
        assert info["duration_s"] == pytest.approx(0.4, abs = 0.02) and "gaps" not in info
    info = audio_inputs.transcode(src, dst, max_seconds = 5.1, cut = True)
    assert info["duration_s"] == 5.1 and _heard(dst) == [1.0, 5.0]
    for limit in ({"max_seconds": 0.3}, {"max_bytes": 20_000}):
        with pytest.raises(audio_inputs.AudioInputError) as error:
            audio_inputs.transcode(src, dst, **limit)
        assert error.value.status == 413
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_a_broken_time_stamp_adds_no_hours_of_silence(tmp_path):
    src, dst = tmp_path / "talk.mp4", tmp_path / "out.wav"
    src.write_bytes(_video([1, 3 * 3600], codec = "aac", fmt = "mp4"))
    info = audio_inputs.transcode(src, dst, max_seconds = 4 * 3600)
    assert info["duration_s"] < 2 and _heard(dst)[0] == 1.0


def test_an_upload_from_before_the_clock_was_kept_is_read_again(tmp_path):
    data = _video([2])
    (tmp_path / "talk.webm").write_bytes(data)
    old = _save(data, "talk.webm")
    sidecar = audio_inputs.inputs_dir() / f"{old['id']}.json"
    audio_inputs._transcode(tmp_path / "talk.webm", sidecar.with_suffix(".wav"), keep_clock = False)
    meta = json.loads(sidecar.read_text())
    del meta["gaps"]
    sidecar.write_text(json.dumps(meta))
    new = _save(data, "talk.webm")
    assert new["id"] != old["id"]
    assert _save(data, "talk.webm")["id"] == new["id"]
    assert audio_inputs.input_path(old["id"]) is not None


def _forget_clock(input_id: str) -> Path:
    """The record as v0.1.945-beta wrote it, kept by a saved transcript."""
    audio_inputs.hold(input_id, True)
    sidecar = audio_inputs.inputs_dir() / f"{input_id}.json"
    meta = json.loads(sidecar.read_text())
    del meta["gaps"]
    sidecar.write_text(json.dumps(meta))
    return sidecar


def _stored() -> list[str]:
    return sorted(p.name for p in audio_inputs.inputs_dir().iterdir())


@pytest.mark.parametrize(
    "make, name",
    [
        (wav_bytes, "talk.wav"),
        (lambda: encode("mp3", "libmp3lame", 44100, "stereo", 1.0), "talk.mp3"),
        (lambda: _video([0]), "talk.webm"),
    ],
)
def test_the_recording_of_an_older_transcript_is_used_again_after_an_update(make, name):
    data = make()
    old = _save(data, name)["id"]
    sidecar = _forget_clock(old)
    before = _stored()
    sound = (audio_inputs.inputs_dir() / f"{old}.wav").read_bytes()
    assert _save(data, name)["id"] == old
    assert _stored() == before
    # Two copies would pass the cap, and the sweep would drop the older one.
    audio_inputs.sweep(byte_cap = len(sound) * 3 // 2)
    assert audio_inputs.input_path(old).read_bytes() == sound
    meta = json.loads(sidecar.read_text())
    assert meta["gaps"] == [] and meta["kept"] is True


@pytest.mark.parametrize("damage", ["missing", "shorter", "other_bytes", "expired"])
def test_an_older_recording_that_is_not_the_same_sound_is_not_used(monkeypatch, damage):
    data = wav_bytes()
    old = _save(data)["id"]
    sidecar = _forget_clock(old)
    wav = audio_inputs.inputs_dir() / f"{old}.wav"
    good = wav.read_bytes()
    if damage == "missing":
        wav.unlink()
    elif damage == "expired":
        audio_inputs.hold(old, False)
        later = time.time() + audio_inputs.TTL_SECONDS + 1
        monkeypatch.setattr(audio_inputs, "_now", lambda: later)
        monkeypatch.setattr(audio_inputs, "sweep", lambda **_: 0)
    else:
        wav.write_bytes(good[:-100] if damage == "shorter" else good[:-100] + b"\1" * 100)
    before, record = (wav.read_bytes() if wav.is_file() else None), sidecar.read_bytes()
    new = _save(data)["id"]
    assert new != old and audio_inputs.input_path(new).read_bytes() == good
    assert (wav.read_bytes() if wav.is_file() else None) == before
    assert sidecar.read_bytes() == record


def test_two_uploads_at_once_use_the_older_recording(monkeypatch):
    data = wav_bytes()
    old = _save(data)["id"]
    _forget_clock(old)
    before = _stored()
    both, transcode = threading.Barrier(2, timeout = 30), audio_inputs.transcode

    def together(*args, **kwargs):
        info = transcode(*args, **kwargs)
        both.wait()
        return info

    monkeypatch.setattr(audio_inputs, "transcode", together)
    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(lambda _: _save(data)["id"], range(2)))
    assert ids == [old, old] and _stored() == before


def test_an_older_recording_deleted_during_the_upload_leaves_the_new_one(monkeypatch):
    data = wav_bytes()
    old = _save(data)["id"]
    _forget_clock(old)
    compare = audio_inputs.filecmp.cmp

    def deleted_meanwhile(*args, **kwargs):
        same = compare(*args, **kwargs)
        audio_inputs._remove(audio_inputs.inputs_dir(), old)
        return same

    monkeypatch.setattr(audio_inputs.filecmp, "cmp", deleted_meanwhile)
    new = _save(data)["id"]
    assert new != old and audio_inputs.input_path(old) is None
    assert _stored() == sorted([f"{new}.json", f"{new}.wav"])


def test_a_record_that_cannot_be_written_does_not_fail_the_upload(monkeypatch):
    data = wav_bytes()
    old = _save(data)["id"]
    _forget_clock(old)
    before = _stored()

    def locked(*_):
        raise PermissionError(5, "Access is denied")

    with monkeypatch.context() as patch:
        patch.setattr(audio_inputs, "_write_json", locked)
        assert _save(data)["id"] == old
    assert _stored() == before
    assert _save(data)["id"] == old and _stored() == before
