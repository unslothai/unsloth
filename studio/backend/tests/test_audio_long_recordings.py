# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import io
import sqlite3
import struct
import threading
import types
import wave
from contextlib import closing

import numpy as np
import pytest
from anyio import CapacityLimiter
from fastapi import HTTPException

from auth import policy, storage as auth_storage
from core.inference import audio_gallery, audio_inputs, audio_voices
from core.inference.audio_inputs import AudioInputError
from routes import inference
from utils.account_context import run_as

from .test_account_media_isolation import ALICE, BOB, isolated  # noqa: F401
from .test_audio_inputs import encode
from .test_media_signed_links import _app

ROOT = "/api/inference/audio/inputs"


def _pcm(samples: np.ndarray, rate: int = 8000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((samples.shape[1], 2, rate, 0, "NONE", ""))
        writer.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


def _wav(seconds: float = 1.0) -> bytes:
    count = int(8000 * seconds)
    return _pcm((np.sin(np.arange(count) / 9) * np.linspace(100, 20000, count)).reshape(-1, 1))


def _save_input(data: bytes) -> str:
    directory = audio_inputs.inputs_dir()
    upload = directory / ".test.upload.tmp"
    upload.write_bytes(data)
    try:
        sha = hashlib.sha256(data).hexdigest()
        return audio_inputs._finish_upload(directory, upload, sha, "a.wav", len(data))[0]["id"]
    finally:
        upload.unlink(missing_ok = True)


def _signed(input_id: str, account = ALICE) -> str:
    with _app(account) as client:
        response = client.get(f"{ROOT}/{input_id}/signed-url")
    assert response.status_code == 200, response.text
    return response.json()["url"]


def _page_peaks(samples: np.ndarray, bars: int = 240) -> list[float]:
    values = np.abs(samples.astype(np.float64)) / 32768
    length = len(values)
    if not length:
        return [0.0] * bars
    peaks = []
    for bar in range(bars):
        start = bar * length // bars
        end = max(start + 1, (bar + 1) * length // bars)
        peaks.append(float(values[start:end].max()))
    loudest = max(peaks)
    return [0.0] * bars if loudest < 0.001 else [peak / loudest for peak in peaks]


def _peaks_of(data: bytes, tmp_path) -> list[float]:
    return _outline_of(data, tmp_path)[0]


def _outline_of(data: bytes, tmp_path) -> tuple[list[float], float]:
    from core.inference import audio_peaks

    path = tmp_path / f"{hashlib.sha256(data).hexdigest()}.bin"
    path.write_bytes(data)
    with open(path, "rb") as handle:
        return audio_peaks.file_outline(handle)


@pytest.mark.parametrize("frames", [0, 1, 7, 239, 240, 241, 999, 48000])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("scale", [1, 32, 33, 32767])
def test_the_bars_match_the_ones_the_page_computes(frames, channels, scale, tmp_path):
    rng = np.random.default_rng(frames * 7 + channels + scale)
    samples = rng.integers(-scale - 1, scale + 1, (frames, channels))
    got = _peaks_of(_pcm(samples), tmp_path)
    assert got == pytest.approx(_page_peaks(samples), abs = 1e-4)


@pytest.mark.parametrize(
    "fmt,codec,layout",
    [("mp3", "mp3", "stereo"), ("flac", "flac", "mono"), ("wav", "pcm_f32le", "mono")]
    + [("wav", "pcm_u8", "mono"), ("wav", "pcm_s24le", "stereo"), ("ogg", "libopus", "stereo")],
)
def test_compressed_and_other_wav_formats_get_even_bars(fmt, codec, layout, tmp_path):
    bars = _peaks_of(encode(fmt, codec, 48000, layout, 12.0), tmp_path)
    assert len(bars) == 240
    assert min(bars[2:-2]) > 0.85 and max(bars) == 1.0


def test_a_streamed_wav_with_no_real_length_still_fills_every_bar(tmp_path):
    data = bytearray(_pcm(np.full((24000, 1), 9000)))
    at = data.index(b"data") + 4
    data[at : at + 4] = struct.pack("<I", 0x7FFFFF00)
    assert _peaks_of(bytes(data), tmp_path)[:239] == [1.0] * 239


def _live_webm(seconds: int, rate: int = 48000) -> bytes:
    """As a browser's MediaRecorder writes it: no length in the header."""
    import av

    out = io.BytesIO()
    with av.open(out, "w", format = "webm", options = {"live": "1"}) as container:
        stream = container.add_stream("libopus", rate = rate, layout = "mono")
        tone = (np.sin(np.arange(rate * seconds) / 9) * 9000).astype("<i2")
        frame = av.AudioFrame.from_ndarray(tone.reshape(1, -1), format = "s16", layout = "mono")
        frame.sample_rate = rate
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return out.getvalue()


def test_the_seconds_are_the_ones_that_play_not_the_ones_in_the_header(tmp_path):
    import av

    webm = _live_webm(4)
    with av.open(io.BytesIO(webm)) as container:
        assert container.duration is None
    assert _outline_of(webm, tmp_path)[1] == pytest.approx(4, abs = 0.05)
    plain = _pcm(np.full((8000, 1), 9000))
    art = b"LIST" + struct.pack("<I", 48000) + bytes(48000)
    for wav in (plain, plain[:12] + art + plain[12:]):
        streamed = bytearray(wav)
        at = wav.index(b"data") + 4
        streamed[at : at + 4] = struct.pack("<I", 0x7FFFFF00)
        assert _outline_of(wav, tmp_path)[1] == _outline_of(bytes(streamed), tmp_path)[1] == 1.0


def test_a_file_that_is_not_audio_is_refused(tmp_path):
    for data in (b"", b"words " * 200, b"#EXTM3U\n/etc/hostname\n"):
        with pytest.raises(AudioInputError):
            _peaks_of(data, tmp_path)


@pytest.mark.parametrize("kind", ["riff chunks", "flac"])
def test_a_small_file_that_decodes_for_hours_is_given_up(kind, monkeypatch, tmp_path):
    from core.inference import audio_peaks

    data = b"RIFF\xff\xff\xff\x7fWAVE" + b"junk\0\0\0\0" * 200_000
    if kind == "flac":
        data = encode("flac", "flac", 48000, "mono", 12.0)
    clock = iter(range(10**6))
    monkeypatch.setattr(audio_peaks, "_MAX_SECONDS", 5)
    monkeypatch.setattr(audio_peaks, "time", types.SimpleNamespace(monotonic = lambda: next(clock)))
    with pytest.raises(AudioInputError) as refused:
        _peaks_of(data, tmp_path)
    assert refused.value.status == 413
    assert next(clock) < 20


def test_a_header_of_endless_chunks_is_not_walked_in_python(monkeypatch, tmp_path):
    from core.inference import audio_peaks

    wav = _pcm(np.full((2400, 1), 9000))
    opened = []
    real = audio_peaks.wave.open
    monkeypatch.setattr(audio_peaks.wave, "open", lambda *args: opened.append(1) or real(*args))
    for chunks, by_wave in ((3, True), (5000, False)):
        opened.clear()
        data = wav[:12] + b"junk\0\0\0\0" * chunks + wav[12:]
        assert _peaks_of(data, tmp_path) == [1.0] * 240
        assert bool(opened) is by_wave


def test_few_waveforms_are_drawn_at_once_and_other_routes_keep_their_threads(monkeypatch, tmp_path):
    from core.inference import audio_peaks

    lock, release = threading.Lock(), threading.Event()
    running = []
    most = []

    def slow(_handle):
        with lock:
            running.append(1)
            most.append(len(running))
        release.wait(30)
        with lock:
            running.pop()
        return [0.0] * 240

    path = tmp_path / "a.wav"
    path.write_bytes(_wav())
    monkeypatch.setattr(audio_peaks, "file_peaks", slow)
    monkeypatch.setattr(audio_peaks, "_slots", CapacityLimiter(2))

    async def ask():
        try:
            return (await inference._audio_file_response(path, True, "private")).status_code
        except HTTPException as exc:
            return exc.status_code

    async def main():
        asks = [asyncio.create_task(ask()) for _ in range(50)]
        try:
            while len(running) < 2 or sum(task.done() for task in asks) < 18:
                await asyncio.sleep(0.01)
            await asyncio.wait_for(asyncio.to_thread(lambda: None), 10)
        finally:
            release.set()
        return await asyncio.gather(*asks)

    statuses = asyncio.run(asyncio.wait_for(main(), 60))
    assert max(most) == 2
    assert (statuses.count(200), statuses.count(429)) == (32, 18)


def test_a_replaced_file_gets_new_bars(tmp_path):
    from core.inference import audio_peaks

    path = tmp_path / "a.wav"
    seen = []
    for samples in (np.full((2400, 1), 9000), np.zeros((2500, 1))):
        path.write_bytes(_pcm(samples))
        with open(path, "rb") as handle:
            seen.append(set(audio_peaks.file_peaks(handle)))
    assert seen == [{1.0}, {0.0}]


def test_every_audio_file_route_gives_bars_to_its_owner_only():
    data = _wav()
    source = run_as(ALICE, _save_input, data)
    voice = run_as(
        ALICE,
        lambda: audio_voices.create(audio_inputs.input_path(source), {"name": "v"})["id"],
    )
    meta = {"prompt": "p", "model": "m", "audio_type": "snac", "sample_rate": 8000}
    meta.update(duration_s = 1.0, created_at = "2026-08-06T00:00:00Z")
    clip = run_as(ALICE, audio_gallery.save, data, meta)["id"]
    for kind, media_id in (("inputs", source), ("voices", voice), ("gallery", clip)):
        url = f"/api/inference/audio/{kind}/{media_id}/file"
        with _app(ALICE) as client:
            answer = client.get(url, params = {"peaks": "true"})
            assert answer.status_code == 200, (kind, answer.text)
            assert len(answer.json()["peaks"]) == 240 and max(answer.json()["peaks"]) == 1.0
            assert client.get(url).headers["content-type"] == "audio/wav"
        with _app(BOB) as client:
            assert client.get(url, params = {"peaks": "true"}).status_code == 404
        with _app() as bare:
            assert bare.get(url, params = {"peaks": "true"}).status_code in (401, 403)


def test_an_upload_link_plays_by_range_with_no_credential():
    input_id = run_as(ALICE, _save_input, _wav())
    url = _signed(input_id)
    assert url.startswith(f"{ROOT}/{input_id}/file-signed?token=")
    with _app() as bare:
        ranged = bare.get(url, headers = {"Range": "bytes=0-3"})
        assert (ranged.status_code, ranged.content) == (206, b"RIFF")
        assert ranged.headers["content-type"] == "audio/wav"
        whole = bare.get(url)
        assert {ranged.headers["cache-control"], whole.headers["cache-control"]} == {
            "private, no-store"
        }
        assert bare.get(f"{ROOT}/{input_id}/file").status_code in (401, 403)
    with _app(ALICE) as client:
        assert whole.content == client.get(f"{ROOT}/{input_id}/file").content


def test_an_upload_link_serves_one_upload_of_one_account_and_dies_with_it(monkeypatch):
    input_id = run_as(ALICE, _save_input, _wav())
    other = run_as(ALICE, _save_input, _wav(0.5))
    with _app(BOB) as client:
        assert client.get(f"{ROOT}/{input_id}/signed-url").status_code == 404
    url = _signed(input_id)
    path, token = url.split("?token=")
    with _app() as bare:

        def status(at, value):
            return bare.get(at, params = {"token": value}).status_code

        assert status(path, token) == 200
        assert status(f"{ROOT}/{other}/file-signed", token) == 401
        assert status(path, token.replace(ALICE.account_id, BOB.account_id)) == 401
        assert status(path, token[:-1] + ("0" if token[-1] != "0" else "1")) == 401
        assert status(path, token[:-1] + "é") == 401
        clip_token = run_as(ALICE, inference._sign_audio_id, input_id)
        assert status(path, clip_token) == 401
        assert status(f"/v1/audio/gallery/{input_id}/file-signed", token) == 401
        exp = int(token.rsplit(".", 2)[1])
        for now, expected in ((exp - 1, 200), (exp + 1, 401)):
            with monkeypatch.context() as patch:
                patch.setattr(inference, "time", types.SimpleNamespace(time = lambda now = now: now))
                assert status(path, token) == expected
        with closing(sqlite3.connect(auth_storage.DB_PATH)) as conn:
            conn.execute("UPDATE auth_user SET is_active=0 WHERE username='alice'")
            conn.commit()
        policy.invalidate_account_cache()
        assert status(path, token) == 401


@pytest.mark.parametrize(
    "value,status",
    [
        ("bytes=0-99999999999999999999", 206),
        ("bytes=-99999999999999999999", 206),
        ("bytes=99999999999999999999-", 416),
        ("bytes=" + "9" * 5000 + "-", None),
        ("bytes=5-2", 400),
        ("bytes=-0", None),
        ("bytes=" + ",".join(["0-"] * 5000), None),
        ("bytes=" + ",".join(f"{at}-{at}" for at in range(0, 9000, 2)), None),
        ("lines=0-1", 400),
        ("bytes=\u0661-", None),
    ],
)
def test_an_odd_range_on_an_upload_link_never_multiplies_the_file(value, status):
    data = _wav()
    url = _signed(run_as(ALICE, _save_input, data))
    with _app() as bare:
        answer = bare.get(url, headers = {"Range": value.encode()})
    assert answer.status_code == status or (
        status is None and answer.status_code in (200, 206, 400, 416)
    )
    assert len(answer.content) <= len(data) + 100


@pytest.mark.parametrize(
    "bad", ["..%2F..%2Fauth", "..%5Cx", "%2e%2e", "x%00", "a.wav", "a%0A", "é"]
)
def test_an_id_that_is_a_path_opens_nothing_even_with_a_valid_signature(bad):
    from urllib.parse import unquote

    token = run_as(
        ALICE, inference._sign_audio_id, unquote(bad), inference._AUDIO_INPUT_LINK_SECRET
    )
    with _app() as bare:
        assert bare.get(f"{ROOT}/{bad}/file-signed", params = {"token": token}).status_code == 404
    with _app(ALICE) as client:
        assert client.get(f"{ROOT}/{bad}/signed-url").status_code == 404


def test_a_deleted_or_expired_upload_is_missing_through_its_link(monkeypatch):
    first = run_as(ALICE, _save_input, _wav())
    second = run_as(ALICE, _save_input, _wav(0.5))
    urls = [_signed(first), _signed(second)]
    assert run_as(ALICE, audio_inputs.delete, first)
    with _app() as bare:
        assert [bare.get(url).status_code for url in urls] == [404, 200]
        monkeypatch.setattr(audio_inputs, "TTL_SECONDS", -1)
        assert bare.get(urls[1]).status_code == 404
    with _app(ALICE) as client:
        assert client.get(f"{ROOT}/{second}/signed-url").status_code == 404


def test_keyless_callers_cannot_mint_an_upload_link(monkeypatch):
    import auth.authentication

    input_id = run_as(ALICE, _save_input, _wav())
    monkeypatch.setattr(auth.authentication, "request_admitted_without_credential", lambda r: True)
    with _app(ALICE) as client:
        response = client.get(f"{ROOT}/{input_id}/signed-url")
    assert response.status_code == 403
    assert "API key" in response.json()["detail"]
