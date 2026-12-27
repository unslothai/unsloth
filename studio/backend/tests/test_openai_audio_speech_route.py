# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Round-trip tests for POST /v1/audio/speech with _generate_tts_wav faked, so no torch or GPU."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

import core.inference.audio_gallery as gallery_module
from core.inference.api_monitor import api_monitor
import routes.inference as routes_module
from auth.authentication import get_current_subject
from routes.inference import router
from utils.api_errors import install_api_error_handlers
from core.inference.external_provider import ExternalProviderClient
from models.inference import AudioSpeechRequest
import core.inference.audio_gallery as gallery
import core.inference.external_provider as provider_module
import threading


async def _boom(text):
    raise HTTPException(status_code = 400, detail = "No model loaded.")


def _silent_wav() -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\x00\x00" * 2400)
    return buf.getvalue()


_WAV = _silent_wav()


def _make_client(monkeypatch, generate = None):
    calls = []

    async def _fake_generate(text, payload, request, current_subject, **kwargs):
        calls.append({"text": text, "payload": payload, **kwargs})
        if generate is not None:
            return await generate(text)
        return _WAV, 24000, "unsloth/orpheus-3b-0.1-ft", "snac"

    saved = []

    def _save(wav_bytes, meta):
        saved.append({"bytes": wav_bytes, "meta": meta})
        return {**meta, "id": "aud0", "url": "/api/inference/audio/gallery/aud0/file"}

    monkeypatch.setattr(routes_module, "_generate_tts_wav", _fake_generate)
    monkeypatch.setattr(gallery_module, "save", _save)

    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app), calls, saved


def test_returns_raw_wav_bytes(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "hello sloth", "response_format": "wav"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.content == _WAV
    assert calls[0]["text"] == "hello sloth"


def test_persists_clip_to_gallery(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "persist me"})
    assert resp.status_code == 200
    assert len(saved) == 1
    meta = saved[0]["meta"]
    assert meta["prompt"] == "persist me"
    assert meta["model"] == "unsloth/orpheus-3b-0.1-ft"
    assert meta["audio_type"] == "snac"
    assert meta["sample_rate"] == 24000
    assert isinstance(meta["duration_s"], float)
    assert meta["created_at"]


def test_gallery_persist_failure_still_serves_audio(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)

    def _boom(wav_bytes, meta):
        raise OSError("disk full")

    monkeypatch.setattr(gallery_module, "save", _boom)
    resp = cli.post("/v1/audio/speech", json = {"input": "still speaks", "response_format": "wav"})
    assert resp.status_code == 200
    assert resp.content == _WAV


def test_voice_and_speed_accepted(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post(
        "/v1/audio/speech",
        json = {"input": "hi", "voice": "alloy", "speed": 1.25, "model": "tts-1"},
    )
    assert resp.status_code == 200


def test_speed_reaches_the_model_without_a_saved_voice(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "voice": "af_heart", "speed": 0.5})
    assert resp.status_code == 200
    assert calls[0]["payload"].audio_options == {"speed": 0.5}

    cli.post(
        "/v1/audio/speech",
        json = {"input": "hi", "speed": 0.5, "audio_options": {"speed": 1.5, "steps": 4}},
    )
    assert calls[1]["payload"].audio_options == {"speed": 1.5, "steps": 4}

    cli.post("/v1/audio/speech", json = {"input": "hi"})
    assert calls[2]["payload"].audio_options is None


def test_worker_sends_audio_options_only_to_a_backend_that_takes_them():
    import inspect
    import queue

    from core.inference.native_audio import NativeAudioBackend
    from core.inference.worker import _handle_generate_audio

    seen = []

    class _Native:
        def generate_audio_response(self, **kwargs):
            seen.append(kwargs)
            return _WAV, 24000

        generate_audio_response.__signature__ = inspect.signature(
            NativeAudioBackend.generate_audio_response
        )

    class _Options:
        def generate_audio_response(
            self,
            text,
            audio_options = None,
            **kwargs,
        ):
            seen.append({"audio_options": audio_options})
            return _WAV, 24000

    for backend in (_Native(), _Options()):
        out = queue.Queue()
        cmd = {"request_id": "r", "text": "hi", "audio_options": {"speed": 0.5}}
        _handle_generate_audio(backend, cmd, out, threading.Event())
        assert out.get_nowait()["type"] == "audio_done"
    assert "audio_options" not in seen[0]
    assert seen[1] == {"audio_options": {"speed": 0.5}}


def test_unknown_response_format_is_400(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "response_format": "wma"})
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert error["param"] == "response_format"
    assert "'wma'" in error["message"] and "mp3" in error["message"]
    assert calls == []  # rejected before any generation


def test_sse_stream_format_is_400(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "stream_format": "sse"})
    assert (resp.status_code, resp.json()["error"]["param"]) == (400, "stream_format")
    assert calls == []
    assert (
        cli.post("/v1/audio/speech", json = {"input": "hi", "stream_format": "audio"}).status_code
        == 200
    )


def test_null_response_format_means_wav(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "response_format": None})
    assert resp.status_code == 200
    assert resp.content == _WAV


@pytest.mark.parametrize("root_path", ["", "/studio"])
def test_default_v1_speech_is_mp3(monkeypatch, root_path):
    import io

    import av

    cli, calls, saved = _make_client(monkeypatch)
    cli.app.include_router(router, prefix = "/api/inference")
    cli = TestClient(cli.app, root_path = root_path)
    body = {"model": "kokoro", "voice": "alloy", "input": "hello sloth"}
    speech_path = f"{root_path}/v1/audio/speech"

    resp = cli.post(speech_path, json = body)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "audio/mpeg"
    with av.open(io.BytesIO(resp.content)) as decoded:
        assert decoded.format.name == "mp3"
        assert sum(frame.samples for frame in decoded.decode(audio = 0)) > 0
    assert saved[0]["bytes"] == _WAV

    explicit = cli.post(speech_path, json = {**body, "response_format": "wav"})
    assert (explicit.headers["content-type"], explicit.content) == ("audio/wav", _WAV)
    legacy = cli.post(f"{root_path}/api/inference/audio/speech", json = body)
    assert (legacy.headers["content-type"], legacy.content) == ("audio/wav", _WAV)

    monkeypatch.setattr("core.inference.audio_inputs.speech_formats", lambda: ["wav"])
    fallback = cli.post(speech_path, json = body)
    assert (fallback.headers["content-type"], fallback.content) == ("audio/wav", _WAV)


def test_speech_is_a_wav_when_windows_refuses_the_encoders(monkeypatch):
    from core.inference import stt_sidecar

    tried = []

    class Refuse:
        def find_spec(
            self,
            name,
            path = None,
            target = None,
        ):
            if name == "av":
                tried.append(name)
                raise ImportError(
                    "DLL load failed while importing _bundle: "
                    "An Application Control policy has blocked this file."
                )

    for name in [name for name in sys.modules if name.partition(".")[0] == "av"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Refuse(), *sys.meta_path])
    cli, calls, saved = _make_client(monkeypatch)
    body = {"model": "kokoro", "input": "hello sloth"}
    for asked, loads in (({}, 1), ({"response_format": "wav"}, 0)):
        tried.clear()
        resp = cli.post("/v1/audio/speech", json = {**body, **asked})
        assert (resp.status_code, resp.content, len(tried)) == (200, _WAV, loads)
    resp = cli.post("/v1/audio/speech", json = {**body, "response_format": "mp3"})
    assert resp.status_code == 400
    assert "Use wav." in resp.text
    with pytest.raises(stt_sidecar.SttUnavailableError, match = "Windows blocked a library"):
        stt_sidecar._decode_audio_bounded(_WAV)


def test_empty_input_is_rejected(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": ""})
    assert resp.status_code == 400
    assert calls == []


def test_core_error_propagates(monkeypatch):
    async def _no_model(text):
        raise HTTPException(status_code = 400, detail = "No model loaded.")

    cli, calls, saved = _make_client(monkeypatch, generate = _no_model)
    resp = cli.post("/v1/audio/speech", json = {"input": "hi"})
    assert resp.status_code == 400
    assert saved == []


def test_wav_duration_seconds_reads_header():
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\x00\x00" * 24000)
    assert routes_module._wav_duration_seconds(buf.getvalue(), 24000) == 1.0
    fallback = routes_module._wav_duration_seconds(b"\x00" * (44 + 48000), 24000)
    assert fallback == 1.0


def test_the_speech_route_asks_for_the_full_audio_token_budget(monkeypatch):
    """CreateSpeech has no token field, and the 2048 chat default silently truncates audio."""
    from core.inference.orchestrator import AUDIO_GENERATION_MAX_TOKENS

    cli, calls, _saved = _make_client(monkeypatch)
    monkeypatch.setattr(routes_module, "_monitor_context_length", lambda: None)
    assert cli.post("/v1/audio/speech", json = {"input": "a long script"}).status_code == 200
    payload = calls[0]["payload"]
    assert payload.max_tokens == AUDIO_GENERATION_MAX_TOKENS


def test_the_budget_leaves_room_for_the_prompt(monkeypatch):
    """The TTS token cap lives in _tts_max_new_tokens; route tests fake the core, so test it directly."""
    from core.inference.orchestrator import AUDIO_GENERATION_MAX_TOKENS
    from models.inference import ChatCompletionRequest

    monkeypatch.setattr(routes_module, "_monitor_context_length", lambda: 2048)
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "x"}],
        max_tokens = AUDIO_GENERATION_MAX_TOKENS,
    )
    text = "x" * 300

    budget = routes_module._tts_max_new_tokens(payload, text)

    assert budget < 2048
    # Minus the codec wrapper too: backends generate from a formatted prompt.
    assert budget == (
        2048 - routes_module._prompt_token_estimate(text) - routes_module._TTS_PROMPT_FORMAT_RESERVE
    )


def test_an_over_context_prompt_is_a_client_error(monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setattr(routes_module, "_monitor_context_length", lambda: 2048)

    with pytest.raises(HTTPException) as excinfo:
        routes_module._raise_if_prompt_leaves_no_speech_budget("x" * 8000)

    assert excinfo.value.status_code == 400
    assert "too long" in str(excinfo.value.detail).lower()
    routes_module._raise_if_prompt_leaves_no_speech_budget("A short line.")


@pytest.mark.parametrize("model", [None, "", "org/B-GGUF"])
def test_speech_model_selection(monkeypatch, model):
    cli, calls, _saved = _make_client(monkeypatch)
    body = {"input": "hi", **({"model": model} if model is not None else {})}
    assert cli.post("/v1/audio/speech", json = body).status_code == 200
    assert calls[0]["requested_model"] == (model or routes_module._RELOAD_ONLY_MODEL)


@pytest.mark.parametrize("named", [False, True])
def test_only_resident_requests_use_the_pre_switch_budget(monkeypatch, named):
    async def _switch(_model, *_a, **kw):
        assert kw["require_speech"] is True
        raise RuntimeError("reached the switch")

    monkeypatch.setattr(routes_module, "_maybe_auto_switch_model", _switch)
    monkeypatch.setattr(routes_module, "_monitor_context_length", lambda: 2048)
    monkeypatch.setattr(routes_module, "_prompt_token_estimate", lambda _t: 2048)
    # The resident model is a speech model, so an unnamed request is answered by it.
    monkeypatch.setattr(routes_module, "_serves_audio_workflow", lambda _w: True)
    payload = SimpleNamespace(audio_instructions = None, audio_language = None)
    request = SimpleNamespace(state = SimpleNamespace(skip_api_monitor = True))
    model = "org/B-GGUF" if named else routes_module._RELOAD_ONLY_MODEL
    with pytest.raises(RuntimeError if named else HTTPException) as error:
        asyncio.run(
            routes_module._generate_tts_wav(
                "a long line",
                payload,
                request,
                "tester",
                requested_model = model,
            )
        )
    assert str(error.value) == "reached the switch" if named else error.value.status_code == 400


def test_the_shared_core_guards_before_generating():
    """Wired in _generate_tts_wav so /audio/generate inherits it, not only /audio/speech."""
    import inspect

    source = inspect.getsource(routes_module._generate_tts_wav)
    assert "_raise_if_prompt_leaves_no_speech_budget(text)" in source


def test_the_budget_is_rechecked_after_an_idle_model_is_restored():
    """Budget is rechecked after an idle eviction: with nothing loaded the guard passes every request."""
    import inspect

    source = inspect.getsource(routes_module._generate_tts_wav)
    guards = [
        i
        for i, line in enumerate(source.splitlines())
        if "_raise_if_prompt_leaves_no_speech_budget(text)" in line
    ]
    restore = next(
        i for i, line in enumerate(source.splitlines()) if "await _maybe_auto_switch_model(" in line
    )
    assert len(guards) == 2, "one check before the restore, one after"
    assert guards[0] < restore < guards[1]


def test_the_gallery_is_bounded_so_an_api_client_cannot_fill_the_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "3")
    meta = {
        "prompt": "p",
        "model": "m",
        "audio_type": "snac",
        "sample_rate": 24000,
        "duration_s": 0.1,
        "created_at": "2026-01-01T00:00:00Z",
    }
    ids = [gallery.save(b"RIFFfake", meta)["id"] for _ in range(6)]

    remaining = {clip["id"] for clip in gallery.list_audio()}
    assert len(remaining) == 3
    assert set(ids[-3:]) == remaining


def test_the_gallery_is_bounded_by_bytes_not_only_by_count(monkeypatch, tmp_path):
    """A clip count alone does not bound disk use."""
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "1000")
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_BYTES", str(4 * 1024))
    meta = {
        "prompt": "p",
        "model": "m",
        "audio_type": "snac",
        "sample_rate": 24000,
        "duration_s": 0.1,
        "created_at": "2026-01-01T00:00:00Z",
    }
    ids = [gallery.save(b"R" * 1024, meta)["id"] for _ in range(10)]

    remaining = [clip["id"] for clip in gallery.list_audio()]
    assert len(remaining) == 4, remaining
    assert set(ids[-4:]) == set(remaining)


def test_one_oversized_clip_is_still_returned_rather_than_pruned_immediately(monkeypatch, tmp_path):
    """Never prune the newest clip just generated, even if alone it exceeds the quota."""
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_BYTES", "64")
    meta = {
        "prompt": "p",
        "model": "m",
        "audio_type": "snac",
        "sample_rate": 24000,
        "duration_s": 0.1,
        "created_at": "2026-01-01T00:00:00Z",
    }
    saved = gallery.save(b"R" * 4096, meta)

    assert [clip["id"] for clip in gallery.list_audio()] == [saved["id"]]


def test_unreachable_subprocess_tokenizers_use_a_conservative_byte_budget():
    estimate = routes_module._prompt_token_estimate

    for text in (
        "a " * 100,
        "مرحبا بالعالم " * 40,
        "Привет мир " * 40,
        "שלום עולם " * 40,
        "नमस्ते दुनिया " * 40,
        "你好世界" * 50,
    ):
        assert estimate(text) == len(text.encode("utf-8"))


def _install_external(
    monkeypatch,
    *,
    enabled = True,
    media_type = "audio/wav",
):
    created = []
    speech_calls = []

    monkeypatch.setattr(
        routes_module.providers_db,
        "get_provider",
        lambda pid: (
            {
                "provider_type": "custom",
                "display_name": "Kokoro Box",
                "base_url": "http://tts.local:8880/v1",
                "is_enabled": enabled,
            }
            if pid == "conn-1"
            else None
        ),
    )
    monkeypatch.setattr(routes_module, "validate_provider_base_url", lambda url: url)
    monkeypatch.setattr(routes_module, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-test")

    class _FakeClient:
        def __init__(self, provider_type, base_url, api_key):
            created.append(
                {"provider_type": provider_type, "base_url": base_url, "api_key": api_key}
            )

        async def create_speech(self, **kwargs):
            speech_calls.append(kwargs)
            return b"external-audio", media_type

    monkeypatch.setattr(routes_module, "ExternalProviderClient", _FakeClient)
    return created, speech_calls


def test_provider_id_routes_to_external_endpoint(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    created, speech_calls = _install_external(monkeypatch)
    api_monitor.clear()
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "model": "kokoro",
            "voice": "af_heart",
            "instructions": "Speak warmly.",
        },
    )
    assert resp.status_code == 200
    assert resp.content == b"external-audio"
    assert resp.headers["content-type"].startswith("audio/wav")
    assert calls == []
    assert saved == []
    assert created[0]["base_url"] == "http://tts.local:8880/v1"
    assert created[0]["provider_type"] == "custom"
    assert speech_calls[0]["model"] == "kokoro"
    assert speech_calls[0]["voice"] == "af_heart"
    assert speech_calls[0]["instructions"] == "Speak warmly."
    rows = api_monitor.snapshot(include_details = False)
    assert len(rows) == 1
    assert rows[0]["endpoint"] == "/v1/audio/speech"
    assert rows[0]["status"] == "completed"
    assert rows[0]["model"] == "kokoro"
    assert rows[0]["prompt_preview"] == "hi"


def test_external_rejects_non_wav_response_format(monkeypatch):
    cli, _calls, _saved = _make_client(monkeypatch)
    created, speech_calls = _install_external(monkeypatch, media_type = "audio/mpeg")
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "model": "kokoro",
            "voice": "alloy",
            "response_format": "mp3",
        },
    )
    assert resp.status_code == 400
    assert "Only 'wav' is supported" in resp.json()["error"]["message"]
    assert created == []
    assert speech_calls == []


def test_external_rejects_sse_before_the_upstream_call(monkeypatch):
    cli, _calls, _saved = _make_client(monkeypatch)
    created, speech_calls = _install_external(monkeypatch)
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "model": "kokoro",
            "voice": "alloy",
            "stream_format": "sse",
        },
    )
    assert (resp.status_code, resp.json()["error"]["param"]) == (400, "stream_format")
    assert created == [] and speech_calls == []


def test_external_missing_model_is_400(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    _install_external(monkeypatch)
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "provider_id": "conn-1"})
    assert resp.status_code == 400


def test_external_missing_voice_is_400(monkeypatch):
    cli, _calls, _saved = _make_client(monkeypatch)
    _install_external(monkeypatch)
    resp = cli.post(
        "/v1/audio/speech",
        json = {"input": "hi", "provider_id": "conn-1", "model": "kokoro"},
    )
    assert resp.status_code == 400
    assert "voice" in resp.json()["error"]["message"].lower()


def test_external_unknown_provider_is_404(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    _install_external(monkeypatch)
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "missing",
            "model": "kokoro",
            "voice": "alloy",
        },
    )
    assert resp.status_code == 404


def test_external_disabled_provider_is_400(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    _install_external(monkeypatch, enabled = False)
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "model": "kokoro",
            "voice": "alloy",
        },
    )
    assert resp.status_code == 400


def test_external_upstream_error_is_502(monkeypatch):
    import httpx

    cli, calls, saved = _make_client(monkeypatch)
    created, speech_calls = _install_external(monkeypatch)
    api_monitor.clear()

    async def _boom(self, **kwargs):
        request = httpx.Request("POST", "http://tts.local:8880/v1/audio/speech")
        raise httpx.HTTPStatusError(
            "boom",
            request = request,
            response = httpx.Response(500, text = "upstream broke", request = request),
        )

    monkeypatch.setattr(routes_module.ExternalProviderClient, "create_speech", _boom)
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "model": "kokoro",
            "voice": "alloy",
        },
    )
    assert resp.status_code == 502
    assert "upstream broke" in resp.json()["error"]["message"]
    rows = api_monitor.snapshot(include_details = False)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert "TTS endpoint returned HTTP 500" in rows[0]["error"]


def test_external_disconnect_cancels_the_upstream_request(monkeypatch):
    _install_external(monkeypatch)
    upstream_cancelled = asyncio.Event()

    class _DisconnectingRequest:
        headers = {}

        async def is_disconnected(self):
            return True

    class _BlockingClient:
        def __init__(self, **_kwargs):
            pass

        async def create_speech(self, **_kwargs):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                upstream_cancelled.set()
                raise

    monkeypatch.setattr(routes_module, "ExternalProviderClient", _BlockingClient)

    async def _run():
        with pytest.raises(asyncio.CancelledError):
            await routes_module._external_tts_speech(
                AudioSpeechRequest(input = "hi", provider_id = "conn-1", model = "kokoro", voice = "alloy"),
                _DisconnectingRequest(),
            )

    asyncio.run(_run())
    assert upstream_cancelled.is_set()


def test_external_forwards_a_legacy_browser_key(monkeypatch):
    cli, _calls, _saved = _make_client(monkeypatch)
    created, _speech_calls = _install_external(monkeypatch)
    seen = {}

    def _resolve(provider_id, encrypted_api_key, **_kwargs):
        seen["provider_id"] = provider_id
        seen["encrypted_api_key"] = encrypted_api_key
        return "sk-from-legacy"

    monkeypatch.setattr(routes_module, "resolve_provider_api_key_or_400", _resolve)
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "model": "kokoro",
            "voice": "alloy",
            "provider_base_url": "http://tts.local:8880/v1",
            "encrypted_api_key": "enc-legacy",
        },
    )
    assert resp.status_code == 200
    assert seen["encrypted_api_key"] == "enc-legacy"
    assert created[0]["api_key"] == "sk-from-legacy"


def test_external_rejects_a_legacy_key_snapshotted_for_another_base_url(monkeypatch):
    cli, _calls, _saved = _make_client(monkeypatch)
    _install_external(monkeypatch)

    def _must_not_resolve(*_args, **_kwargs):
        pytest.fail("the stale legacy key was decrypted")

    monkeypatch.setattr(routes_module, "resolve_provider_api_key_or_400", _must_not_resolve)
    resp = cli.post(
        "/v1/audio/speech",
        json = {
            "input": "hi",
            "provider_id": "conn-1",
            "provider_base_url": "http://old-tts.local:8880/v1",
            "model": "kokoro",
            "voice": "alloy",
            "encrypted_api_key": "enc-old-key",
        },
    )
    assert resp.status_code == 409
    assert "changed" in resp.json()["error"]["message"].lower()


def test_external_tts_drops_the_local_keepwarm_count_before_proxy(monkeypatch):
    from core.inference import llama_keepwarm

    monkeypatch.setattr(llama_keepwarm, "_inflight", 1)
    monkeypatch.setattr(llama_keepwarm, "_pending", 0)
    observed_counts = []

    @asynccontextmanager
    async def _monitor(*_args, **_kwargs):
        yield "monitor-1"

    async def _proxy(_body, _request):
        observed_counts.append(
            llama_keepwarm.other_inference_request_count(current_request_counted = False)
        )
        return routes_module.Response(content = b"external-audio", media_type = "audio/wav")

    monkeypatch.setattr(routes_module, "_monitored_media_request", _monitor)
    monkeypatch.setattr(routes_module, "_external_tts_speech", _proxy)
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/speech",
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
        }
    )

    asyncio.run(
        routes_module.openai_audio_speech(
            AudioSpeechRequest(
                input = "hi",
                provider_id = "conn-1",
                model = "kokoro",
                voice = "alloy",
            ),
            request,
            "test-user",
        )
    )
    assert observed_counts == [0]


def test_provider_client_appends_speech_path_before_the_base_query(monkeypatch):
    sent = {}

    class _Response:
        content = b"audio"
        headers = {"content-type": "audio/wav"}

        def raise_for_status(self):
            return None

    async def _post(url, **kwargs):
        sent["url"] = url
        sent["json"] = kwargs["json"]
        return _Response()

    monkeypatch.setattr(provider_module._http_client, "post", _post)
    client = ExternalProviderClient(
        "custom",
        "http://127.0.0.1:8880/v1?api-version=2026-08-24",
        "sk-test",
    )
    asyncio.run(client.create_speech(text = "hi", model = "kokoro", instructions = "Speak warmly."))
    assert sent["url"] == ("http://127.0.0.1:8880/v1/audio/speech?api-version=2026-08-24")
    assert sent["json"]["instructions"] == "Speak warmly."
    assert "stream" not in sent["json"]


def test_provider_client_merges_concatenated_wav_segments(monkeypatch):
    import io
    import struct
    import wave

    def _wav(frames, rate = 24_000):
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(rate)
            writer.writeframes(frames)
        return output.getvalue()

    first_frames = b"\x01\x00" * 2
    second_frames = b"\x02\x00" * 3

    class _Response:
        content = _wav(first_frames) + _wav(second_frames)
        headers = {"content-type": "audio/wav"}

        def raise_for_status(self):
            return None

    async def _post(_url, **_kwargs):
        return _Response()

    monkeypatch.setattr(provider_module._http_client, "post", _post)
    client = ExternalProviderClient("custom", "http://127.0.0.1:8880/v1", "")
    audio, media_type = asyncio.run(client.create_speech(text = "one. two.", model = "kokoro"))

    with wave.open(io.BytesIO(audio), "rb") as reader:
        assert reader.getnframes() == 5
        assert reader.readframes(5) == first_frames + second_frames
    assert media_type == "audio/wav"
    assert audio.count(b"RIFF") == 1
    single = _wav(first_frames)
    incompatible = single + _wav(second_frames, rate = 16_000)
    assert provider_module._merge_concatenated_wav_segments(single) == single
    assert provider_module._merge_concatenated_wav_segments(incompatible) == incompatible
    assert provider_module._merge_concatenated_wav_segments(b"not-a-wave") == b"not-a-wave"
    malformed = b"RIFF" + (12).to_bytes(4, "little") + b"WAVEJUNK" + (100).to_bytes(4, "little")
    assert provider_module._merge_concatenated_wav_segments(malformed * 2) == malformed * 2
    fmt = struct.pack("<HHIIHH", 1, 1, 8_000, 16_000, 2, 16)
    body = (
        b"WAVEfmt "
        + (16).to_bytes(4, "little")
        + fmt
        + b"data"
        + (100).to_bytes(4, "little")
        + b"\x01\x00"
    )
    truncated = b"RIFF" + len(body).to_bytes(4, "little") + body
    assert provider_module._merge_concatenated_wav_segments(truncated * 2) == truncated * 2
    tiny_pseudo_segment = b"RIFF" + (5).to_bytes(4, "little") + b"WAVE\x00"
    many_pseudo_segments = tiny_pseudo_segment * 10_000
    assert (
        provider_module._merge_concatenated_wav_segments(many_pseudo_segments)
        == many_pseudo_segments
    )
    too_many_valid_segments = _wav(b"") * (provider_module._MAX_CONCATENATED_WAV_SEGMENTS + 1)
    assert (
        provider_module._merge_concatenated_wav_segments(too_many_valid_segments)
        == too_many_valid_segments
    )


def test_provider_client_merges_wav_off_the_event_loop(monkeypatch):
    merge_started = threading.Event()
    release_merge = threading.Event()

    class _Response:
        content = b"audio"
        headers = {"content-type": "audio/wav"}

        def raise_for_status(self):
            return None

    async def _post(_url, **_kwargs):
        return _Response()

    def _blocking_merge(audio, _cancelled):
        merge_started.set()
        release_merge.wait()
        return audio

    monkeypatch.setattr(provider_module._http_client, "post", _post)
    monkeypatch.setattr(provider_module, "_merge_concatenated_wav_segments", _blocking_merge)

    async def _run():
        client = ExternalProviderClient("custom", "http://127.0.0.1:8880/v1", "")
        speech_task = asyncio.create_task(client.create_speech(text = "hi", model = "kokoro"))
        while not merge_started.is_set():
            await asyncio.sleep(0)
        heartbeat_seen = False
        await asyncio.sleep(0)
        heartbeat_seen = True
        release_merge.set()
        await speech_task
        return heartbeat_seen

    assert asyncio.run(_run()) is True


def test_cancelling_provider_speech_stops_the_wav_worker(monkeypatch):
    merge_started = threading.Event()
    merge_cancel_seen = threading.Event()
    merge_stopped = threading.Event()
    release_merge = threading.Event()

    class _Response:
        content = b"audio"
        headers = {"content-type": "audio/wav"}

        def raise_for_status(self):
            return None

    async def _post(_url, **_kwargs):
        return _Response()

    def _cancellable_merge(audio, cancelled):
        merge_started.set()
        cancelled.wait()
        merge_cancel_seen.set()
        release_merge.wait()
        merge_stopped.set()
        return audio

    monkeypatch.setattr(provider_module._http_client, "post", _post)
    monkeypatch.setattr(provider_module, "_merge_concatenated_wav_segments", _cancellable_merge)

    async def _run():
        client = ExternalProviderClient("custom", "http://127.0.0.1:8880/v1", "")
        speech_task = asyncio.create_task(client.create_speech(text = "hi", model = "kokoro"))
        while not merge_started.is_set():
            await asyncio.sleep(0)
        speech_task.cancel()
        while not merge_cancel_seen.is_set():
            await asyncio.sleep(0)
        speech_task.cancel()
        await asyncio.sleep(0)
        assert not speech_task.done()
        release_merge.set()
        with pytest.raises(asyncio.CancelledError):
            await speech_task
        assert merge_stopped.is_set()

    asyncio.run(_run())


def test_external_provider_reads_do_not_block_the_event_loop(monkeypatch):
    _install_external(monkeypatch)
    original_get_provider = routes_module.providers_db.get_provider
    read_started = threading.Event()
    release_read = threading.Event()
    heartbeat_seen = threading.Event()
    event_loop_blocked = []

    def _slow_get_provider(provider_id):
        read_started.set()
        release_read.wait()
        return original_get_provider(provider_id)

    monkeypatch.setattr(routes_module.providers_db, "get_provider", _slow_get_provider)

    class _ConnectedRequest:
        headers = {}

        async def is_disconnected(self):
            return False

    def _watchdog():
        if not read_started.wait(timeout = 1):
            event_loop_blocked.append(True)
            release_read.set()
            return
        if not heartbeat_seen.wait(timeout = 1):
            event_loop_blocked.append(True)
        release_read.set()

    async def _run():
        watchdog = threading.Thread(target = _watchdog)
        watchdog.start()
        speech = asyncio.create_task(
            routes_module._external_tts_speech(
                AudioSpeechRequest(input = "hi", provider_id = "conn-1", model = "kokoro", voice = "alloy"),
                _ConnectedRequest(),
            )
        )
        await asyncio.sleep(0)
        heartbeat_seen.set()
        release_read.set()
        await speech
        watchdog.join()

    asyncio.run(_run())
    assert event_loop_blocked == []


def test_external_rejects_a_cross_process_provider_edit_after_resolving_its_key(monkeypatch):
    old_config = {
        "provider_type": "custom",
        "display_name": "Old TTS",
        "base_url": "http://old-tts.local:8880/v1",
        "is_enabled": True,
    }
    new_config = {
        **old_config,
        "display_name": "New TTS",
        "base_url": "http://new-tts.local:8880/v1",
    }
    # Another process can update the row then the secret mid-resolve; guard does not cover it.
    snapshots = iter((old_config, old_config, new_config))
    monkeypatch.setattr(routes_module.providers_db, "get_provider", lambda _pid: next(snapshots))
    monkeypatch.setattr(routes_module, "validate_provider_base_url", lambda url: url)
    key_resolved = False

    def _resolve(*_args, **_kwargs):
        nonlocal key_resolved
        key_resolved = True
        return "new-key"

    monkeypatch.setattr(routes_module, "resolve_provider_api_key_or_400", _resolve)

    class _ConnectedRequest:
        headers = {}

        async def is_disconnected(self):
            return False

    async def _run():
        with pytest.raises(HTTPException) as excinfo:
            await routes_module._external_tts_speech(
                AudioSpeechRequest(input = "hi", provider_id = "conn-1", model = "kokoro", voice = "alloy"),
                _ConnectedRequest(),
            )
        assert excinfo.value.status_code == 409

    asyncio.run(_run())
    assert key_resolved


def test_speech_opens_a_monitor_row(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    api_monitor.clear()
    assert cli.post("/v1/audio/speech", json = {"input": "hello sloth"}).status_code == 200
    rows = api_monitor.snapshot(include_details = False)
    assert len(rows) == 1
    assert rows[0]["endpoint"] == "/v1/audio/speech"
    assert rows[0]["status"] == "completed"
    assert rows[0]["prompt_preview"] == "hello sloth"
    assert rows[0]["model"] == "unsloth/orpheus-3b-0.1-ft"


def test_v1_audio_generate_opens_a_monitor_row_and_the_chat_mount_does_not(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    cli.app.include_router(router, prefix = "/api/inference")
    api_monitor.clear()
    body = {"messages": [{"role": "user", "content": "read me"}]}
    assert cli.post("/api/inference/audio/generate", json = body).status_code == 200
    assert api_monitor.snapshot(include_details = False) == []
    assert cli.post("/v1/audio/generate", json = body).status_code == 200
    (row,) = api_monitor.snapshot(include_details = False)
    assert (row["endpoint"], row["status"], row["model"]) == (
        "/v1/audio/generate",
        "completed",
        "unsloth/orpheus-3b-0.1-ft",
    )


def test_tts_failure_records_an_error_row(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch, generate = _boom)
    api_monitor.clear()
    assert cli.post("/v1/audio/speech", json = {"input": "hi"}).status_code == 400
    rows = api_monitor.snapshot(include_details = False)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["error"] == "No model loaded."


def test_rejected_response_format_records_nothing(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch)
    api_monitor.clear()
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "response_format": "wma"})
    assert resp.status_code == 400
    assert api_monitor.snapshot(include_details = False) == []


def test_client_abort_records_a_cancelled_row(monkeypatch):
    async def _cancelled(text):
        raise HTTPException(status_code = 499, detail = "Audio generation cancelled")

    cli, calls, saved = _make_client(monkeypatch, generate = _cancelled)
    api_monitor.clear()
    assert cli.post("/v1/audio/speech", json = {"input": "hi"}).status_code == 499
    rows = api_monitor.snapshot(include_details = False)
    assert len(rows) == 1
    assert rows[0]["status"] == "cancelled"
    assert not rows[0]["error"]


@pytest.mark.parametrize(
    "requested, expected",
    [
        ("/home/ana/models/orpheus-3b-0.1-ft", "orpheus-3b-0.1-ft"),
        ("/srv/voices/Kokoro-82M-Q4_K_M.gguf", "Kokoro-82M-Q4_K_M"),
        (r"C:\Users\ana\models\kokoro-82m.gguf", "kokoro-82m"),
        (r"\\fileserver\share\models\orpheus-3b", "orpheus-3b"),
    ],
)
def test_a_failure_before_the_relabel_does_not_leak_the_requested_path(
    monkeypatch, requested, expected
):
    """A failed request must not leave the raw body.model host path in the monitor row, UNC included."""

    cli, calls, saved = _make_client(monkeypatch, generate = _boom)
    api_monitor.clear()
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "model": requested})
    assert resp.status_code == 400
    row = api_monitor.snapshot(include_details = False)[0]
    assert row["status"] == "error"
    assert row["model"] == expected
    assert "/" not in row["model"] and "\\" not in row["model"]


def test_an_ordinary_model_id_is_still_recorded_verbatim(monkeypatch):
    cli, calls, saved = _make_client(monkeypatch, generate = _boom)
    for requested in ("tts-1", "gpt-4o-mini-tts", "unsloth/orpheus-3b-0.1-ft"):
        api_monitor.clear()
        assert (
            cli.post("/v1/audio/speech", json = {"input": "hi", "model": requested}).status_code
            == 400
        )
        assert api_monitor.snapshot(include_details = False)[0]["model"] == requested


def test_audio_generate_answers_with_the_text_the_clip_speaks(monkeypatch):
    """Content is the whole spoken text, not a status label cut at 100 characters."""
    cli, _calls, _saved = _make_client(monkeypatch)
    text = (
        "This sentence is deliberately longer than one hundred characters so that a "
        "truncated label would show it. "
    ) * 2
    resp = cli.post(
        "/v1/audio/generate",
        json = {"model": "default", "messages": [{"role": "user", "content": text}]},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == text


def test_audio_generate_passes_a_builtin_voice(monkeypatch):
    cli, calls, _saved = _make_client(monkeypatch)
    body = {"messages": [{"role": "user", "content": "Hi."}], "voice": "ryan", "persist": False}
    assert cli.post("/v1/audio/generate", json = body).status_code == 200
    assert calls[0]["voice"] == "ryan"


def test_audio_generate_saved_voice_wins_over_a_builtin_voice(monkeypatch):
    cli, calls, _saved = _make_client(monkeypatch)
    runs = []

    async def _fake_speak(
        run,
        request,
        current_subject,
        *,
        persist = True,
        **tts_kwargs,
    ):
        runs.append({"run": run, **tts_kwargs})
        return None, _WAV, 24000, "qwen3-tts-base"

    monkeypatch.setattr(routes_module, "_speak", _fake_speak)
    body = {
        "messages": [{"role": "user", "content": "Hi."}],
        "voice_id": "voice1",
        "voice": "ryan",
        "persist": False,
    }
    assert cli.post("/v1/audio/generate", json = body).status_code == 200
    assert calls == []
    assert runs[0]["run"].inputs.reference.voice_id == "voice1"
    assert "voice" not in runs[0]
    assert "voice" not in (runs[0]["run"].options or {})


def test_audio_generate_from_chat_completions_sends_no_voice(monkeypatch):
    from models.inference import ChatCompletionRequest

    _cli, calls, _saved = _make_client(monkeypatch)
    payload = ChatCompletionRequest(messages = [{"role": "user", "content": "Hi."}], voice = "ryan")
    request = SimpleNamespace(url = SimpleNamespace(path = "/v1/chat/completions"))
    asyncio.run(routes_module.generate_audio(payload, request, current_subject = "test-user"))
    assert calls[0]["voice"] is None


@pytest.mark.parametrize(
    "extra, status",
    [
        ({"voice": "af_heart"}, 200),
        ({"provider_id": "conn-1", "model": "kokoro"}, 403),
        ({"voice": "voice1"}, 403),
        ({"voice": {"id": "voice1"}}, 403),
        ({"reference": {"input_id": "input1"}}, 403),
    ],
)
@pytest.mark.parametrize("caller", ["keyless", "inference_key"])
def test_inference_scope_speech_uses_only_the_resident_model(monkeypatch, caller, extra, status):
    import core.inference.audio_voices as audio_voices
    import core.inference.load_policy as load_policy

    cli, calls, saved = _make_client(monkeypatch)

    async def _held_back(_request):
        return caller == "keyless"

    monkeypatch.setattr(routes_module, "_keyless_caller_held_back", _held_back)
    if caller == "inference_key":
        monkeypatch.setattr(
            load_policy, "current_load_policy", lambda: load_policy.LoadPolicy.NEVER
        )
    monkeypatch.setattr(audio_voices, "get", lambda voice_id: voice_id == "voice1")
    resp = cli.post("/v1/audio/speech", json = {"input": "hi", "response_format": "wav", **extra})
    assert resp.status_code == status
    assert saved == []
    assert len(calls) == (status == 200)
