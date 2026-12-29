# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import io
import json
import wave

import httpx
import pytest
from websockets.exceptions import ConnectionClosedOK

from core.inference import openai_realtime_speech as realtime


@pytest.fixture
def socket(monkeypatch):
    class FakeSocket:
        def __init__(self):
            self.events = []
            self.sent = []
            self.closed = False

        def connect(self, url, **kwargs):
            self.url = url
            self.headers = kwargs["additional_headers"]
            self.proxy = kwargs["proxy"]
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            self.closed = True

        async def send(self, message):
            self.sent.append(json.loads(message))

        async def recv(self):
            if not self.events:
                await asyncio.Future()
            event = self.events.pop(0)
            if isinstance(event, Exception):
                raise event
            return json.dumps(event)

    fake = FakeSocket()
    monkeypatch.setattr(realtime, "_open_realtime_socket", fake.connect)
    return fake


def _synthesize(timeout = 1):
    return realtime.create_openai_realtime_speech(
        "Hello. What time is it?",
        "coral",
        1.25,
        "Use a warm voice.",
        {"Authorization": "Bearer test-key"},
        timeout,
    )


def test_realtime_speech_uses_requested_settings_and_returns_a_complete_wav(socket):
    socket.events = [
        {"type": "session.created"},
        {"type": "session.updated"},
        {"type": "response.output_audio.delta", "delta": "AQI="},
        {"type": "response.output_audio.delta", "delta": "AwQ="},
        {"type": "response.output_audio.done"},
        {"type": "response.done", "response": {"status": "completed"}},
    ]
    audio, media_type = asyncio.run(_synthesize())

    assert socket.url == "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini"
    assert socket.headers == {"Authorization": "Bearer test-key"}
    assert socket.proxy is True
    configure, message, generate = socket.sent
    assert configure["type"] == "session.update"
    assert configure["session"]["output_modalities"] == ["audio"]
    assert configure["session"]["audio"]["output"] == {
        "voice": "coral",
        "speed": 1.25,
        "format": {"type": "audio/pcm", "rate": 24000},
    }
    assert "verbatim" in configure["session"]["instructions"]
    assert "Use a warm voice." in configure["session"]["instructions"]
    assert message["type"] == "conversation.item.create"
    assert message["item"]["content"] == [{"type": "input_text", "text": "Hello. What time is it?"}]
    assert generate == {"type": "response.create"}
    assert media_type == "audio/wav" and socket.closed
    with wave.open(io.BytesIO(audio)) as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (1, 2, 24000)
        assert file.readframes(file.getnframes()) == b"\x01\x02\x03\x04"


@pytest.mark.parametrize(
    "events, error, message",
    [
        (
            [{"type": "error", "error": {"message": "Voice unavailable"}}],
            httpx.RequestError,
            "Voice unavailable",
        ),
        (
            [{"type": "response.done", "response": {"status": "incomplete"}}],
            httpx.RequestError,
            "incomplete",
        ),
        (
            [
                {
                    "type": "response.done",
                    "response": {
                        "status": "failed",
                        "status_details": {"error": {"message": "Rate limit reached"}},
                    },
                }
            ],
            httpx.RequestError,
            "'failed': Rate limit reached",
        ),
        (
            [{"type": "response.done", "response": {"status": "completed"}}],
            httpx.DecodingError,
            "missing or malformed PCM",
        ),
        (
            [{"type": "response.output_audio.delta", "delta": "?!"}],
            httpx.DecodingError,
            "malformed speech event",
        ),
        ([ConnectionClosedOK(None, None)], httpx.ConnectError, "connection closed"),
        (
            [ImportError("connecting through a SOCKS proxy requires python-socks")],
            httpx.ConnectError,
            "python-socks",
        ),
        ([], httpx.ReadTimeout, "timed out"),
    ],
)
def test_realtime_speech_errors_close_the_socket(socket, events, error, message):
    socket.events = events
    with pytest.raises(error, match = message):
        asyncio.run(_synthesize(timeout = 0.05))
    assert socket.closed


def test_cancelling_realtime_speech_closes_its_socket(socket):
    async def run():
        task = asyncio.create_task(_synthesize())
        while not socket.sent:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert socket.closed


def test_realtime_speech_timeout_applies_per_event_not_to_the_whole_clip(socket):
    events = [{"type": "session.created"}, {"type": "session.updated"}]
    events += [{"type": "response.output_audio.delta", "delta": "AQI="}] * 6
    events.append({"type": "response.done", "response": {"status": "completed"}})
    recv = socket.recv

    async def slow_recv():
        await asyncio.sleep(0.03)
        return await recv()

    socket.events = events
    socket.recv = slow_recv
    audio, _ = asyncio.run(_synthesize(timeout = 0.1))
    with wave.open(io.BytesIO(audio)) as file:
        assert file.getnframes() == 6


@pytest.mark.parametrize(
    "provider_type, base_url, model, expected",
    [
        ("openai", "https://api.openai.com/v1", "gpt-realtime-2.1-mini", True),
        ("openai", "https://api.openai.com/v1", "tts-1", False),
        ("custom", "https://api.openai.com/v1", "gpt-realtime-2.1-mini", False),
        ("openai", "https://example.openai.azure.com/openai/v1", "gpt-realtime-2.1-mini", False),
        ("openai", "http://api.openai.com/v1", "gpt-realtime-2.1-mini", False),
    ],
)
def test_only_direct_openai_connections_use_realtime_speech(
    provider_type, base_url, model, expected
):
    assert realtime.uses_openai_realtime_speech(provider_type, base_url, model) is expected


def test_managed_account_realtime_speech_ignores_environment_proxies(socket, monkeypatch):
    monkeypatch.setattr("utils.account_context.is_owner_context", lambda: False)
    socket.events = [{"type": "error", "error": {"message": "stop"}}]
    with pytest.raises(httpx.RequestError):
        asyncio.run(_synthesize())
    assert socket.proxy is None
