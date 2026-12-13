# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import socket
import threading

import pytest

from core.inference import stt_live
from core.inference.stt_live import LiveTranscript, LiveTranscriptError


def _runtime(reply_after_audio):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    seen = {"audio": b""}

    def serve():
        conn, _ = listener.accept()
        reader = conn.makefile("rb")
        seen["request"] = reader.readline().decode()
        while reader.readline().strip():
            pass
        conn.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
        )
        while True:
            size = int(reader.readline().strip() or b"0", 16)
            if size == 0:
                break
            seen["audio"] += reader.read(size)
            reader.readline()
            for line in reply_after_audio(seen["audio"], False):
                conn.sendall(line)
        for line in reply_after_audio(seen["audio"], True):
            conn.sendall(line)
        conn.close()

    threading.Thread(target = serve, daemon = True).start()
    return listener.getsockname()[1], seen


def test_words_arrive_while_audio_is_still_being_sent():
    def reply(audio, ended):
        if ended:
            return [
                b'data: {"type":"transcript.text.done","text":"Hello there."}\n\n',
                b"data: [DONE]\n\n",
            ]
        return (
            [b'data: {"type":"transcript.text.delta","delta":"Hello"}\n\n']
            if len(audio) == 4
            else []
        )

    port, seen = _runtime(reply)
    session = LiveTranscript(port, "studio-1", 16000, "en")
    events = session.events()
    session.feed(b"\x01\x00\x02\x00")
    assert next(events) == {"type": "delta", "text": "Hello"}
    session.feed(b"\x03\x00")
    session.finish()
    assert list(events) == [{"type": "done", "text": "Hello there."}]
    assert seen["audio"] == b"\x01\x00\x02\x00\x03\x00"
    assert "model=studio-1" in seen["request"] and "sample_rate=16000" in seen["request"]
    assert "language=en" in seen["request"] and "sample_format=s16le" in seen["request"]
    with pytest.raises(LiveTranscriptError):
        session.feed(b"\x00\x00")
    session.close()


def test_a_session_the_runtime_gives_up_on_is_an_error_not_an_empty_transcript():
    port, _ = _runtime(
        lambda audio, ended: [b'data: {"type":"error","error":{"message":"needs 16 kHz"}}\n\n']
        if ended
        else []
    )
    session = LiveTranscript(port, "studio-1", 48000)
    session.finish()
    with pytest.raises(LiveTranscriptError, match = "needs 16 kHz"):
        list(session.events())
    session.close()


def test_the_runtime_s_own_spec_says_which_models_transcribe_live(monkeypatch):
    specs = {
        "nemotron_asr": {"tasks": ["asr"], "modes": ["offline", "streaming"]},
        "canary_asr": {"tasks": ["asr"], "modes": ["offline"]},
        "voxcpm2": {"tasks": ["tts"], "modes": ["offline", "streaming"]},
    }
    monkeypatch.setattr("core.inference.audio_cpp_models.runtime_spec", specs.get)
    assert stt_live.family_streams("nemotron_asr")
    assert not stt_live.family_streams("canary_asr")
    assert not stt_live.family_streams("voxcpm2")
    assert not stt_live.family_streams("unknown")


@pytest.mark.parametrize(
    ("raised", "status"),
    [("unsupported", 409), ("not_downloaded", 503), ("busy", 503)],
)
def test_opening_live_refuses_for_good_only_a_model_that_cannot_stream(monkeypatch, raised, status):
    """The page stops asking a model that answers 409: one still downloading must not answer it."""
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException

    from core.inference.stt_audiocpp_sidecar import SttLiveUnsupportedError
    from core.inference.stt_sidecar import SttModelBusyError, SttModelNotDownloadedError
    from routes import inference

    errors = {
        "unsupported": SttLiveUnsupportedError("does not transcribe live"),
        "not_downloaded": SttModelNotDownloadedError("not downloaded yet"),
        "busy": SttModelBusyError("another live session holds the model"),
    }

    def open_live(*_args):
        raise errors[raised]

    monkeypatch.setattr(inference.account_access, "managed_account", lambda: False)
    monkeypatch.setattr(inference, "_resolve_serving_stt_engine", lambda engine: "audiocpp")
    monkeypatch.setattr(
        inference, "_stt_sidecar_for", lambda engine: SimpleNamespace(open_live = open_live)
    )
    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            inference.stt_live_open(
                SimpleNamespace(),
                model = "m",
                engine = None,
                sample_rate = 16000,
                language = None,
                current_subject = "user",
            )
        )
    assert refused.value.status_code == status


def test_dropping_a_live_session_answers_once_the_sidecar_has_let_it_go(monkeypatch):
    """A fallback transcription right after the DELETE must not find the model busy."""
    import asyncio
    import threading
    import time

    from routes import inference

    released = threading.Event()
    closed = []

    class Session:
        def close(self):
            closed.append(True)
            threading.Timer(0.2, released.set).start()

    monkeypatch.setitem(inference._live_stt_sessions, "s1", (Session(), "me", released))
    began = time.monotonic()
    asyncio.run(inference.stt_live_drop("s1", current_subject = "me"))
    assert closed and released.is_set()
    assert time.monotonic() - began >= 0.15


def test_another_account_cannot_drop_a_live_session(monkeypatch):
    import asyncio
    import threading

    from routes import inference

    closed = []

    class Session:
        def close(self):
            closed.append(True)

    monkeypatch.setitem(inference._live_stt_sessions, "s1", (Session(), "me", threading.Event()))
    asyncio.run(inference.stt_live_drop("s1", current_subject = "someone-else"))
    assert closed == []


def test_a_finished_live_session_stays_findable_until_the_sidecar_has_let_it_go(monkeypatch):
    """A DELETE racing the pump's exit must still find the session and wait for its release."""
    import asyncio
    import threading
    from types import SimpleNamespace

    from routes import inference

    seen = {}
    done = threading.Event()

    class Session:
        def events(self):
            return iter(())

        def close(self):
            pass

    def close_live(session):
        sid = next(k for k, v in inference._live_stt_sessions.items() if v[0] is session)
        seen["held_during_close"] = True
        seen["released_before_close"] = inference._live_stt_sessions[sid][2].is_set()
        done.set()

    sidecar = SimpleNamespace(
        open_live = lambda *_args: Session(), close_live = close_live, loaded_model = None
    )
    monkeypatch.setattr(inference.account_access, "managed_account", lambda: False)
    monkeypatch.setattr(inference, "_resolve_serving_stt_engine", lambda engine: "audiocpp")
    monkeypatch.setattr(inference, "_stt_sidecar_for", lambda engine: sidecar)
    asyncio.run(
        inference.stt_live_open(
            SimpleNamespace(),
            model = "m",
            engine = None,
            sample_rate = 16000,
            language = None,
            current_subject = "user",
        )
    )
    assert done.wait(5)
    assert seen == {"held_during_close": True, "released_before_close": False}
