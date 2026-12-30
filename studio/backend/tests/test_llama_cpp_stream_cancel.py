# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import os
import socket
import sys
import threading
import time

import httpx
import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from core.inference import llama_cpp
from core.inference.llama_cpp import LlamaCppBackend, _LlamaStreamCancelled


def _backend_stub() -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process = object()
    backend._healthy = True
    backend._port = 48848
    backend._effective_context_length = 4096
    backend._supports_reasoning = False
    backend._reasoning_always_on = False
    backend._reasoning_style = "enable_thinking"
    backend._supports_preserve_thinking = False
    return backend


def test_stream_cancel_uses_internal_exception_not_generator_exit():
    class FakeResponse:
        status_code = 200

        def close(self):
            pass

    class FakeStream:
        def __enter__(self):
            return FakeResponse()

        def __exit__(self, *_args):
            return False

    class FakeClient:
        def stream(self, *_args, **_kwargs):
            return FakeStream()

    cancel_event = threading.Event()

    with pytest.raises(Exception) as exc_info:
        with LlamaCppBackend._stream_with_retry(
            FakeClient(),
            "http://llama.test/v1/chat/completions",
            {},
            cancel_event,
        ):
            cancel_event.set()
            raise httpx.ReadError("client closed")

    assert exc_info.type is _LlamaStreamCancelled
    assert not issubclass(exc_info.type, GeneratorExit)


def test_generate_chat_completion_swallows_internal_stream_cancel(monkeypatch):
    backend = _backend_stub()

    @contextlib.contextmanager
    def fake_open_stream(*_args, **_kwargs):
        raise _LlamaStreamCancelled

    monkeypatch.setattr(backend, "_open_stream", fake_open_stream)

    chunks = list(
        backend.generate_chat_completion(
            [{"role": "user", "content": "hi"}],
            cancel_event = threading.Event(),
        )
    )

    assert chunks == []


class _StallUpstream:
    """Raw HTTP/1.1 server that sends one SSE chunk, then goes silent, so the client's next read blocks."""

    def __init__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target = self._serve, daemon = True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout = 5)

    def _serve(self) -> None:
        try:
            conn, _ = self._sock.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(5)
            try:
                buf = b""
                while b"\r\n\r\n" not in buf:
                    data = conn.recv(4096)
                    if not data:
                        return
                    buf += data
                head, _, body = buf.partition(b"\r\n\r\n")
                content_length = 0
                for line in head.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        content_length = int(line.split(b":", 1)[1].strip())
                        break
                while len(body) < content_length:
                    data = conn.recv(4096)
                    if not data:
                        break
                    body += data
            except OSError:
                return
            conn.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"\r\n"
            )
            chunk = b"data: hello\n\n"
            conn.sendall(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            while not self._stop.wait(timeout = 0.05):
                try:
                    conn.settimeout(0.05)
                    if conn.recv(1) == b"":
                        return
                except socket.timeout:
                    continue
                except OSError:
                    return


def test_streams_reuse_ssl_setup_without_sharing_connections(monkeypatch):
    backend = LlamaCppBackend(manages_processes = False)

    def repeated_ssl_setup(*_args, **_kwargs):
        pytest.fail("A later loopback request must not reload CA certificates")

    with _StallUpstream() as first_server, _StallUpstream() as second_server:
        with backend._open_stream(first_server.url, {}, None) as (first, _):
            assert next(first.iter_text()) == "data: hello\n\n"
            monkeypatch.setattr(llama_cpp.ssl, "create_default_context", repeated_ssl_setup)
            with backend._open_stream(second_server.url, {}, None) as (second, _):
                assert next(second.iter_text()) == "data: hello\n\n"
                assert first.extensions["network_stream"] is not second.extensions["network_stream"]
            assert second.is_closed
            assert not first.is_closed
        assert first.is_closed


def test_route_upstream_clients_reuse_ssl_setup(monkeypatch):
    import asyncio

    from routes.inference import _cancelable_nonstreaming_client

    llama_cpp._local_ssl_context()

    def repeated_ssl_setup(*_args, **_kwargs):
        pytest.fail("A passthrough request must not reload CA certificates")

    monkeypatch.setattr(llama_cpp.ssl, "create_default_context", repeated_ssl_setup)
    first, second = _cancelable_nonstreaming_client(), _cancelable_nonstreaming_client()
    assert first is not second
    asyncio.run(first.aclose())
    asyncio.run(second.aclose())


def test_cancel_interrupts_a_read_blocked_on_a_mid_stream_stall(monkeypatch):
    # The reader is parked in recv(); the watcher must shut the socket down to wake it.
    monkeypatch.setattr(llama_cpp, "_DEFAULT_FIRST_TOKEN_TIMEOUT_S", 30)
    with _StallUpstream() as server:
        backend = LlamaCppBackend(manages_processes = False)
        cancel_event = threading.Event()

        def _cancel_soon():
            time.sleep(0.3)
            cancel_event.set()

        started = time.monotonic()
        with pytest.raises(_LlamaStreamCancelled):
            with backend._open_stream(server.url, {}, cancel_event) as (response, _):
                chunks = response.iter_text()
                assert next(chunks) == "data: hello\n\n"
                threading.Thread(target = _cancel_soon, daemon = True).start()
                for _chunk in chunks:
                    pass
        elapsed = time.monotonic() - started

    assert elapsed < 10, f"cancel took {elapsed:.1f}s; the blocked read was not interrupted"


def test_cancel_before_headers_keeps_the_descriptor_until_the_reader_returns(monkeypatch):
    cancel = threading.Event()
    interrupted = threading.Event()
    shutdown = LlamaCppBackend._shutdown_active_httpx_sockets
    recv = socket.socket.recv
    readers = []

    def interrupt(client):
        result = shutdown(client)
        interrupted.set()
        return result

    def read(sock, *args):
        if sock.getpeername() != server.getsockname():
            return recv(sock, *args)
        readers.append(sock)
        cancel.set()
        assert interrupted.wait(5)
        assert (sock.fileno() == -1) == (sys.platform == "win32")
        return recv(sock, *args)

    with socket.create_server(("127.0.0.1", 0)) as server, httpx.Client(trust_env = False) as client:
        monkeypatch.setattr(LlamaCppBackend, "_shutdown_active_httpx_sockets", interrupt)
        monkeypatch.setattr(socket.socket, "recv", read)
        url = f"http://127.0.0.1:{server.getsockname()[1]}/v1/chat/completions"
        started = time.monotonic()
        with pytest.raises(_LlamaStreamCancelled):
            with LlamaCppBackend._stream_with_retry(
                client, url, {}, cancel, first_token_deadline = started + 10
            ):
                pytest.fail("no response headers were sent")
        assert time.monotonic() - started < 5
    assert len(readers) == 1 and readers[0].fileno() == -1
