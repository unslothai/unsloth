# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import os
import socket
import sys
import threading
import time
from types import SimpleNamespace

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


@contextlib.contextmanager
def _reading_the_prompt():
    """A server that takes requests and never answers."""
    with socket.create_server(("127.0.0.1", 0), backlog = 128) as server:

        def _hold(conn):
            with conn, contextlib.suppress(OSError):
                while conn.recv(65536):
                    pass

        def _accept():
            with contextlib.suppress(OSError):
                while True:
                    conn, _ = server.accept()
                    threading.Thread(target = _hold, args = (conn,), daemon = True).start()

        threading.Thread(target = _accept, daemon = True).start()
        yield f"http://127.0.0.1:{server.getsockname()[1]}/v1/chat/completions"


@pytest.mark.skipif(sys.platform == "win32", reason = "a parked Winsock recv cannot be woken")
def test_cancel_while_the_prompt_is_read_ends_every_request_in_a_busy_process():
    ended = []
    stop = threading.Event()

    def _reuse_descriptors():
        held = []
        while not stop.is_set():
            held.append(socket.socketpair())
            if len(held) > 20:
                for end in held.pop(0):
                    end.close()
            time.sleep(0.0005)
        for pair in held:
            for end in pair:
                end.close()

    def _cancelled_request(url, delay):
        cancel_event = threading.Event()
        threading.Timer(delay, cancel_event.set).start()
        with httpx.Client(trust_env = False) as client:
            with contextlib.suppress(_LlamaStreamCancelled):
                with LlamaCppBackend._stream_with_retry(client, url, {}, cancel_event):
                    pass
        ended.append(delay)

    others = [threading.Thread(target = _reuse_descriptors, daemon = True) for _ in range(2)]
    with _reading_the_prompt() as url:
        requests = [
            threading.Thread(target = _cancelled_request, args = (url, i * 0.01), daemon = True)
            for i in range(60)
        ]
        for thread in others + requests:
            thread.start()
        deadline = time.monotonic() + 15
        for thread in requests:
            thread.join(max(0, deadline - time.monotonic()))
        stop.set()
        for thread in others:
            thread.join(5)

    assert len(ended) == len(requests)


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows still closes the client")
def test_cancel_leaves_closing_the_socket_to_the_reader():
    ours, server = socket.socketpair()
    with ours, server, httpx.Client(trust_env = False) as client:
        stream = SimpleNamespace(_sock = ours)
        connection = SimpleNamespace(
            _connection = SimpleNamespace(_network_stream = stream), close = ours.close
        )
        client._transport._pool._connections.append(connection)

        LlamaCppBackend._shutdown_active_httpx_sockets(client)

        server.settimeout(5)
        assert server.recv(1) == b""
        assert ours.fileno() != -1
        client._transport._pool._connections.clear()
