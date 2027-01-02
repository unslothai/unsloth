# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Injects the late data_received that the Windows proactor makes after shutdown."""

from __future__ import annotations

import ast
import asyncio
import http.client
import logging
import socket
import ssl
import threading
import time
import types
from pathlib import Path

import h11
import pytest
import uvicorn
from uvicorn.config import Config
from uvicorn.protocols.http.h11_impl import H11Protocol
from uvicorn.server import ServerState

from utils.uvicorn_h11_shutdown import uvicorn_http_protocol


REQUEST = b"GET /api/inference/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"


@pytest.fixture
def patched_protocol_class(monkeypatch):
    import uvicorn.protocols.http.auto as auto

    monkeypatch.setattr(auto, "AutoHTTPProtocol", H11Protocol)
    protocol_class = uvicorn_http_protocol()
    assert protocol_class != "auto"
    assert issubclass(protocol_class, H11Protocol)
    return protocol_class


class _FakeTransport(asyncio.Transport):
    def __init__(self):
        super().__init__()
        self.chunks = []
        self.closing = False

    def write(self, data):
        self.chunks.append(bytes(data))

    def close(self):
        self.closing = True

    def is_closing(self):
        return self.closing

    def get_extra_info(
        self,
        name,
        default = None,
    ):
        if name == "sockname":
            return ("127.0.0.1", 8000)
        if name == "peername":
            return ("127.0.0.1", 54321)
        return default

    def pause_reading(self):
        pass

    def resume_reading(self):
        pass


async def _app(scope, receive, send):
    assert scope["type"] == "http"
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain")],
        }
    )
    await send({"type": "http.response.body", "body": b"ok"})


def _build_protocol(protocol_class):
    config = Config(app = _app, access_log = False)
    config.load()
    return protocol_class(
        config = config,
        server_state = ServerState(),
        app_state = {},
    )


async def _serve_one_request(protocol_class):
    protocol = _build_protocol(protocol_class)
    transport = _FakeTransport()
    protocol.connection_made(transport)

    protocol.data_received(REQUEST)
    for _ in range(100):
        await asyncio.sleep(0)
        if protocol.cycle is not None and protocol.cycle.response_complete:
            break
    assert protocol.cycle is not None and protocol.cycle.response_complete
    return protocol, transport


async def _serve_then_shutdown_then_poll(protocol_class):
    protocol, transport = await _serve_one_request(protocol_class)

    protocol.shutdown()
    assert protocol.conn.our_state is h11.CLOSED

    protocol.data_received(REQUEST)
    return protocol, transport


def test_late_poll_after_shutdown_is_dropped(patched_protocol_class, caplog):
    with caplog.at_level(logging.WARNING, logger = "uvicorn.error"):
        protocol, transport = asyncio.run(_serve_then_shutdown_then_poll(patched_protocol_class))

    assert protocol.conn.our_state is h11.CLOSED
    assert b"400" not in b"".join(transport.chunks)
    assert "Invalid HTTP request received." not in caplog.text


def test_unpatched_h11_protocol_still_raises():
    """Pin the upstream behaviour the fix works around, so the test cannot go vacuous."""
    with pytest.raises(h11.LocalProtocolError) as excinfo:
        asyncio.run(_serve_then_shutdown_then_poll(H11Protocol))
    assert "state=CLOSED" in str(excinfo.value)


def test_live_connection_still_parses_normally(patched_protocol_class):
    _protocol, transport = asyncio.run(_serve_one_request(patched_protocol_class))
    assert b"200 OK" in b"".join(transport.chunks)


@pytest.mark.parametrize(
    "name, raw",
    [
        ("bad_request_line", b"GET\r\n\r\n"),
        ("bad_header_no_colon", b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nNoColonHere\r\n\r\n"),
        (
            "invalid_content_length",
            b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: notanumber\r\n\r\n",
        ),
        (
            "duplicate_content_length",
            b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabc",
        ),
        (
            "invalid_chunked",
            b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n",
        ),
    ],
)
def test_malformed_request_still_gets_400(patched_protocol_class, name, raw):
    seen_states = []

    class _Recording(patched_protocol_class):
        def data_received(self, data):
            seen_states.append(self.conn.our_state)
            super().data_received(data)

    async def _drive():
        protocol = _build_protocol(_Recording)
        transport = _FakeTransport()
        protocol.connection_made(transport)
        protocol.data_received(raw)
        for _ in range(100):
            await asyncio.sleep(0)
        return protocol, transport

    protocol, transport = asyncio.run(_drive())

    assert seen_states and all(
        state not in (h11.MUST_CLOSE, h11.CLOSED, h11.ERROR) for state in seen_states
    ), f"{name}: guard would have fired on a live connection, states = {seen_states}"
    assert protocol.conn.their_state is h11.ERROR
    assert b"400 Bad Request" in b"".join(transport.chunks), name


async def _reject_then_poll(protocol_class):
    protocol = _build_protocol(protocol_class)
    transport = _FakeTransport()
    protocol.connection_made(transport)

    protocol.data_received(b"GET\r\n\r\n")
    await asyncio.sleep(0)
    assert b"400 Bad Request" in b"".join(transport.chunks)
    # send_400_response() closes without ConnectionClosed, so h11 parks at MUST_CLOSE.
    assert protocol.conn.our_state is h11.MUST_CLOSE

    protocol.data_received(REQUEST)
    return protocol, transport


def test_late_read_after_a_400_is_dropped(patched_protocol_class):
    protocol, _transport = asyncio.run(_reject_then_poll(patched_protocol_class))
    assert protocol.conn.our_state is h11.MUST_CLOSE


def test_unpatched_h11_protocol_raises_after_a_400_too():
    with pytest.raises(h11.LocalProtocolError) as excinfo:
        asyncio.run(_reject_then_poll(H11Protocol))
    assert "state=MUST_CLOSE" in str(excinfo.value)


def test_httptools_choice_is_left_alone(monkeypatch):
    import uvicorn.protocols.http.auto as auto

    class _NotH11:
        pass

    monkeypatch.setattr(auto, "AutoHTTPProtocol", _NotH11)
    assert uvicorn_http_protocol() == "auto"


def test_run_server_passes_the_protocol_to_uvicorn_config():
    """AST-only check, because importing run.py drags in torch and the whole app."""
    source = (Path(__file__).resolve().parents[1] / "run.py").read_text(encoding = "utf-8")
    tree = ast.parse(source)

    wired = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name != "dict":
            continue
        for keyword in node.keywords:
            if keyword.arg != "http":
                continue
            value = keyword.value
            if (
                isinstance(value, ast.Call)
                and getattr(value.func, "id", "") == "uvicorn_http_protocol"
            ):
                wired = True
    assert wired, "run_server must build uvicorn.Config with http = uvicorn_http_protocol()"


def _served(config):
    """A running server of these settings, and the address it listens on."""
    server = uvicorn.Server(config)
    sock = socket.create_server(("127.0.0.1", 0))
    thread = threading.Thread(target = server.run, args = ([sock],), daemon = True)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.01)
    return server, thread, sock.getsockname()


async def _hello(scope, receive, send):
    await send(
        {"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]}
    )
    await send({"type": "http.response.body", "body": b"ok"})


def test_a_connection_outlives_a_pause_of_five_seconds():
    """uvicorn's own 5 s closes it just as a script with such a pause sends its next request."""
    import lan_access

    server, thread, (host, port) = _served(lan_access._listener_config(_hello, "127.0.0.1", 0))
    connection = http.client.HTTPConnection(host, port, timeout = 10)
    try:
        for pause in (6, 0):
            connection.request("GET", "/")
            # http.client opens no second connection by itself: a closed one fails here.
            assert connection.getresponse().read() == b"ok"
            assert connection.sock is not None
            time.sleep(pause)
        # The idle connection does not hold the server back when it stops.
        began = time.monotonic()
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive() and time.monotonic() - began < 3
    finally:
        server.should_exit = True
        connection.close()


def test_an_idle_https_client_does_not_delay_the_stop(tmp_path, patched_protocol_class):
    """It never reads the close_notify, so asyncio alone waits 30 s for its answer."""
    import lan_access
    from test_studio_tls import _write_pair
    from utils.studio_tls import StudioTLS

    async def app(scope, receive, send):
        await _hello(scope, receive, send)

    app.state = types.SimpleNamespace(studio_tls = StudioTLS(*map(str, _write_pair(tmp_path))))
    server, thread, (host, port) = _served(lan_access._listener_config(app, "127.0.0.1", 0))
    connection = http.client.HTTPSConnection(
        host, port, timeout = 10, context = ssl._create_unverified_context()
    )
    try:
        connection.request("GET", "/")
        assert connection.getresponse().read() == b"ok"
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive()
    finally:
        server.should_exit = True
        connection.close()


@pytest.mark.parametrize("path", ["run.py", "hub/modelscope/router.py"])
def test_the_other_servers_keep_connections_as_long(path):
    """AST-only, as above."""
    source = (Path(__file__).resolve().parents[1] / path).read_text(encoding = "utf-8")
    values = [
        getattr(node.value, "id", None)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.keyword) and node.arg == "timeout_keep_alive"
    ]
    assert values == ["KEEP_ALIVE_S"]
