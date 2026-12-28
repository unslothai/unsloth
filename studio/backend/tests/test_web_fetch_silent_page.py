# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import socket
import threading
import time

import pytest

from core.inference import tools

_HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 12\r\n\r\n"


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(tools, "_SEARCH_READ_TIMEOUT", 1)
    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["127.0.0.1"])
    )
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising = False)
        monkeypatch.delenv(name.upper(), raising = False)
    release = threading.Event()
    listeners = []

    def start(answer = lambda connection, request: None):
        listener = socket.create_server(("127.0.0.1", 0))
        listeners.append(listener)

        def handle(connection):
            with connection:
                answer(connection, connection.recv(65536))
                release.wait(30)

        def run():
            while True:
                try:
                    connection, _ = listener.accept()
                except OSError:
                    return
                threading.Thread(target = handle, args = (connection,), daemon = True).start()

        threading.Thread(target = run, daemon = True).start()
        return listener.getsockname()[1]

    yield start
    release.set()
    for listener in listeners:
        listener.close()


def _gives_up(url):
    start = time.monotonic()
    result = tools._fetch_page_text(url, timeout = 20)
    assert result.startswith("Failed to fetch URL:") and "timed out" in result
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_a_page_that_never_answers_is_given_up_early(serve, scheme):
    _gives_up(f"{scheme}://silent.example:{serve()}/")


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_a_page_that_never_answers_through_a_proxy_is_given_up_early(serve, monkeypatch, scheme):
    monkeypatch.setenv(f"{scheme}_proxy", f"http://127.0.0.1:{serve()}")
    _gives_up(f"{scheme}://silent.example/")


def test_a_page_that_goes_silent_halfway_is_given_up_early(serve):
    _gives_up(
        f"http://silent.example:{serve(lambda connection, _: connection.sendall(_HEAD + b'half'))}/"
    )


def test_a_redirect_to_a_silent_page_is_given_up_early(serve):
    def answer(connection, request):
        if request.startswith(b"GET /start "):
            connection.sendall(
                b"HTTP/1.1 302 Found\r\nLocation: /silent\r\nContent-Length: 0\r\n\r\n"
            )

    _gives_up(f"http://silent.example:{serve(answer)}/start")


def test_a_slow_page_that_keeps_sending_is_read_to_the_end(serve):
    def trickle(connection, _request):
        connection.sendall(_HEAD)
        for byte in b"slow but all":
            time.sleep(0.2)
            connection.sendall(bytes([byte]))

    url = f"http://slow.example:{serve(trickle)}/"
    assert tools._fetch_page_text(url, timeout = 20) == "slow but all"
