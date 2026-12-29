# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import socketserver
import threading
import time
import urllib.request

import pytest

from core.inference import tools

_HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 12\r\n\r\n"


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(tools, "_SEARCH_READ_TIMEOUT", 1)
    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["127.0.0.1"])
    )
    monkeypatch.setattr(urllib.request, "getproxies", dict)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: False)
    release = threading.Event()

    class Handler(socketserver.StreamRequestHandler):
        timeout = 5

        def handle(self):
            if self.server.answer:
                self.server.answer(self.request, self.rfile.readline())
            release.wait(30)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:

        def start(answer = None):
            server.answer = answer
            return server.server_address[1]

        thread = threading.Thread(target = server.serve_forever, args = (0.05,))
        thread.start()
        try:
            yield start
        finally:
            release.set()
            server.shutdown()
            thread.join()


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
    proxy = f"http://127.0.0.1:{serve()}"
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {scheme: proxy})
    _gives_up(f"{scheme}://silent.example/")


def test_a_page_that_goes_silent_halfway_is_given_up_early(serve):
    _gives_up(
        f"http://silent.example:{serve(lambda connection, _: connection.sendall(_HEAD + b'half'))}/"
    )


def test_a_redirect_to_a_silent_page_is_given_up_early(serve):
    paths = []

    def answer(connection, request):
        paths.append(request.split()[1])
        if paths[-1] == b"/start":
            connection.sendall(
                b"HTTP/1.1 302 Found\r\nLocation: /silent\r\nContent-Length: 0\r\n\r\n"
            )

    _gives_up(f"http://silent.example:{serve(answer)}/start")
    assert paths == [b"/start", b"/silent"]


def test_a_slow_page_that_keeps_sending_is_read_to_the_end(serve):
    def trickle(connection, _request):
        connection.sendall(_HEAD)
        for byte in b"slow but all":
            time.sleep(0.2)
            connection.sendall(bytes([byte]))

    url = f"http://slow.example:{serve(trickle)}/"
    assert tools._fetch_page_text(url, timeout = 20) == "slow but all"
