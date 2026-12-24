# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Provider clients carry no connection from one test to the next (conftest._forget_provider_connections).

Studio keeps one client for its one event loop. Tests run a loop each: a kept connection belongs to a closed loop, and
the request that retires it fails with "Event loop is closed" in a test that has nothing to do with it.
"""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.inference import external_provider


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_args):
        pass


@pytest.mark.xdist_group("provider_client_per_test")
@pytest.mark.parametrize("name", ["_http_client", "_loopback_http_client"])
@pytest.mark.parametrize("turn", ["first", "second"])
def test_a_request_works_after_a_test_that_left_its_connection_open(monkeypatch, name, turn):
    monkeypatch.setenv("NO_PROXY", "*")
    client = getattr(external_provider, name)
    assert not client._transport._pool.connections
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        assert asyncio.run(client.get(url)).text == "ok"
    finally:
        server.shutdown()
        server.server_close()
    # Left open on purpose: the second turn must not see it.
    assert client._transport._pool.connections
