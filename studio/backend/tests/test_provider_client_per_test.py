# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from core.inference import external_provider
from utils import managed_provider_url_settings
from utils.account_context import AccountContext, bind_account, reset_account

pytestmark = pytest.mark.xdist_group("provider_client_per_test")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_args):
        pass


@pytest.fixture(scope = "module")
def url():
    # Module scope on purpose: a stale connection is only reused for the same origin, so every test hits this server.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


def _managed_client():
    token = bind_account(AccountContext("c" * 32, "carol"))
    try:
        return external_provider._client()
    finally:
        reset_account(token)


@pytest.mark.parametrize("name", ["_http_client", "_loopback_http_client", "managed"])
@pytest.mark.parametrize("turn", ["first", "second"])
def test_a_request_works_after_a_test_that_left_its_connection_open(monkeypatch, url, name, turn):
    monkeypatch.setattr(
        managed_provider_url_settings, "get_managed_private_provider_urls_allowed", lambda: True
    )
    client = _managed_client() if name == "managed" else getattr(external_provider, name)
    assert asyncio.run(client.get(url)).text == "ok"


@pytest.mark.parametrize("turn", ["first", "second"])
def test_a_new_client_keeps_nothing_the_last_test_patched(monkeypatch, url, turn):
    client = external_provider._http_client
    assert isinstance(client, httpx.AsyncClient)
    assert asyncio.run(client.get(url)).text == "ok"
    monkeypatch.setattr(httpx, "AsyncClient", lambda *_args, **_kwargs: None)
