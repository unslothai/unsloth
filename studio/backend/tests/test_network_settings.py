# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request

import httpx
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

_BACKEND_DIR = Path(__file__).resolve().parent.parent
for _path in (str(_BACKEND_DIR), str(_BACKEND_DIR.parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import prebuilt_core as core
import routes.network_settings as routes
from utils import network_settings as net
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

SECRET = "p@ss/w:rd"
SECRET_URL = "http://han:p%40ss%2Fw%3Ard@proxy.example.com:8080"


def _forget_clients():
    urllib.request.install_opener(None)
    net._drop_hub_client()
    provider = sys.modules.get("core.inference.external_provider")
    if provider is not None:
        provider.rebuild_shared_http_client()


@pytest.fixture(autouse = True)
def clean_env(monkeypatch):
    for name in net._CAPTURED_ENV:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(net, "_inherited_env", None)
    monkeypatch.setattr(net, "_refresh_failed", False)
    monkeypatch.setattr(net, "_stale_server", None)
    _forget_clients()
    yield
    for name in net._CAPTURED_ENV:
        os.environ.pop(name, None)
    _forget_clients()


@pytest.fixture
def serve():
    running = []

    def start(status = 200):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.seen.append((self.path, self.headers.get("Proxy-Authorization")))
                self.send_response(self.server.status)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def do_CONNECT(self):
                self.server.seen.append((self.path, self.headers.get("Proxy-Authorization")))
                self.send_error(self.server.status if self.server.status >= 400 else 502)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.seen, server.status = [], status
        server.url = f"http://127.0.0.1:{server.server_port}"
        threading.Thread(target = server.serve_forever, args = (0.01,), daemon = True).start()
        running.append(server)
        return server

    yield start
    for server in running:
        server.shutdown()
        server.server_close()


def client(account = OWNER, via_api_key = False):
    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app = FastAPI()
    app.include_router(routes.router, prefix = "/api/settings/network")
    app.dependency_overrides[routes.get_current_subject] = subject
    app.dependency_overrides[routes.authenticated_via_api_key] = lambda: via_api_key
    return TestClient(app)


def env():
    return {name: os.environ.get(name) for name in net._CAPTURED_ENV}


def custom(url, bypass = ()):
    return net.update_network_settings(
        {"proxy_mode": "custom", "proxy_url": url, "proxy_bypass": list(bypass)}
    )


def test_defaults_change_nothing(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://corp:3128")
    monkeypatch.setenv("no_proxy", ".corp")
    monkeypatch.setenv("ALL_PROXY", "")
    before = dict(os.environ)
    net.apply_network_settings()
    assert dict(os.environ) == before
    assert net.describe_network_settings() == {
        "proxy_mode": "system",
        "proxy_url": "",
        "proxy_bypass": [],
        "inherited_proxy": True,
        "restart_required": False,
    }


def test_each_mode_sets_clears_and_restores_the_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://corp:3128")
    monkeypatch.setenv("NO_PROXY", "intranet.corp")
    net.apply_network_settings()
    inherited = env()

    custom(SECRET_URL, ["*.corp.example", "10.0.0.5", "10.0.0.5", " NAS "])
    assert {os.environ[name] for name in net._PROXY_ENV} == {SECRET_URL}
    bypass = "localhost,127.0.0.1,::1,.corp.example,10.0.0.5,nas"
    assert {os.environ[name] for name in net._NO_PROXY_ENV} == {bypass}

    net.update_network_settings({"proxy_mode": "none"})
    assert not any(name in os.environ for name in net._PROXY_ENV)
    assert {os.environ[name] for name in net._NO_PROXY_ENV} == {"*"}

    shown = net.update_network_settings({"proxy_mode": "system"})
    assert env() == inherited
    assert shown["inherited_proxy"] is True
    assert shown["proxy_bypass"] == [".corp.example", "10.0.0.5", "nas"]


def _fetchers():
    from huggingface_hub.utils import get_session
    return {
        "urllib": lambda url: urllib.request.urlopen(url, timeout = 5).read(),
        "engines": lambda url: core._URL_OPENER.open(url, timeout = 5).read(),
        "requests": lambda url: requests.get(url, timeout = 5).content,
        "httpx": lambda url: httpx.get(url, timeout = 5).content,
        "hub": lambda url: get_session().get(url, timeout = 5).content,
    }


@pytest.mark.parametrize("name", ["urllib", "engines", "requests", "httpx", "hub"])
def test_requests_follow_the_proxy_and_none_does_not(serve, name):
    proxy, second, local = serve(), serve(), serve()
    fetch = _fetchers()[name]
    net.apply_network_settings()
    assert fetch(local.url) == b"ok"

    custom(proxy.url.replace("//", "//han:s3cret@"))
    assert fetch("http://hub.invalid/file") == b"ok"
    path, authorization = proxy.seen.pop()
    assert path == "http://hub.invalid/file"
    assert authorization == "Basic aGFuOnMzY3JldA=="

    assert fetch(local.url + "/direct") == b"ok"
    assert fetch(f"http://localhost:{local.server_port}/named") == b"ok"
    assert [path for path, _ in local.seen] == ["/", "/direct", "/named"]
    assert not proxy.seen

    custom(second.url)
    assert fetch("http://hub.invalid/again") == b"ok"
    assert len(second.seen) == 1 and not proxy.seen

    net.update_network_settings({"proxy_mode": "none"})
    with pytest.raises(Exception):
        fetch("http://hub.invalid/blocked")
    assert fetch(local.url) == b"ok"
    assert len(second.seen) == 1 and not proxy.seen


@pytest.mark.parametrize("name", ["urllib", "engines", "downloads"])
def test_ipv6_bypass_uses_the_destination_host(monkeypatch, name):
    from utils.auth_safe import auth_safe_open

    custom("http://proxy.example:3128", ["[2001:db8::1]"])
    fetch = (
        (lambda url: auth_safe_open(url, timeout = 5)) if name == "downloads" else _fetchers()[name]
    )

    def record(_self, request):
        raise RuntimeError(request.host)

    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", record)
    for host, expected in (
        ("[::1]", "[::1]:8080"),
        ("[2001:db8::1]", "[2001:db8::1]:8080"),
        ("[2001:db8::2]", "proxy.example:3128"),
    ):
        url = f"http://{host}:8080/"
        with pytest.raises(RuntimeError) as error:
            fetch(url)
        assert str(error.value) == expected


def test_the_password_is_sealed_masked_and_never_logged(caplog):
    from storage.studio_db import get_app_setting

    caplog.set_level(logging.DEBUG)
    http = client()
    body = {"proxy_mode": "custom", "proxy_url": f"http://han:{SECRET}@proxy.example.com:8080"}
    refused = http.put("/api/settings/network", json = body)
    assert refused.status_code == 400
    body["proxy_url"] = SECRET_URL
    saved = http.put("/api/settings/network", json = body)
    masked = f"http://han:{net.MASK}@proxy.example.com:8080"
    assert saved.json()["proxy_url"] == masked
    assert http.get("/api/settings/network").json()["proxy_url"] == masked

    stored = json.dumps(get_app_setting(net.SETTINGS_KEY))
    for form in (SECRET, "p%40ss", "w%3Ard"):
        for text in (
            stored,
            refused.text,
            saved.text,
            caplog.text,
            repr(net.get_network_settings()),
        ):
            assert form not in text

    for port in (8080, 9090):
        body["proxy_url"] = masked.replace("8080", str(port))
        assert http.put("/api/settings/network", json = body).status_code == 200
        assert os.environ["HTTPS_PROXY"] == SECRET_URL.replace("8080", str(port))

    body["proxy_url"] = masked.replace("proxy.example.com", "elsewhere.example")
    moved = http.put("/api/settings/network", json = body)
    assert moved.status_code == 400 and "again" in moved.json()["detail"]
    assert "elsewhere" not in os.environ["HTTPS_PROXY"]

    body["proxy_url"] = ""
    assert http.put("/api/settings/network", json = body | {"proxy_mode": "none"}).is_success
    assert net.get_network_settings().proxy_password == ""


@pytest.mark.parametrize(
    "body, words",
    [
        ({"proxy_mode": "custom"}, "Enter the address"),
        ({"proxy_url": "proxy.example.com"}, "port"),
        ({"proxy_url": "socks5://proxy.example.com:1080"}, "SOCKS proxies are not supported"),
        ({"proxy_url": "https://proxy.example.com:8443"}, "https:// are not supported"),
        ({"proxy_bypass": ["*"]}, "turn the proxy off"),
        ({"proxy_bypass": ["http://a.example"]}, "skips the proxy"),
        ({"proxy_bypass": ["10.0.0.0/8"]}, "Ranges"),
    ],
)
def test_a_bad_address_is_refused_in_plain_words_and_changes_nothing(body, words):
    net.apply_network_settings()
    before, http = env(), client()
    answer = http.put("/api/settings/network", json = body)
    assert answer.status_code == 400
    assert words in answer.json()["detail"]
    assert env() == before
    assert http.get("/api/settings/network").json()["proxy_mode"] == "system"


def test_only_the_owner_in_a_ui_session_may_change_or_test():
    url = "/api/settings/network"
    member = AccountContext(account_id = "member", username = "member")
    managed = client(member)
    assert managed.get(url).status_code == 403
    keyed = client(via_api_key = True)
    assert keyed.get(url).status_code == 200
    for http in (managed, keyed):
        assert http.put(url, json = {"proxy_mode": "none"}).status_code == 403
        assert http.post(url + "/test", json = {}).status_code == 403
    assert net.get_network_settings().proxy_mode == "system"


def test_the_connection_test_reports_the_route_it_took(serve, monkeypatch):
    from utils import hub_settings

    proxy = serve()
    monkeypatch.setattr(hub_settings, "hugging_face_endpoint", lambda: "http://hub.invalid")
    custom(proxy.url)
    answer = client().post("/api/settings/network/test", json = {}).json()
    assert answer["ok"] and answer["via"] == "proxy"
    custom("http://127.0.0.1:1")
    answer = client().post("/api/settings/network/test", json = {}).json()
    assert answer["error"] == "Could not connect to the proxy at 127.0.0.1."


def test_connection_uses_the_reported_direct_route(monkeypatch):
    import socket
    from utils import hub_settings

    destinations = []

    def record(address, *args, **kwargs):
        destinations.append(address)
        raise ConnectionRefusedError

    monkeypatch.setattr(hub_settings, "hugging_face_endpoint", lambda: "https://hub.example")
    custom("http://proxy.example:8080", ["*.hub.example"])
    monkeypatch.setattr(socket, "create_connection", record)
    assert net.test_connection()["via"] == "direct"
    assert destinations == [("hub.example", 443)]
