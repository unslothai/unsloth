# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ddgs requests replay once over HTTP/1.1 after a connection reset (unslothai/unsloth#12638)."""

from __future__ import annotations

import sys
import types

import pytest
from own_thread_clock import patch_own_clock

from core.inference import tools


class FakeDDGSException(Exception):
    pass


class FieldsResponse:
    """ddgs HttpClient2's Response, and ddgs 9.8.0's primp one."""

    def __init__(self, status_code, content, text):
        self.status_code, self.content, self.text = status_code, content, text


class WrappingResponse:
    """ddgs 9.14's primp Response, which wraps the raw response."""

    def __init__(self, resp):
        self.status_code, self.content, self.text = resp.status_code, resp.content, resp.text


class FakeReplayResponse:
    status_code = 200
    content = b"ok"
    text = "ok"


RESET = FakeDDGSException(
    "RequestError: RequestError('error sending request for url (https://x/) > connection reset')"
)

DNS_FAILURE = FakeDDGSException(
    "DNSError: DNSError('error sending request for url (https://x/) > error resolving DNS "
    "> DNS error: error response: Server Failure')"
)

WINDOWS_DNS = (
    "DNSError: DNSError('error sending request for url (https://x/) > error resolving DNS "
    "> %s (os error %d)')"
)
WINDOWS_DNS_FAILURE = FakeDDGSException(WINDOWS_DNS % ("a temporary error", 11002))


def _install_fake_ddgs(monkeypatch, primp_response):
    """Fake ddgs modules whose client ``request`` raises ``state["error"]`` when set."""
    state = {"error": None, "replay_error": None, "calls": 0}

    class Session:
        headers = {"user-agent": "UA", "accept-encoding": "gzip, br, zstd"}

        def get_cookies(self, url):
            raise AssertionError("primp 0.15 aborts the process when no cookie matches")

    class Session2:
        headers = {"user-agent": "DDG"}
        cookies = {"kl": "us-en"}

    class HttpClient:
        def __init__(
            self,
            proxy = None,
            timeout = 10,
            *,
            verify = True,
        ):
            self.client = Session()

        def request(self, *args, **kwargs):
            state["calls"] += 1
            if state["error"] is not None:
                raise state["error"]
            return "primary"

    class HttpClient2:
        def __init__(
            self,
            headers = None,
            proxy = None,
            timeout = 10,
            *,
            verify = True,
        ):
            self.client = Session2()

        request = HttpClient.request

    pkg = types.ModuleType("ddgs")
    http_client = types.ModuleType("ddgs.http_client")
    http_client.HttpClient, http_client.Response = HttpClient, primp_response
    http_client2 = types.ModuleType("ddgs.http_client2")
    http_client2.HttpClient2, http_client2.Response = HttpClient2, FieldsResponse
    exceptions = types.ModuleType("ddgs.exceptions")
    exceptions.DDGSException = FakeDDGSException

    class DDGS:
        def __init__(self, timeout = None):
            self.timeout = timeout

        def text(
            self,
            query,
            max_results = 5,
            backend = "auto",
        ):
            resp = HttpClient(timeout = self.timeout).request(
                "GET", "https://html.duckduckgo.com/html/"
            )
            return [{"title": "Weather", "href": "https://example.com/weather", "body": resp.text}]

    engines = types.ModuleType("ddgs.engines")
    engines.ENGINES = {"text": {"duckduckgo": object}}
    pkg.DDGS = DDGS
    pkg.http_client, pkg.http_client2, pkg.exceptions = http_client, http_client2, exceptions
    pkg.engines = engines
    for name, module in {
        "ddgs": pkg,
        "ddgs.http_client": http_client,
        "ddgs.http_client2": http_client2,
        "ddgs.exceptions": exceptions,
        "ddgs.engines": engines,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    replays = []

    def fake_replay(args, kwargs, config):
        replays.append((args, kwargs, config))
        if state["replay_error"] is not None:
            raise state["replay_error"]
        return FakeReplayResponse()

    monkeypatch.setattr(tools, "_ddgs_http1_replay", fake_replay, raising = False)
    return types.SimpleNamespace(
        state = state, replays = replays, HttpClient = HttpClient, HttpClient2 = HttpClient2
    )


@pytest.fixture(params = [WrappingResponse, FieldsResponse], ids = ["ddgs-9.14", "ddgs-9.8"])
def fake_ddgs(monkeypatch, request):
    fake = _install_fake_ddgs(monkeypatch, request.param)
    tools._install_ddgs_http1_retry()
    return fake


@pytest.mark.parametrize(
    "error",
    [RESET, DNS_FAILURE, WINDOWS_DNS_FAILURE],
    ids = ["connection-reset", "dns", "windows-dns"],
)
def test_web_search_returns_results_after_a_transport_error(monkeypatch, error):
    fake = _install_fake_ddgs(monkeypatch, WrappingResponse)
    fake.state["error"] = error

    def no_wikipedia(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(tools, "_wikipedia_search", no_wikipedia)
    out = tools._web_search("weather", timeout = 5)
    assert "Search failed" not in out
    assert "https://example.com/weather" in out
    assert len(fake.replays) == 1


def test_a_failed_windows_lookup_points_at_dns_and_an_unknown_host_does_not():
    assert "VPN DNS settings" in tools._search_failure_message(WINDOWS_DNS_FAILURE, 5)
    unknown = FakeDDGSException(WINDOWS_DNS % ("No such host is known.", 11001))
    assert tools._search_failure_message(unknown, 5) == f"Search failed: {unknown}"


def test_reset_detection():
    assert tools._is_connection_reset(RESET)
    assert tools._is_connection_reset(Exception("h2 connection driver error: connection reset"))
    assert tools._is_connection_reset(Exception("RemoteProtocolError('Server disconnected')"))
    assert tools._is_connection_reset(
        FakeDDGSException(
            "RequestError: error sending request > stream closed because of a broken pipe"
        )
    )
    assert tools._is_connection_reset(
        FakeDDGSException(
            "ReadError: [WinError 10054] An existing connection was forcibly closed by the remote host"
        )
    )
    for message in (
        "ConnectError: [Errno -2] Name or service not known",
        "ConnectError: [Errno 111] Connection refused",
        "No results found.",
        "Request timed out",
    ):
        assert not tools._is_connection_reset(FakeDDGSException(message))


def test_install_is_idempotent(fake_ddgs):
    request, init = fake_ddgs.HttpClient.request, fake_ddgs.HttpClient2.__init__
    tools._install_ddgs_http1_retry()
    tools._install_ddgs_http1_retry()
    assert fake_ddgs.HttpClient.request is request
    assert fake_ddgs.HttpClient2.__init__ is init
    fake_ddgs.state["error"] = RESET
    fake_ddgs.HttpClient().request("GET", "https://x/")
    assert len(fake_ddgs.replays) == 1


def test_install_never_raises_without_ddgs(monkeypatch):
    monkeypatch.setitem(sys.modules, "ddgs", None)
    tools._install_ddgs_http1_retry()


@pytest.mark.parametrize("cls_name", ["HttpClient", "HttpClient2"])
def test_healthy_request_is_untouched(fake_ddgs, cls_name):
    assert getattr(fake_ddgs, cls_name)().request("GET", "https://x/") == "primary"
    assert fake_ddgs.replays == []


@pytest.mark.parametrize("cls_name", ["HttpClient", "HttpClient2"])
def test_other_failures_are_not_replayed(fake_ddgs, cls_name):
    fake_ddgs.state["error"] = FakeDDGSException("ConnectError: Name or service not known")
    with pytest.raises(FakeDDGSException, match = "Name or service"):
        getattr(fake_ddgs, cls_name)().request("GET", "https://x/")
    assert fake_ddgs.replays == []


def test_primp_reset_replays_once_with_constructor_settings(fake_ddgs):
    fake_ddgs.state["error"] = RESET
    client = fake_ddgs.HttpClient("socks5://p:1", 4, verify = False)
    assert "self" not in client._unsloth_http1_config
    resp = client.request("POST", "https://x/", data = {"q": "weather"})
    assert (resp.status_code, resp.text) == (200, "ok")
    assert fake_ddgs.state["calls"] == 1
    [(args, kwargs, config)] = fake_ddgs.replays
    assert args == ("POST", "https://x/") and kwargs == {"data": {"q": "weather"}}
    assert 0 < config.pop("timeout").read <= 4
    assert config == {
        "headers": {"user-agent": "UA"},
        "cookies": None,
        "proxy": "socks5://p:1",
        "verify": False,
        "follow_redirects": True,
    }


@pytest.mark.parametrize(
    "reason",
    ["no records found for Query", "error response: Query Refused"],
    ids = ["nxdomain", "refused"],
)
def test_definitive_dns_answers_keep_the_original_error(fake_ddgs, reason):
    error = FakeDDGSException(f"DNSError: DNSError('error resolving DNS > DNS error: {reason}')")
    fake_ddgs.state["error"] = error
    with pytest.raises(FakeDDGSException) as caught:
        fake_ddgs.HttpClient().request("GET", "https://x/")
    assert caught.value is error
    assert fake_ddgs.replays == []
    assert tools._search_failure_message(error, 300) == f"Search failed: {error}"


@pytest.mark.parametrize(("budget", "connect"), [(300, 10), (5, 3)])
def test_dns_replay_keeps_the_connect_cap_and_remaining_budget(
    fake_ddgs, monkeypatch, budget, connect
):
    fake_ddgs.state["error"] = DNS_FAILURE
    client = fake_ddgs.HttpClient(timeout = budget)
    clock = iter([100.0, 102.0])
    patch_own_clock(monkeypatch, tools.time, "monotonic", lambda: next(clock))
    client.request("GET", "https://x/")
    [(_, _, config)] = fake_ddgs.replays
    assert config["timeout"].connect == connect
    assert config["timeout"].read == min(budget - 2, 20)
    assert config["timeout"].write == budget - 2


def test_dns_replay_keeps_the_primp_session_proxy(fake_ddgs):
    fake_ddgs.state["error"] = DNS_FAILURE
    client = fake_ddgs.HttpClient()
    client.client.proxy = "http://vpn-proxy:8080"
    client.request("GET", "https://x/")
    [(_, _, config)] = fake_ddgs.replays
    assert config["proxy"] == "http://vpn-proxy:8080"


def test_duckduckgo_reset_replays_without_following_redirects(fake_ddgs):
    fake_ddgs.state["error"] = FakeDDGSException("WriteError: [Errno 104] Connection reset by peer")
    client = fake_ddgs.HttpClient2(headers = {"User-Agent": "DDG"}, timeout = 6)
    resp = client.request(method = "POST", url = "https://html.duckduckgo.com/html/")
    assert (resp.status_code, resp.text) == (200, "ok")
    [(_, kwargs, config)] = fake_ddgs.replays
    assert kwargs == {"method": "POST", "url": "https://html.duckduckgo.com/html/"}
    assert 0 < config["timeout"].read <= 6 and config["follow_redirects"] is False
    assert config["cookies"] == {"kl": "us-en"}


@pytest.mark.parametrize("error", [RESET, DNS_FAILURE], ids = ["connection-reset", "dns"])
def test_error_after_the_timeout_is_spent_is_not_replayed(fake_ddgs, monkeypatch, error):
    fake_ddgs.state["error"] = error
    clock = iter([100.0, 104.5])
    patch_own_clock(monkeypatch, tools.time, "monotonic", lambda: next(clock))
    with pytest.raises(FakeDDGSException) as caught:
        fake_ddgs.HttpClient(timeout = 4).request("GET", "https://x/")
    assert caught.value is error
    assert fake_ddgs.replays == []


def test_failed_replay_raises_ddgs_exception_with_both_errors(fake_ddgs):
    fake_ddgs.state["error"] = RESET
    fake_ddgs.state["replay_error"] = OSError("Connection reset by peer")
    with pytest.raises(FakeDDGSException) as info:
        fake_ddgs.HttpClient().request("GET", "https://x/")
    assert "connection reset" in str(info.value)
    assert "HTTP/1.1 retry failed" in str(info.value)
    assert len(fake_ddgs.replays) == 1
