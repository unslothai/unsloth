# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unslothai/unsloth#15143"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import tools


@pytest.fixture
def fresh_install(monkeypatch):
    from ddgs import ddgs as ddgs_module, http_client, http_client2

    monkeypatch.setattr(ddgs_module, "wait", ddgs_module.wait)
    monkeypatch.setattr(http_client, "primp", http_client.primp)
    cls = http_client2.HttpClient2
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(cls, "_unsloth_connect_timeout", False, raising = False)
    return http_client, http_client2


@pytest.mark.parametrize(("timeout", "connect"), [(300, 10), (3, 3), (None, 10)])
def test_primp_clients_connect_fast_and_keep_the_read_budget(fresh_install, timeout, connect):
    http_client, _ = fresh_install
    tools._install_ddgs_connect_timeout()

    client = http_client.HttpClient(timeout = timeout).client

    if not hasattr(client, "connect_timeout"):
        pytest.skip("installed primp has no connect_timeout")
    assert client.connect_timeout == connect
    assert client.timeout == timeout


@pytest.mark.parametrize(
    ("timeout", "connect", "read"), [(300, 10, 20), (15, 10, 15), (3, 3, 3), (None, 10, 20)]
)
def test_httpx_clients_connect_fast_and_cap_the_silence(fresh_install, timeout, connect, read):
    _, http_client2 = fresh_install
    tools._install_ddgs_connect_timeout()

    budget = http_client2.HttpClient2(timeout = timeout).client.timeout

    assert budget.connect == connect
    assert (budget.read, budget.write, budget.pool) == (read, timeout, timeout)


def test_installing_twice_wraps_once(fresh_install):
    http_client, http_client2 = fresh_install
    tools._install_ddgs_connect_timeout()
    primp, init = http_client.primp, http_client2.HttpClient2.__init__

    tools._install_ddgs_connect_timeout()

    assert http_client.primp is primp
    assert http_client2.HttpClient2.__init__ is init


def test_a_primp_without_connect_timeout_still_builds_its_client():
    """primp 0.15 (the ddgs 9.8.0 pin) takes no connect_timeout."""
    built = []

    def Client(**kwargs):
        if "connect_timeout" in kwargs:
            raise TypeError("'connect_timeout' is an invalid keyword argument")
        built.append(kwargs)
        return "client"

    primp = tools._PrimpWithConnectTimeout(SimpleNamespace(Client = Client, TimeoutError = OSError))

    assert primp.Client(timeout = 300) == "client"
    assert built == [{"timeout": 300}]
    assert primp.TimeoutError is OSError


def test_an_unreachable_engine_says_it_may_be_blocked():
    from ddgs.exceptions import TimeoutException

    exc = TimeoutException(
        "error sending request for url (https://html.duckduckgo.com/html/) > connection timed out"
    )

    result = tools._search_failure_message(exc, 300)

    assert result.startswith("Search failed: the search engines could not be reached within 10s")
    assert "HTTPS_PROXY" in result
    assert '{"url": "<URL>"}' in result


def test_a_silent_engine_is_reported_with_the_time_it_was_given():
    from ddgs.exceptions import TimeoutException
    exc = TimeoutException("error sending request for url (https://x/) > operation timed out")

    assert (
        tools._search_failure_message(exc, 300)
        == "Search failed: the search engines did not respond within 20s."
    )


def test_an_engine_failing_fast_does_not_drop_a_slower_engines_answer(fresh_install, monkeypatch):
    """ddgs's batch wait returned on first failure, dropping the running engine."""
    import time

    from ddgs.ddgs import DDGS
    from ddgs.engines import ENGINES
    from ddgs.exceptions import DDGSException
    from ddgs.results import TextResult

    if callable(getattr(DDGS, "_get_network_client", None)):
        monkeypatch.setattr(DDGS, "_get_network_client", lambda self: None)

    def slow(engine, query, **kwargs):
        time.sleep(0.5)
        return [TextResult(title = "slow answer", href = "https://slow.example/", body = "late")]

    def blocked(engine, query, **kwargs):
        raise DDGSException("connection timed out")

    for name, behaviour in (("wikipedia", slow), ("brave", blocked)):
        cls = ENGINES["text"][name]
        monkeypatch.setattr(cls, "__init__", lambda self, *a, **k: None, raising = False)
        monkeypatch.setattr(cls, "search", behaviour)
    monkeypatch.setattr(tools, "_SEARCH_ENGINE_TIERS", (("wikipedia", "brave"),))
    monkeypatch.setattr(tools, "_wikipedia_search", lambda *args: [])

    result = tools._web_search("anything", max_results = 1, timeout = 30)

    assert "Title: slow answer" in result


def test_ddgs_still_moves_on_at_the_first_failure(fresh_install):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ddgs import ddgs as ddgs_module

    tools._install_ddgs_connect_timeout()
    release = threading.Event()

    def fail():
        raise RuntimeError("blocked")

    with ThreadPoolExecutor(max_workers = 2) as pool:
        slow, failed = pool.submit(release.wait, 5), pool.submit(fail)
        done, not_done = ddgs_module.wait([slow, failed], timeout = 5, return_when = "FIRST_EXCEPTION")
        release.set()

    assert failed in done and slow in not_done


@pytest.mark.parametrize(("platform", "resolver"), [("win32", "system"), ("linux", None)])
def test_windows_looks_names_up_itself(monkeypatch, platform, resolver):
    """primp's own lookup makes Windows Firewall prompt the user."""
    monkeypatch.setattr(tools.sys, "platform", platform)
    seen = []
    primp = SimpleNamespace(Client = lambda **kwargs: seen.append(kwargs))
    tools._PrimpWithConnectTimeout(primp).Client(timeout = 5)
    tools._PrimpWithConnectTimeout(primp).Client(timeout = 5, dns_resolver = "user")
    assert [kwargs.get("dns_resolver") for kwargs in seen] == [resolver, "user"]
    assert [kwargs["connect_timeout"] for kwargs in seen] == [5, 5]


def test_a_primp_without_dns_resolver_keeps_its_connect_timeout(monkeypatch):
    monkeypatch.setattr(tools.sys, "platform", "win32")

    def Client(*, timeout, connect_timeout = None):
        return connect_timeout

    assert tools._PrimpWithConnectTimeout(SimpleNamespace(Client = Client)).Client(timeout = 300) == 10


def test_the_installed_primp_leaves_the_lookup_to_the_system(monkeypatch):
    """primp accepts any dns_resolver string; only its own lookup says "DNS error:"."""
    primp = pytest.importorskip("primp")
    try:
        primp.Client(dns_resolver = "system")
    except TypeError:
        pytest.skip(reason = "installed primp has no dns_resolver, and no lookup of its own")
    with monkeypatch.context() as patch:
        patch.setattr(tools.sys, "platform", "win32")
        client = tools._PrimpWithConnectTimeout(primp).Client(timeout = 5)
    with pytest.raises(Exception) as failure:
        client.get("https://name.invalid/")
    assert "DNS error:" not in str(failure.value)


def _serve(answer):
    """A real local HTTP server; answer(connection) runs once the request has arrived."""
    import socket
    import threading

    listener = socket.create_server(("127.0.0.1", 0))

    def run():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            with connection:
                connection.recv(65536)
                answer(connection)

    threading.Thread(target = run, daemon = True).start()
    return listener, f"http://127.0.0.1:{listener.getsockname()[1]}/"


def _ddgs_client(fresh_install, kind, monkeypatch):
    primp_module, httpx_module = fresh_install
    monkeypatch.setattr(tools, "_SEARCH_READ_TIMEOUT", 1)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising = False)
    tools._install_ddgs_connect_timeout()
    if kind == "httpx":
        return httpx_module.HttpClient2(timeout = 30)
    client = primp_module.HttpClient(timeout = 30)
    if not hasattr(client.client, "read_timeout"):
        pytest.skip("installed primp has no read_timeout")
    return client


@pytest.mark.parametrize("kind", ["primp", "httpx"])
def test_an_engine_that_goes_silent_is_given_up_early(fresh_install, monkeypatch, kind):
    """unslothai/unsloth#27701: it held the search for the whole tool budget."""
    import threading
    import time

    from ddgs.exceptions import TimeoutException

    client = _ddgs_client(fresh_install, kind, monkeypatch)
    release = threading.Event()
    listener, url = _serve(lambda connection: release.wait(30))
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutException):
            client.request("GET", url)
        assert time.monotonic() - start < 10
    finally:
        release.set()
        listener.close()


@pytest.mark.parametrize("kind", ["primp", "httpx"])
def test_an_engine_that_keeps_sending_is_not_cut(fresh_install, monkeypatch, kind):
    import time

    client = _ddgs_client(fresh_install, kind, monkeypatch)

    def trickle(connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\n")
        for _ in range(6):
            time.sleep(0.3)
            connection.sendall(b"x")

    listener, url = _serve(trickle)
    try:
        assert client.request("GET", url).text == "xxxxxx"
    finally:
        listener.close()


@pytest.mark.parametrize("second", ["empty", "answer"])
def test_a_timeout_is_not_reported_as_no_results(monkeypatch, second):
    from ddgs.exceptions import DDGSException, TimeoutException

    outcomes = {
        "wikipedia": TimeoutException("error sending request > operation timed out"),
        "yahoo": DDGSException("No results found."),
    }

    def text(client, query, wanted, backend):
        if second == "answer" and backend == "yahoo":
            return [{"title": "late hit", "href": "https://hit.example/", "body": "b"}]
        raise outcomes[backend]

    monkeypatch.setattr(tools, "_resolve_engine_tiers", lambda engines: ["wikipedia", "yahoo"])
    monkeypatch.setattr(tools, "_ddgs_text", text)
    monkeypatch.setattr(tools, "_wikipedia_search", lambda *args: [])

    result = tools._web_search("anything", timeout = 120)

    if second == "answer":
        assert "Title: late hit" in result
    else:
        assert result.startswith("Search failed: the search engines did not respond within 20s.")


def test_an_unreachable_engine_does_not_turn_an_empty_search_into_a_failure(monkeypatch):
    from ddgs.exceptions import DDGSException, TimeoutException

    outcomes = {
        "wikipedia": TimeoutException(
            "error sending request for url (https://x/) > connection timed out"
        ),
        "yahoo": DDGSException("No results found."),
    }

    def text(client, query, wanted, backend):
        raise outcomes[backend]

    monkeypatch.setattr(tools, "_resolve_engine_tiers", lambda engines: ["wikipedia", "yahoo"])
    monkeypatch.setattr(tools, "_ddgs_text", text)
    monkeypatch.setattr(tools, "_wikipedia_search", lambda *args: [])

    assert tools.found_nothing(tools._web_search("anything", timeout = 120))
