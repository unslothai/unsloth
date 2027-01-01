# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import tools, web_access_policy
from routes import web_search_settings as routes
from state import browser_actions
from storage import studio_db
from utils import network_firewall
from utils import web_search_settings as settings
from utils.account_context import OWNER, AccountContext, bind_account, reset_account, run_as

URL = "/api/settings/web-search"
DEFAULTS = {
    "max_results": 5,
    "default_max_results": 5,
    "blocked_sites": [],
    "can_edit": True,
}


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())


def client(account = OWNER, via_api_key = False):
    app = FastAPI()
    app.include_router(routes.router, prefix = URL)

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[routes.get_current_subject] = subject
    app.dependency_overrides[routes.authenticated_via_api_key] = lambda: via_api_key
    return TestClient(app)


def test_partial_updates_keep_the_other_fields():
    with client() as api:
        assert api.get(URL).json() == DEFAULTS
        assert api.put(URL, json = {"max_results": 20}).status_code == 200
        sites = ["https://Example.com/x", "*.foo.org", "foo.org", " ", "bücher.de"]
        body = api.put(URL, json = {"blocked_sites": sites}).json()
        assert body == api.get(URL).json()
        assert body == {
            **DEFAULTS,
            "max_results": 20,
            "blocked_sites": ["example.com", "foo.org", "xn--bcher-kva.de"],
        }


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"max_results": 21}, "Choose between 1 and 20 results."),
        ({"blocked_sites": ["not a site"]}, "'not a site' is not a website."),
    ],
)
def test_a_bad_value_gets_a_plain_message_and_saves_nothing(payload, message):
    with client() as api:
        response = api.put(URL, json = {"max_results": 9, **payload})
        assert response.status_code == 400
        assert message in response.json()["detail"]
        assert api.get(URL).json() == DEFAULTS


def test_only_the_owners_ui_session_writes():
    settings.update({"max_results": 8})
    for account, via_api_key in ((AccountContext("a" * 32, "alice"), False), (OWNER, True)):
        with client(account, via_api_key) as api:
            assert api.put(URL, json = {"max_results": 2}).status_code == 403
            body = api.get(URL).json()
            assert body["max_results"] == 8 and body["can_edit"] is False


def test_result_count_and_blocked_sites_apply_to_a_search(monkeypatch):
    pytest.importorskip("ddgs")
    hosts = ["a.blocked.example", "blocked.example"] + [f"ok{i}.example" for i in range(9)]
    pages = [{"title": "t", "href": f"https://{host}/", "body": "b"} for host in hosts]
    monkeypatch.setattr(
        tools, "_ddgs_text", lambda client, query, max_results, backend: pages[:max_results]
    )
    assert tools._web_search("q").count("\nURL: ") == 5
    settings.update({"max_results": 3, "blocked_sites": ["blocked.example"]})
    result = tools._web_search("q")
    assert [line for line in result.splitlines() if line.startswith("URL: ")] == [
        f"URL: https://ok{i}.example/" for i in range(3)
    ]
    assert "To open it" in tools._web_search("https://ok.example/guide")
    assert "To open it" not in tools._web_search("https://a.blocked.example/guide")


def test_unreadable_settings_stop_every_request(monkeypatch):
    def broken(keys):
        raise OSError("disk")

    monkeypatch.setattr(studio_db, "get_app_settings", broken)
    monkeypatch.setattr(tools, "_ddgs_text", lambda *args: pytest.fail("searched"))
    monkeypatch.setattr(tools, "_fetch_url_raw", lambda *a, **k: pytest.fail("fetched"))
    assert tools._web_search("q") == f"Search failed: {tools.SEARCH_SETTINGS_UNREADABLE}"
    assert "could not be read" in tools._web_search("", url = "https://example.com/")
    monkeypatch.setattr(tools, "_validate_and_resolve_host", lambda host, port: (True, "", []))
    out = tools.execute_tool(
        "browser_navigate",
        {"url": "https://example.com/"},
        output_callback = lambda event: pytest.fail("opened"),
    )
    assert out == f"Error: {tools.SEARCH_SETTINGS_UNREADABLE}"


def _serve_pages(monkeypatch, pages):
    from email.message import Message
    from urllib.error import HTTPError

    asked = []

    class Response:
        def __init__(self, body):
            self.body, self.headers = body, Message()
            self.headers["Content-Type"] = "text/html"

        def read(self, size = -1):
            body, self.body = self.body, b""
            return body

    class Opener:
        def open(
            self,
            request,
            timeout = None,
        ):
            host = request.get_header("Host")
            asked.append(host)
            page = pages[host]
            if isinstance(page, str):
                headers = Message()
                headers["Location"] = page
                raise HTTPError(request.full_url, 302, "Found", headers, None)
            return Response(page)

    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["93.184.216.34"])
    )
    monkeypatch.setattr(tools.urllib.request, "build_opener", lambda *a, **k: Opener())
    return asked


def test_page_reads_refuse_blocked_sites_on_every_hop(monkeypatch):
    refresh = b'<html><head><meta http-equiv="refresh" content="0; url=https://a.blocked.example/">'
    asked = _serve_pages(
        monkeypatch,
        {
            "ok.example": b"<html><body><p>FINE</p></body></html>",
            "hop.example": "https://www.blocked.example/x",
            "refresh.example": refresh + b"</head><body>moved</body></html>",
            "youtu.be": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        },
    )
    captions = tools._youtube_transcript_text

    def transcript(url, *args):
        assert "youtu" not in url, "captions were read from a blocked site"
        return captions(url, *args)

    monkeypatch.setattr(tools, "_youtube_transcript_text", transcript)
    settings.update({"blocked_sites": ["blocked.example", "github.com", "youtube.com"]})

    def read(url):
        return tools.execute_tool("web_search", {"query": "", "url": url})

    assert "FINE" in read("https://ok.example/")
    for url in (
        "https://blocked.example/",
        "https://sub.blocked.example/page",
        "https://hop.example/",
        "https://refresh.example/",
        "https://github.com/unslothai/unsloth",
        "https://youtu.be/dQw4w9WgXcQ",
    ):
        assert read(url).startswith("Blocked: website access policy disallows "), url
    assert asked == ["ok.example", "hop.example", "refresh.example", "youtu.be"]


def _browse(
    name,
    arguments,
    lands_on = "https://ok.example/",
    account = OWNER,
    **kwargs,
):
    sent = []

    def panel(event):
        sent.append(event["browser_action"])
        page = {"ok": True, "url": lands_on, "text": "PAGE TEXT"}
        browser_actions.resolve_browser_action(sent[-1]["id"], page, "s1", account.account_id)

    out = run_as(
        account,
        lambda: tools.execute_tool(
            name, arguments, session_id = "s1", output_callback = panel, **kwargs
        ),
    )
    return out, sent


@pytest.mark.parametrize("account", [OWNER, AccountContext("a" * 32, "alice")])
@pytest.mark.parametrize("others", [0, 150])
def test_browser_use_keeps_to_the_blocked_sites(monkeypatch, account, others):
    monkeypatch.setattr(network_firewall, "_cache", None)
    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["93.184.216.34"])
    )
    out, sent = _browse("browser_navigate", {"url": "blocked.example"}, account = account)
    assert "PAGE TEXT" in out and sent[0]["blocked_domains"] == []

    sites = [*(f"other{i}.example" for i in range(others)), "blocked.example"]
    settings.update({"blocked_sites": sites})
    for url in (
        "blocked.example",
        "https://www.blocked.example/",
        "https://a.blocked.example/x",
        "https://www.google.com/url?q=https://blocked.example/x",
    ):
        out, sent = _browse("browser_navigate", {"url": url}, account = account)
        assert "disallows" in out and not sent, url
    for name, arguments in (
        ("browser_navigate", {"url": "https://redirects.example/"}),
        ("browser_navigate", {"url": "back"}),
        ("browser_click", {"ref": "r1"}),
        ("browser_snapshot", {}),
    ):
        out, sent = _browse(name, arguments, "https://www.blocked.example/", account)
        assert out.startswith("Error:") and "PAGE TEXT" not in out, name
        assert sent[0]["blocked_domains"] == sites
    out, _ = _browse("browser_navigate", {"url": "https://ok.example/"}, account = account)
    assert "PAGE TEXT" in out


def test_the_browser_panel_gets_every_full_list_whole(monkeypatch):
    monkeypatch.setattr(network_firewall, "_cache", None)
    chat, search, security = (
        [f"{kind}{i}.example" for i in range(size)]
        for kind, size in (
            ("chat", web_access_policy._MAX_DOMAINS_PER_LIST),
            ("search", settings.MAX_BLOCKED_SITES),
            ("security", network_firewall.MAX_SITES),
        )
    )
    settings.update({"blocked_sites": search})
    network_firewall.set_network_firewall(blocked_sites = security)
    policy = {"allowedDomains": [], "blockedDomains": chat}
    _, sent = _browse("browser_snapshot", {}, website_policy = policy)
    assert sent[0]["blocked_domains"] == [*chat, *search, *security]


def test_a_thumbnail_redirect_to_a_blocked_site_is_not_followed(monkeypatch):
    from core.inference import search_images

    asked = []

    def fetch(url, **kwargs):
        asked.append(kwargs.get("blocked_sites", ()))
        return "refused", b"", ""

    monkeypatch.setattr(tools, "_fetch_url_raw", fetch)
    settings.update({"blocked_sites": ["blocked.example"]})
    assert search_images._fetch_thumbnail_bytes("https://thumbs.example/a.jpg") is None
    assert asked == [("blocked.example",)]

    monkeypatch.setattr(tools, "_saved_search_settings", lambda: None)
    assert search_images._fetch_thumbnail_bytes("https://thumbs.example/a.jpg") is None
    assert len(asked) == 1
