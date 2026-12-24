# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import json
import logging
from urllib.parse import parse_qs

import httpx
import pytest

from core.inference import tools
from storage import credential_secrets, studio_db
from utils import web_search_settings

KEY = "sk-secret-value-123"
PAGE = {"title": "Example", "url": "https://example.com/a"}
ANSWERS = {
    "searxng": {
        "query": "q",
        "results": [{**PAGE, "content": "A  snippet", "engine": "google"}],
        "unresponsive_engines": [],
    },
    "brave": {
        "type": "search",
        "web": {"type": "search", "results": [{**PAGE, "description": "A snippet"}]},
    },
    "tavily": {
        "query": "q",
        "answer": None,
        "images": [],
        "results": [{**PAGE, "content": "A snippet", "score": 0.8, "raw_content": None}],
        "response_time": "1.0",
    },
    "exa": {
        "requestId": "r",
        "results": [{**PAGE, "id": "x", "highlights": ["A snippet"]}],
    },
}
PROVIDERS = list(ANSWERS)


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    credential_secrets.reset_schema_state_for_tests()

    def refuse(*args, **kwargs):
        raise AssertionError("a public engine was contacted")

    from ddgs import DDGS

    monkeypatch.setattr(DDGS, "text", refuse)
    monkeypatch.setattr(DDGS, "images", refuse)
    monkeypatch.setattr(tools, "_wikipedia_search", refuse)
    yield
    credential_secrets.reset_schema_state_for_tests()


def choose(provider, **changes):
    changes = {"provider": provider, **changes}
    if provider == "searxng":
        changes.setdefault("searxng_url", "http://192.168.1.5:8080/searx/")
    elif provider != "auto":
        changes.setdefault("api_keys", {provider: KEY})
    web_search_settings.update(changes)


@pytest.fixture
def serve(monkeypatch):
    sent: list[httpx.Request] = []
    client = httpx.Client

    def install(
        answer,
        status = 200,
        headers = None,
    ):
        def handle(request):
            sent.append(request)
            if callable(answer):
                return answer(request)
            if isinstance(answer, (str, bytes)):
                return httpx.Response(status, content = answer, headers = headers)
            return httpx.Response(status, json = answer, headers = headers)

        monkeypatch.setattr(
            httpx, "Client", functools.partial(client, transport = httpx.MockTransport(handle))
        )
        return sent

    return install


def search(query = "unsloth", **arguments):
    return tools.execute_tool("web_search", {"query": query, **arguments})


@pytest.mark.parametrize("provider", PROVIDERS)
def test_each_provider_answer_becomes_the_usual_result_text(provider, serve):
    choose(provider)
    sent = serve(ANSWERS[provider])

    assert search() == (
        "Title: Example\nURL: https://example.com/a\nSnippet: A snippet"
        + tools._SEARCH_SNIPPETS_FOOTER
    )
    assert len(sent) == 1
    assert sent[0].method == "POST"
    assert KEY not in str(sent[0].url) and "unsloth" not in sent[0].url.query.decode()


def test_requests_match_each_providers_api(serve):
    policy = {"allowedDomains": ["example.com", "10.0.0.1"], "blockedDomains": []}

    choose("searxng")
    sent = serve(ANSWERS["searxng"])
    tools._web_search("cats", website_policy = {"allowedDomains": ["example.com"]})
    assert str(sent[-1].url) == "http://192.168.1.5:8080/searx/search"
    assert parse_qs(sent[-1].content.decode()) == {
        "q": ["cats (site:example.com)"],
        "format": ["json"],
    }

    choose("brave", max_results = 7)
    serve(ANSWERS["brave"])
    tools._web_search("cats")
    assert str(sent[-1].url) == "https://api.search.brave.com/res/v1/web/search"
    assert sent[-1].headers["x-subscription-token"] == KEY
    assert json.loads(sent[-1].content) == {"q": "cats", "count": 7, "text_decorations": False}

    choose("tavily", max_results = 5)
    serve(ANSWERS["tavily"])
    tools._web_search("cats", website_policy = policy)
    assert str(sent[-1].url) == "https://api.tavily.com/search"
    assert sent[-1].headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(sent[-1].content) == {
        "query": "cats",
        "max_results": 20,
        "search_depth": "basic",
        "include_domains": ["example.com"],
    }

    choose("exa")
    serve(ANSWERS["exa"])
    tools._web_search("cats", website_policy = policy)
    assert str(sent[-1].url) == "https://api.exa.ai/search"
    assert sent[-1].headers["x-api-key"] == KEY
    assert json.loads(sent[-1].content) == {
        "query": "cats",
        "numResults": 10,
        "contents": {"highlights": {"maxCharacters": 1000}},
        "includeDomains": ["example.com", "*.example.com"],
    }


@pytest.mark.parametrize(
    "provider, status, body, message",
    [
        ("tavily", 401, {"detail": {"error": KEY}}, "Tavily did not accept the saved API key."),
        (
            "brave",
            422,
            {"error": {"code": "SUBSCRIPTION_TOKEN_INVALID", "detail": KEY}},
            "Brave Search did not accept the saved API key.",
        ),
        ("brave", 429, {"error": {"code": "RATE_LIMITED"}}, "has reached its usage limit."),
        ("exa", 503, "busy", "Exa had a problem on its side (HTTP 503)."),
        ("searxng", 403, "Forbidden", "JSON output is turned off"),
    ],
)
def test_a_refusal_is_named_and_nothing_else_is_asked(
    provider, status, body, message, serve, caplog
):
    choose(provider)
    sent = serve(body, status)

    with caplog.at_level(logging.DEBUG):
        result = search()

    assert result.startswith("Search failed: ")
    assert message in result
    assert len(sent) == 1
    assert KEY not in result and KEY not in caplog.text


@pytest.mark.parametrize("provider", PROVIDERS)
def test_redirects_are_never_followed(provider, serve):
    choose(provider)
    sent = serve("", 302, {"Location": "https://elsewhere.example/search"})

    assert "sent the search on to another address, so it was stopped." in search()
    assert len(sent) == 1


def test_a_removed_key_or_unknown_provider_fails_instead_of_using_public_engines(serve):
    sent = serve(ANSWERS["brave"])
    studio_db.upsert_app_settings({"web_search_provider": "brave"})
    assert search() == "Search failed: Brave Search has no API key saved."
    studio_db.upsert_app_settings({"web_search_provider": "from-a-newer-version"})
    assert "not one this version supports" in search()
    assert not sent


def test_unreadable_settings_stop_every_request(monkeypatch, serve):
    def broken(keys):
        raise OSError("disk")

    monkeypatch.setattr(studio_db, "get_app_settings", broken)
    monkeypatch.setattr(tools, "_fetch_url_raw", lambda *a, **k: pytest.fail("fetched"))
    sent = serve(ANSWERS["searxng"])
    assert search() == f"Search failed: {tools.SEARCH_SETTINGS_UNREADABLE}"
    assert tools._image_search(["cat"]) == f"Search failed: {tools.SEARCH_SETTINGS_UNREADABLE}"
    assert "could not be read" in search("", url = "https://example.com/")
    assert not sent


@pytest.mark.parametrize("provider", PROVIDERS)
def test_result_count_and_blocked_sites_apply_to_every_provider(provider, serve):
    pages = [
        {"title": str(i), "url": url, "content": "c", "description": "c", "highlights": ["c"]}
        for i, url in enumerate(
            ["https://blocked.example/a", "https://deep.sub.blocked.example/b"]
            + [f"https://ok{i}.example/" for i in range(6)]
            + ["https://notblocked.example/"]
        )
    ]
    choose(provider, max_results = 3, blocked_sites = ["blocked.example"])
    serve({"web": {"results": pages}} if provider == "brave" else {"results": pages})
    result = search()
    assert [line for line in result.splitlines() if line.startswith("URL: ")] == [
        f"URL: https://ok{i}.example/" for i in range(3)
    ]

    result = tools._web_search("q", website_policy = {"blockedDomains": ["ok0.example"]})
    assert "ok0.example" not in result and "blocked.example/" not in result
    assert "ok1.example" in result

    serve({"web": {"results": pages[:2]}} if provider == "brave" else {"results": pages[:2]})
    assert search() == tools.EMPTY_SEARCH_RESULTS[1]


def test_searxng_never_looks_up_images(serve):
    choose("searxng")
    sent = serve(ANSWERS["searxng"])
    run = functools.partial(tools._web_search, include_images = True)

    assert run("cats") == search("cats")
    assert run("cats", image_queries = ["cat"]).endswith(tools.IMAGE_SEARCH_NOT_WITH_SEARXNG)
    assert run("", image_queries = ["cat"]) == tools.IMAGE_SEARCH_NOT_WITH_SEARXNG
    assert tools._image_search(["cat"], 20) == tools.IMAGE_SEARCH_NOT_WITH_SEARXNG
    assert len(sent) == 3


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
    choose("auto", blocked_sites = ["blocked.example", "github.com", "youtube.com"])

    def read(url):
        return search("", url = url)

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
