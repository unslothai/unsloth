# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import email.message
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import routes.browser as browser_mod
from core.inference import external_provider, tools

_STUDIO = "UnslothStudio/1.0 (https://github.com/unslothai/unsloth)"
_VIEWER = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/160.0.0.0 Safari/537.36"
)


@pytest.fixture
def sent(monkeypatch):
    names, hops = [], {}

    class Opener:
        def open(
            self,
            request,
            timeout = None,
        ):
            host = request.get_header("Host")
            names.append((host, request.get_header("User-agent")))
            if host in hops:
                headers = email.message.Message()
                headers["Location"] = hops.pop(host)
                raise urllib.error.HTTPError(request.full_url, 301, "Moved", headers, None)
            raise urllib.error.URLError("stop here")

    monkeypatch.setattr(tools, "_resolve_with_budget", lambda *_a: (True, "", ["93.184.216.34"]))
    monkeypatch.setattr("urllib.request.build_opener", lambda *_handlers: Opener())
    return SimpleNamespace(names = names, hops = hops)


@pytest.mark.parametrize(
    "url",
    [
        "https://en.wikipedia.org/wiki/Penamacor",
        "https://EN.Wikipedia.org./wiki/Penamacor",
        "https://wikipedia.org/",
        "https://de.wiktionary.org/wiki/Haus",
        "https://www.wikidata.org/wiki/Q1",
        "https://commons.wikimedia.org/wiki/Main_Page",
        "https://www.mediawiki.org/wiki/MediaWiki",
        "https://w.wiki/4wJS",
    ],
)
def test_wikimedia_sites_are_read_under_studios_own_name(sent, url):
    tools.execute_tool("web_search", {"url": url}, timeout = 5)
    assert [name for _, name in sent.names] == [_STUDIO]


@pytest.mark.parametrize(
    "url",
    [
        "https://www.gov.uk/dismissal",
        "https://notwikipedia.org/wiki/A",
        "https://wikipedia.org.example.com/wiki/A",
        "https://example.com/en.wikipedia.org",
        "https://unsloth.ai/docs",
    ],
)
def test_other_sites_keep_a_browser_name(sent, url):
    tools.execute_tool("web_search", {"url": url}, timeout = 5)
    assert [name in tools._USER_AGENTS for _, name in sent.names] == [True]


def test_the_name_is_chosen_again_at_every_redirect(sent):
    sent.hops.update(
        {
            "short.example": "https://en.wikipedia.org/wiki/A",
            "en.wikipedia.org": "https://a.example/",
        }
    )
    tools.execute_tool("web_search", {"url": "https://short.example/x"}, timeout = 5)
    (first, name), (second, studio), (third, last) = sent.names
    assert (first, second, third) == ("short.example", "en.wikipedia.org", "a.example")
    assert studio == _STUDIO
    assert name == last and name in tools._USER_AGENTS


def test_wikipedia_search_keeps_studios_name(sent):
    with pytest.raises(RuntimeError):
        tools._wikipedia_search("Penamacor", 5, 5, None, None, None)
    assert sent.names == [("en.wikipedia.org", _STUDIO)]


def test_the_browser_tab_names_studio_only_to_wikimedia(sent):
    sent.hops["en.wikipedia.org"] = "https://example.com/"
    request = browser_mod.BrowserFetchRequest(url = "https://en.wikipedia.org/wiki/Penamacor")
    browser_mod._fetch(request, None, None, _VIEWER)
    assert sent.names == [("en.wikipedia.org", _STUDIO), ("example.com", _VIEWER)]


def test_a_page_in_the_browser_tab_asks_wikimedia_under_studios_name(sent):
    for host in ("en.wikipedia.org", "example.com"):
        request = browser_mod.BrowserPageRequest(
            page = f"https://{host}/wiki/Penamacor", url = f"https://{host}/w/api.php"
        )
        with pytest.raises(browser_mod.HTTPException):
            browser_mod._page_request(request, None, None, _VIEWER)
    assert sent.names == [("en.wikipedia.org", _STUDIO), ("example.com", _VIEWER)]


def test_a_linked_image_is_fetched_under_studios_name_only_from_wikimedia(sent):
    sent.hops["thumb.wikimedia.org"] = "https://images.example/a.png"
    external_provider.safe_fetch_remote_image_sync("https://thumb.wikimedia.org/a.png", "image/png")
    (first, studio), (second, name) = sent.names
    assert (first, studio) == ("thumb.wikimedia.org", _STUDIO)
    assert second == "images.example" and name in tools._USER_AGENTS
