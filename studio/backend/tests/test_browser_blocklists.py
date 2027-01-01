# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The web app's block lists, as the back end reads them and as a page's frame looks hosts up (run with node)."""

import io
import json
import os
import shutil
import subprocess
import threading

import pytest
from fastapi import HTTPException

import routes.browser as browser_mod
from routes.browser_blocking import BROWSER_BLOCKING_JS
from utils import browser_blocklists as lists_mod

ADS = """[Adblock Plus 2.0]
! comment
||ads.example^
||xn--bcher-kva.example^
||popup.example^$popup
||doc.example^$document
||loader.example^$document,popup
||site.example^$third-party
||scoped.example^$domain=a.example|~b.a.example
||everywhere-but.example^$domain=~news.example
||path.example/ad.js
##.ad-banner
||image.example^$image
||203.0.113.9^
@@||ok.ads.example^
@@||hide.ads.example^$generichide
@@||scoped.ads.example^$domain=a.example
@@||any.ads.example/ok.js$script
@@||player.ads.example/js/ima.js$script,domain=video.example
@@||bad.example^
||tpc.googlesyndication.com^
||3lift.com^
"""
OTHER_SITES = "||counter.co.uk^\n||googlesyndication.com^\n"
HARMFUL = "||bad.example^\n||worse.example^$all\n"


@pytest.fixture
def lists():
    return lists_mod.Blocklists(
        {
            "easylist.txt": lists_mod.parse(ADS),
            "peter-lowe.txt": lists_mod.parse(OTHER_SITES, True),
            "urlhaus.txt": lists_mod.parse(HARMFUL),
        }
    )


def _node():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("node is not on PATH; this check must not skip in CI")
        pytest.skip("node is not installed")
    return node


def _run(script, data):
    source = f"const data = {json.dumps(data)};\n{BROWSER_BLOCKING_JS}\n{script}"
    result = subprocess.run(
        [_node(), "-"], input = source, capture_output = True, text = True, encoding = "utf-8", timeout = 60
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _config(
    lists,
    page,
    kinds = ("ads", "harmful"),
):
    host = page.split("/")[2]
    return {
        "url": page,
        "block": {
            "lists": {kind: lists.packed[kind] for kind in kinds},
            "rules": lists.rules_for(host),
        },
    }


def _refused(lists, page, hosts, **kinds):
    on = kinds.get("kinds", ("ads", "harmful"))
    refuses = lists.refuser(page.split("/")[2], "ads" in on, "harmful" in on)
    here = [host for host in hosts if refuses(browser_mod._listed_name(f"https://{host}/x.js"))]
    in_page = _run(
        "const b = blocker(data.cfg); console.log(JSON.stringify(data.hosts.filter((h) => b.refuses(`https://${h}/x.js`))));",
        {"cfg": _config(lists, page, **kinds), "hosts": hosts},
    )
    assert here == in_page
    return in_page


def test_keeps_the_rules_a_host_name_can_enforce():
    blocked, allowed = lists_mod.parse(ADS)
    assert blocked.everywhere == {
        "ads.example",
        "xn--bcher-kva.example",
        "popup.example",
        "doc.example",
        "203.0.113.9",
        "tpc.googlesyndication.com",
        "3lift.com",
    }
    assert blocked.elsewhere == {"site.example"}
    assert {rule[0] for rule in blocked.scoped} == {"scoped.example", "everywhere-but.example"}
    assert allowed.everywhere == {"ok.ads.example", "bad.example"}
    assert {rule[0] for rule in allowed.scoped} == {"scoped.ads.example", "player.ads.example"}


def test_a_page_refuses_listed_hosts_and_their_subdomains(lists):
    wanted = ["ads.example", "cdn.ads.example", "ADS.example", "ads.example.", "bad.example"]
    wanted += ["%61ds.example", "my_ad.ads.example", "xn--bcher-kva.example", "b\u00fccher.example"]
    kept = [
        "ok.ads.example",
        "x.ok.ads.example",
        "example",
        "notads.example",
        "path.example",
        "image.example",
    ]
    assert _refused(lists, "https://www.news.example/", wanted + kept) == wanted


def test_a_site_still_opens_what_is_refused_on_other_sites(lists):
    hosts = ["cdn.site.example", "js.counter.co.uk"]
    assert _refused(lists, "https://news.example/", hosts) == hosts
    assert _refused(lists, "https://www.site.example/", hosts) == ["js.counter.co.uk"]
    assert _refused(lists, "https://counter.co.uk/", hosts) == ["cdn.site.example"]


def test_rules_for_named_sites_hold_there_only(lists):
    hosts = ["scoped.example", "everywhere-but.example", "scoped.ads.example", "player.ads.example"]
    assert _refused(lists, "https://www.a.example/", hosts) == [
        "scoped.example",
        "everywhere-but.example",
        "player.ads.example",
    ]
    assert "scoped.example" not in _refused(lists, "https://b.a.example/", hosts)
    assert "player.ads.example" not in _refused(lists, "https://video.example/", hosts)
    assert "everywhere-but.example" not in _refused(lists, "https://news.example/", hosts)


def test_the_hosts_sites_look_for_blockers_with_pass(lists):
    refused = ["pagead2.googlesyndication.com", "tlx.3lift.com"]
    hosts = ["tpc.googlesyndication.com", "img.3lift.com", *refused]
    assert _refused(lists, "https://news.example/", hosts) == refused


def test_each_switch_has_its_own_lists(lists):
    hosts = ["ads.example", "bad.example"]
    assert _refused(lists, "https://news.example/", hosts, kinds = ("ads",)) == ["ads.example"]
    assert _refused(lists, "https://news.example/", hosts, kinds = ("harmful",)) == ["bad.example"]
    assert (
        _run(
            "console.log(JSON.stringify(blocker(data)))",
            {"url": "https://a.example/", "block": None},
        )
        is None
    )


def test_every_host_of_a_long_list_is_found_again():
    hosts = [f"host{i}.example{i % 7}.com" for i in range(5000)]
    lists = lists_mod.Blocklists(
        {"easylist.txt": lists_mod.parse("".join(f"||{host}^\n" for host in hosts))}
    )
    others = [f"other{i}.test{i % 7}.org" for i in range(5000)]
    assert _refused(lists, "https://news.example/", hosts + others) == hosts


def test_html_is_cleaned_before_it_is_parsed(lists):
    html = (
        '<script async src="https://ads.example/a.js"></script>'
        "<img alt='>' src=//cdn.ads.example/p.gif width=1>"
        "<iframe src='https://ads.example/f.html'></iframe>"
        '<link rel="stylesheet" href="https://ads.example/a.css">'
        '<a href="https://ads.example/">stays a link</a>'
        '<img data-src="https://ads.example/lazy.png" src="/own.png">'
        '<script src="https://ok.ads.example/a.js"></script>'
        '<img src="/own.png" srcset="/own.png 1x,https://ads.example/a.png 2x">'
        '<source srcset="https://cdn.example/w_2,q_9/a.png 1x, /b.png 2x">'
        '<script src="https:&#x2F;&#x2F;ads.example&#x2F;a.js"></script>'
        "<img src='https&colon;&sol;&sol;&#97;ds.example/a.gif?a=1&amp;b=2'>"
        '<img src="https://cdn.example/a.png?a=1&amp;b=2&#99999999;">'
    )
    cleaned = _run(
        "console.log(JSON.stringify(blocker(data.cfg).clean(data.html)))",
        {"cfg": _config(lists, "https://news.example/"), "html": html},
    )
    assert cleaned == (
        '<script async src="blob:null/blocked"></script>'
        "<img alt='>' src=blob:null/blocked width=1>"
        "<iframe src='about:blank'></iframe>"
        '<link rel="stylesheet" href="blob:null/blocked">'
        '<a href="https://ads.example/">stays a link</a>'
        '<img data-src="https://ads.example/lazy.png" src="/own.png">'
        '<script src="https://ok.ads.example/a.js"></script>'
        '<img src="/own.png" srcset="blob:null/blocked">'
        '<source srcset="https://cdn.example/w_2,q_9/a.png 1x, /b.png 2x">'
        '<script src="blob:null/blocked"></script>'
        "<img src='blob:null/blocked'>"
        '<img src="https://cdn.example/a.png?a=1&amp;b=2&#99999999;">'
    )


def test_an_ad_exception_never_opens_a_harmful_site(lists, monkeypatch):
    assert lists.harmful("www.bad.example")
    assert lists.harmful("worse.example.")
    asked = browser_mod.BrowserFetchRequest(url = "https://news.example/", block_harmful = True)
    monkeypatch.setattr(lists_mod, "current", lambda: lists)
    assert browser_mod._harmful(asked, "https://www.%62ad.example/")
    assert not lists.harmful("ads.example")
    assert not lists.harmful("example")


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """The module as a new process has it, with its folder in tmp_path."""
    for name, value in {
        "_current": None,
        "_lists": {},
        "_asked_at": {},
        "_refreshing": False,
        "_ready": threading.Event(),
    }.items():
        monkeypatch.setattr(lists_mod, name, value)
    monkeypatch.setattr(lists_mod, "_path", lambda source: tmp_path / source.file)
    monkeypatch.setattr(
        lists_mod,
        "SOURCES",
        (
            lists_mod.Source("easylist.txt", "https://a.test/easylist", 2),
            lists_mod.Source("urlhaus.txt", "https://a.test/urlhaus", 1, harmful = True),
        ),
    )
    return tmp_path


def _served(monkeypatch, answers):
    asked = []

    class Response(io.BytesIO):
        headers = {}

        def __init__(self, url, text):
            super().__init__(text.encode())
            self.url = url

        def geturl(self):
            return self.url

    def urlopen(request, timeout):
        asked.append(request.full_url)
        answer = answers[request.full_url.rpartition("/")[2]]
        if isinstance(answer, Exception):
            raise answer
        return Response(request.full_url, answer)

    monkeypatch.setattr(lists_mod.urllib.request, "urlopen", urlopen)
    return asked


def test_lists_are_downloaded_once_and_kept(fresh, monkeypatch):
    asked = _served(monkeypatch, {"easylist": "||a.test^\n||b.test^\n", "urlhaus": "||c.test^\n"})
    assert lists_mod.current().harmful("c.test")
    assert lists_mod.current() is lists_mod.current()
    assert sorted(asked) == ["https://a.test/easylist", "https://a.test/urlhaus"]
    for thread in threading.enumerate():
        if thread.name == "browser-blocklists":
            thread.join()
    # The next start reads the saved ones.
    for name, value in {
        "_current": None,
        "_lists": {},
        "_asked_at": {},
        "_ready": threading.Event(),
    }.items():
        monkeypatch.setattr(lists_mod, name, value)
    assert lists_mod.current().harmful("c.test")
    assert len(asked) == 2


def test_an_answer_that_is_not_the_list_is_left_out(fresh, monkeypatch):
    _served(
        monkeypatch,
        {"easylist": "<html>Sign in to this network</html>", "urlhaus": OSError("no route")},
    )
    assert lists_mod.current() is None
    assert list(fresh.iterdir()) == []


def test_a_harmful_page_is_not_fetched(lists, monkeypatch):
    monkeypatch.setattr(lists_mod, "current", lambda: lists)
    monkeypatch.setattr(lists_mod, "prepare", lambda: None)
    fetched = []
    monkeypatch.setattr(
        browser_mod,
        "_fetch_url_raw",
        lambda url, **_: (fetched.append(url), ("offline", b"", ""))[1],
    )

    def status(url, **asked):
        with pytest.raises(HTTPException) as error:
            browser_mod._fetch_and_build(
                browser_mod.BrowserFetchRequest(url = url, **asked), threading.Event()
            )
        return error.value.status_code

    assert status("https://www.bad.example/login", block_harmful = True) == 403
    assert fetched == []
    assert status("https://www.bad.example/login", block_ads = True) == 502
    assert len(fetched) == 1


def test_a_redirect_to_a_harmful_page_stops_there(lists, monkeypatch):
    monkeypatch.setattr(lists_mod, "current", lambda: lists)
    monkeypatch.setattr(lists_mod, "prepare", lambda: None)
    monkeypatch.setattr(
        browser_mod,
        "_fetch_url_raw",
        lambda url, on_redirect, **_: (
            on_redirect("https://bad.example/", "GET", False, None),
            b"",
            "",
        ),
    )
    with pytest.raises(HTTPException) as error:
        browser_mod._fetch_and_build(
            browser_mod.BrowserFetchRequest(url = "https://news.example/", block_harmful = True),
            threading.Event(),
        )
    assert error.value.status_code == 403
    assert error.value.detail["harmful"] is True


@pytest.mark.parametrize("asked", [True, False])
def test_a_page_brings_the_rules_of_its_own_site(lists, monkeypatch, asked):
    monkeypatch.setattr(lists_mod, "current", lambda: lists)
    monkeypatch.setattr(lists_mod, "prepare", lambda: None)

    def fetch(url, meta_out, **_):
        meta_out["url"] = "https://video.example/"
        return None, b"<p>hello</p>", "text/html"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fetch)
    response = browser_mod._fetch_and_build(
        browser_mod.BrowserFetchRequest(url = "https://v.example/", block_ads = asked),
        threading.Event(),
    )
    block = json.loads(response.body)["block"]
    if not asked:
        assert block is None
        return
    assert block["version"] == lists.version
    assert ["player.ads.example", False, True, False] in block["rules"]


def test_a_listed_module_script_is_not_fetched_for_the_page(lists, monkeypatch):
    monkeypatch.setattr(lists_mod, "current", lambda: lists)
    monkeypatch.setattr(lists_mod, "prepare", lambda: None)
    monkeypatch.setattr(browser_mod, "_module_cached", lambda key: (False, None))
    page = "".join(
        f'<script type="module" src="https://{host}/a.js"></script>'
        for host in ("ads.example", "cdn.example", "moved.example")
    )
    fetched = []

    def fetch(url, meta_out, on_redirect, **_):
        meta_out["url"] = url
        if url == "https://news.example/":
            return None, page.encode(), "text/html"
        fetched.append(url)
        if "moved" in url and (error := on_redirect("https://ads.example/b.js", "GET", False, {})):
            return error, b"", ""
        return None, b"ready()", "text/javascript"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fetch)

    def shown(**asked):
        fetched.clear()
        request = browser_mod.BrowserFetchRequest(url = "https://news.example/", **asked)
        response = browser_mod._fetch_and_build(request, threading.Event())
        return json.loads(response.body)["html"].count("ready()")

    assert shown(block_ads = True) == 1
    assert sorted(fetched) == ["https://cdn.example/a.js", "https://moved.example/a.js"]
    assert shown() == 3
