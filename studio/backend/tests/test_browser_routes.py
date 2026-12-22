# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The chat's browser panel: pages come back through the SSRF-guarded fetcher and render in an
isolated, opaque-origin shell that a page cannot navigate out from under the proxy."""

import asyncio
import codecs
import json
import threading
import time
from email.message import Message

import pytest
from fastapi import HTTPException

import routes.browser as browser_mod


def test_the_shell_is_isolated():
    import main

    csp = asyncio.run(browser_mod.browser_frame()).headers["content-security-policy"]
    assert "sandbox allow-scripts allow-forms;" in csp
    assert "allow-same-origin" not in csp
    for directive in ("object-src 'none';", "form-action 'none';", "upgrade-insecure-requests;"):
        assert directive in csp
    assert "frame-ancestors 'self'" in csp
    assert csp.rstrip().endswith("treat-as-public-address")
    for part in csp.split(";"):
        name, *sources = part.split()
        if name.endswith("-src"):
            assert "http:" not in sources and "ws:" not in sources, name
    assert browser_mod.BROWSER_FRAME_PATH in main._FRAME_SHELL_PATHS
    assert "X-Unsloth-Browser-Kind" in browser_mod.EXPOSED_HEADERS


def test_the_shells_page_may_go_fullscreen_without_leaving_its_sandbox():
    shell = browser_mod._FRAME_HTML
    assert 'page.setAttribute("sandbox", "allow-scripts allow-forms");' in shell
    assert 'page.setAttribute("allowfullscreen", "");' in shell
    assert "allow-same-origin" not in shell


def test_the_shells_page_may_copy_to_the_clipboard_but_not_read_it():
    shell = browser_mod._FRAME_HTML
    assert 'page.setAttribute("allow", "clipboard-write");' in shell
    assert shell.count('setAttribute("allow",') == 1 and "page.allow" not in shell
    assert "clipboard-read" not in shell


def test_the_print_shell_runs_only_its_own_script():
    import base64
    import hashlib

    import main

    response = asyncio.run(browser_mod.browser_print())
    csp = response.headers["content-security-policy"]
    digest = base64.b64encode(hashlib.sha256(browser_mod._PRINT_SCRIPT.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}';" in csp
    assert "unsafe-inline' https" not in csp.split("script-src")[1].split(";")[0]
    assert "sandbox allow-scripts allow-modals;" in csp
    assert "allow-same-origin" not in csp and "connect-src" not in csp
    assert csp.startswith("default-src 'none';")
    assert browser_mod._PRINT_SCRIPT in response.body.decode()
    for guard in (
        "event.source !== parent",
        'copy.querySelectorAll("script, iframe, frame, frameset, object, embed, meta[http-equiv]")',
        "if (/^on/i.test(attribute.name)) node.removeAttribute(attribute.name);",
    ):
        assert guard in browser_mod._PRINT_SCRIPT, guard
    assert browser_mod.BROWSER_PRINT_PATH in main._FRAME_SHELL_PATHS


def test_the_shell_guards():
    shell = browser_mod._FRAME_HTML
    for guard in (
        "if (event.source !== parent) return;",
        "event.source === page.contentWindow",
        'if (data && data.type === "unsloth:browser-command") page.contentWindow.postMessage(data, "*");',
        "page.srcdoc = inject(data.html, base + script)",
        'if (raw.startsWith("#"))',
        "navigator.userActivation?.isActive !== false",
        "if (title === lastTitle) return;",
        "titleObserver.observe(document.head",
        'post({ type: "upload" }); return;',
        'event.effectiveDirective !== "frame-src"',
        "if (raw.length > 1) followHash(raw);",
        "if (result === false) cancelled = true;",
    ):
        assert guard in shell, guard
    assert shell.index("document.body.appendChild(page)") < shell.index(
        "lock.content = \"frame-src 'none'\""
    )
    assert "document.write(" not in shell
    assert "observe(document.documentElement" not in shell
    assert shell.count("unlessCancelled(event, ") == 2
    assert "requestSubmit = " not in shell


def test_trusted_input_uses_a_private_channel():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    assert "if (event.isTrusted && (!scriptedEdit || editingKey)) edited(true);" in boot
    assert "inputChannel.port1.postMessage.bind(inputChannel.port1)" in boot
    assert "if (!samePage(next)) edited(false);" in boot
    assert 'removeEventListener("input"' not in boot


def test_the_shell_tells_the_panel_when_the_sandbox_refuses_a_feature():
    # Checked in Chromium, Firefox and WebKit, as this suite has no browser to run the shell in.
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    assert boot.count('post({ type: "needsBrowser" });') == 1
    for guard in (
        "if (refused) return;",
        'for (const name of ["open", "deleteDatabase", "databases"])',
        "IDBFactory.prototype[name] = function (...args) {",
        'if (error?.name !== "SecurityError") return false;',
        "refusals.add(error);",
        'return name === "databases" ? result.catch(',
        "if (event.error ? refusals.has(event.error) : indexedDbThrew) tellRefused();",
        "if (refusals.has(event.reason)) tellRefused();",
        'for (const type of ["fullscreenerror", "webkitfullscreenerror"])',
        "if (!document.fullscreenEnabled) tellRefused();",
    ):
        assert guard in boot, guard
    assert boot.index("IDBFactory.prototype[name] = ") < boot.index("const shellPathname")
    assert "securityError(" not in boot
    # The page may replace DOMException or Promise before it touches IndexedDB.
    assert "instanceof DOMException" not in boot and "instanceof Promise" not in boot


def test_the_shell_counts_the_pages_requests_and_maps_srcdoc_paths():
    shell = browser_mod._FRAME_HTML
    # Inside boot, where cfg and post exist, before any page script can capture fetch.
    assert "/* BROWSER_NETWORK_JS */" not in shell
    assert shell.index("const nativeFetch = window.fetch.bind(window);") < shell.index(
        "const shellPathname"
    )
    for guard in (
        "return nativeFetch(input, init).finally(done);",
        "/^(?:about:)?srcdoc(?=[?#]|$)/",
        "/^\\/?cdoc(?=[?#]|$)/",
        # Back to Next.js's first route would otherwise route to /cdoc and crash the page.
        "if (state?.__N && state.as === raw) state = { ...state, as: path };",
    ):
        assert guard in shell, guard


def test_the_shells_base_follows_the_router_only_without_a_page_base():
    # Without a page base, browsers resolve against the document URL (checked in Chromium).
    shell = browser_mod._FRAME_HTML
    assert "ownBase: data.ownBase === true" in shell
    assert "anyOrigin: data.anyOrigin === true" in shell
    assert 'cfg.url && !cfg.ownBase ? document.querySelector("base") : null' in shell
    assert shell.index("pageUrl = next;") < shell.index(
        'routedBase?.setAttribute("href", pageUrl);'
    )


def test_the_pages_history_stays_out_of_studios():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    assert "history.pushState" not in boot and "originalPush" not in boot
    for guard in (
        'if (method === "pushState") pushRoute(state, title, next);',
        "history.back = () => history.go(-1);",
        "history.forward = () => history.go(1);",
        'post({ type: step < 0 ? "back" : "forward" });',
        'dispatchEvent(new PopStateEvent("popstate", { state: history.state }));',
    ):
        assert guard in boot, guard


def test_an_anchor_jump_is_a_back_step_that_returns_to_the_same_spot():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    follow = boot[boot.index("const followHash = ") : boot.index("const navigate = ")]
    assert 'if (next.href !== pageUrl) pushRoute(null, "", next.href);' in follow
    assert follow.index("pushRoute(") < follow.index("scrollToHash(hash);")
    for guard in (
        "routes[route].scroll = { x: scrollX, y: scrollY };",
        'if (target.scroll && history.scrollRestoration !== "manual") scrollTo(target.scroll.x, target.scroll.y);',
        'post({ type: "history", back: Boolean(routes[stepFrom(-1)]), forward: Boolean(routes[stepFrom(1)]) });',
        "routes[route].skip = navigator.userActivation?.hasBeenActive === false;",
        "const to = stepFrom(data.delta === -1 ? -1 : 1);",
        'post({ type: to < route ? "back" : "forward" });',
    ):
        assert guard in boot, guard


def test_a_fresh_page_reports_its_history_and_skips_entries_only_until_the_reader_acts():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    report = boot[
        boot.index("const report = () => {") : boot.index('if (document.readyState === "loading")')
    ]
    # A remounted frame starts with one route: the panel must not keep the old frame's Back and Forward.
    assert (
        report.index('type: "loaded"')
        < report.index("tellHistory();")
        < report.index("if (cfg.scroll && ")
    )
    # As Chromium's intervention: a gesture at any time makes the page's entries reachable again.
    assert (
        "while (routes[to]?.skip && navigator.userActivation?.hasBeenActive === false) to += step;"
        in boot
    )
    assert (
        "isActive === false"
        not in boot[boot.index("const routes = ") : boot.index("const moveRoute = ")]
    )


def test_moving_between_fragments_fires_hashchange_for_hash_routers():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    assert (
        'dispatchEvent(new HashChangeEvent("hashchange", { oldURL: from, newURL: pageUrl }));'
        in boot
    )
    assert 'location.href.split("#")[0] + new URL(next).hash' in boot
    move = boot[boot.index("const moveRoute = ") : boot.index("for (const method of")]
    assert move.index('new PopStateEvent("popstate"') < move.index("tellHashChange(from);")
    follow = boot[boot.index("const followHash = ") : boot.index("const navigate = ")]
    assert follow.index("scrollToHash(hash);") < follow.index("tellHashChange(from);")


def test_a_scripts_fragment_change_is_a_back_step_of_the_page():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    # location.hash = "..." (AngularJS, hand-rolled hash routers) is a native push: history.back() must undo it.
    start = boot.index("let nativeLength = history.length;")
    hashes = boot[start : boot.index("// Catch navigations the click")]
    for guard in (
        "if (!event.isTrusted) return;",
        "const pushed = history.length > nativeLength;",
        'if (pushed) pushRoute(history.state, "", next.href);',
        # A location.replace redirect stays one step, so Back cannot land on it and redirect again.
        'setRoute(history.state, "", next.href);',
    ):
        assert guard in hashes, guard


def test_a_page_that_manages_its_own_scroll_is_left_where_it_puts_itself():
    shell = browser_mod._FRAME_HTML
    assert 'if (cfg.scroll && history.scrollRestoration !== "manual") {' in shell


def test_the_shell_reports_and_restores_where_the_page_was_scrolled():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    for guard in (
        'post({ type: "scroll", x: scrollX, y: scrollY });',
        'if (scrollTimer && message.type === "navigate") reportScroll();',
        "scrollTimer ||= setTimeout(reportScroll, 200);",
        "const restore = () => scrollTo(cfg.scroll.x, cfg.scroll.y);",
        'addEventListener("load", () => { if (scrollY === settled) restore(); }, { once: true });',
    ):
        assert guard in boot, guard
    assert boot.index("if (cfg.scroll && ") < boot.index(
        "} else if (new URL(pageUrl).hash) scrollToHash("
    )
    assert "scroll: data.scroll || null" in shell


def test_paths_resolved_against_the_shells_location_land_on_the_page():
    shell = browser_mod._FRAME_HTML
    boot = shell[shell.index("const boot = ") : shell.index("const escapeAttr")]
    assert "window.URL = new Proxy(NativeURL, {" in boot
    assert 'if (base === "null") args = [args[0], new NativeURL(pageUrl).origin];' in boot
    assert "else if (/^about:srcdoc(?=[?#]|$)/.test(base)) args = [args[0], pageUrl];" in boot
    assert "return Reflect.construct(target, args, newTarget);" in boot
    assert boot.index("window.URL = ") < boot.index("const nativeFetch")


def test_a_clicked_link_the_page_loads_in_full_is_followed():
    shell = browser_mod._FRAME_HTML
    assert 'if (!raw.startsWith("#")) post({ type: "linkClick", url: resolve(raw) });' in shell
    assert (
        'if (event.data.type === "linkClick") clicked = { url: event.data.url, at: Date.now() };'
        in shell
    )
    assert "const FOLLOW_CLICK_MS = 3000;" in shell
    assert (
        "Date.now() - clicked.at < FOLLOW_CLICK_MS && sameOrigin(clicked.url, event.blockedURI)"
        in shell
    )
    assert shell.index('type: "navigate", url: clicked.url') < shell.index(
        'type: "scriptNavigation"'
    )


def test_a_clicked_link_is_followed_after_an_unfollowed_script_navigation():
    shell = browser_mod._FRAME_HTML
    assert 'if (event.effectiveDirective !== "frame-src") return;' in shell
    assert "if (blocked || " not in shell
    assert shell.index('type: "navigate", url: clicked.url') < shell.index("if (blocked) return;")


def test_annotate_code_is_sent_only_when_annotating():
    shell, code = browser_mod._FRAME_HTML, browser_mod._ANNOTATE_JS
    assert "const BLOCK =" in code and "const BLOCK =" not in shell
    assert 'const value = node.type === "password" ? "" : node.value;' in code
    assert code.rstrip().endswith("return { start, stop, forget, number, redraw };")
    assert 'if (data.command === "annotateInstall") install(data.code);' in shell
    assert 'if (annotation || typeof code !== "string"' in shell
    assert shell.index("const compile = Function;") < shell.index("const install = ")
    response = asyncio.run(browser_mod.browser_annotate_script())
    assert response.body.decode() == code
    assert response.media_type.startswith("text/javascript")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_prepare_page_strips_what_would_escape_the_sandbox():
    page = (
        '<html><head><base href="/docs/">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'">'
        '<meta http-equiv="refresh" content="2; url=next.html">'
        '<meta charset="utf-8"><title>t</title></head><body></body></html>'
    )
    html, base, refresh = browser_mod._prepare_page(page, "https://example.com/a/b")
    assert "<base" not in html and "Content-Security-Policy" not in html and "refresh" not in html
    assert '<meta charset="utf-8">' in html
    assert base == "https://example.com/docs/"
    assert refresh == {"delay": 2.0, "url": "https://example.com/docs/next.html"}
    slow = '<meta http-equiv="refresh" content="600; url=/later">'
    assert browser_mod._prepare_page(slow, "https://example.com/")[2] is None
    bad = '<base href="http://[bad"><meta http-equiv="refresh" content="1; url=http://[bad">'
    assert browser_mod._prepare_page(bad, "https://example.com/a")[1:] == (
        "https://example.com/a",
        None,
    )


def test_prepare_page_leaves_inert_base_and_refresh_tags_alone():
    page = (
        '<noscript><meta http-equiv="refresh" content="0; url=/nojs"></noscript>'
        '<!-- <meta http-equiv="refresh" content="0; url=/old"> -->'
        "<script>var s = \"<base href='https://evil.example/'>\";</script>"
        '<textarea><base href="https://evil.example/"></textarea>'
        '<template><meta http-equiv="refresh" content="0; url=/tpl"></template>'
        '<meta http-equiv="refresh" content="1; url=/live"><p>x</p>'
    )
    html, base, refresh = browser_mod._prepare_page(page, "https://example.com/a/")
    assert base is None
    assert refresh == {"delay": 1.0, "url": "https://example.com/live"}
    assert "url=/nojs" in html and "url=/old" in html and "url=/tpl" in html
    assert "<base href='https://evil.example/'>" in html
    assert '<textarea><base href="https://evil.example/"></textarea>' in html
    assert "url=/live" not in html
    page = '<textarea><base href="https://evil.example/"></textarea><base href="/docs/"><p>y</p>'
    html, base, _ = browser_mod._prepare_page(page, "https://example.com/a/")
    assert base == "https://example.com/docs/"
    assert html == '<textarea><base href="https://evil.example/"></textarea><p>y</p>'


def test_prepare_page_scans_for_inert_text_only_when_a_tag_needs_it(monkeypatch):
    calls = []
    scan = browser_mod._inert_spans
    monkeypatch.setattr(
        browser_mod,
        "_inert_spans",
        lambda *args, **kwargs: calls.append(1) or scan(*args, **kwargs),
    )
    page = '<meta charset="utf-8"><meta http-equiv="X-UA-Compatible" content="IE=edge"><p>x</p>'
    assert browser_mod._prepare_page(page, "https://example.com/")[0] == page
    assert calls == []
    page = '<base href="/d/"><meta http-equiv="refresh" content="1; url=n"><p>x</p>'
    _, base, refresh = browser_mod._prepare_page(page, "https://example.com/")
    assert base == "https://example.com/d/" and refresh["url"] == "https://example.com/d/n"
    assert calls == [1]


@pytest.mark.parametrize("comment", ["<!-->", "<!--->", "<!-- x --!>"])
def test_a_comment_ends_where_the_tokenizer_ends_it(comment):
    page = f'{comment}<base href="/docs/"><meta http-equiv="refresh" content="1; url=next">'
    html, base, refresh = browser_mod._prepare_page(page, "https://example.com/a/")
    assert base == "https://example.com/docs/"
    assert refresh == {"delay": 1.0, "url": "https://example.com/docs/next"}
    assert html == comment


def test_custom_elements_named_like_raw_text_ones_are_not_inert():
    page = (
        "<title-bar>x</title-bar><template-card></template-card><script-loader></script-loader>"
        '<base href="/docs/"><meta http-equiv="refresh" content="1; url=next">'
    )
    html, base, refresh = browser_mod._prepare_page(page, "https://example.com/a/")
    assert base == "https://example.com/docs/"
    assert refresh == {"delay": 1.0, "url": "https://example.com/docs/next"}
    assert "<base" not in html and "refresh" not in html


@pytest.mark.parametrize(
    "inside",
    [
        '<script>const s = "<template>";</script>',
        "<!-- <template> -->",
        "<textarea><template></textarea>",
        '<div title="<script>"></div>',
        "<a data-x='<template>'>x</a><template-card></template-card>",
        "<template><base href='https://evil.example/'></template>",
    ],
)
def test_a_template_ends_where_the_parser_ends_it(inside):
    page = (
        f"<template>{inside}</template>"
        '<base href="/docs/"><meta http-equiv="refresh" content="1; url=next">'
    )
    _, base, refresh = browser_mod._prepare_page(page, "https://example.com/a/")
    assert base == "https://example.com/docs/"
    assert refresh == {"delay": 1.0, "url": "https://example.com/docs/next"}


def test_a_custom_element_named_like_template_does_not_close_it():
    page = (
        '<template><template-card></template-card><base href="https://evil.example/"></template>'
        '<base href="/docs/">'
    )
    assert browser_mod._prepare_page(page, "https://example.com/a/")[1] == (
        "https://example.com/docs/"
    )


def test_a_failed_fetch_of_an_unparseable_address_still_answers_502():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as caught:
        browser_mod._build_response("http://[bad", "Invalid host", b"", "", {})
    assert caught.value.status_code == 502
    quoted = '<meta http-equiv="Content-Security-Policy" content="a<b>c"><p>x</p>'
    assert browser_mod._prepare_page(quoted, "https://example.com/")[0] == "<p>x</p>"


def test_prepare_page_is_linear_on_unclosed_tags():
    # Unclosed "<meta" runs were quadratic, holding the GIL (and so the whole backend) for minutes.
    start = time.monotonic()
    # 23 s quadratic, a few ms linear: room for a loaded CI box without losing the regression.
    browser_mod._prepare_page("<meta<base" * 80_000, "https://example.com/")
    browser_mod._prepare_page("<template>" + "<meta<base" * 80_000, "https://example.com/")
    browser_mod._prepare_page("<p>x</p><a" + "b" * 400_000, "https://example.com/")
    browser_mod._prepare_page("<template><a" + "b" * 400_000, "https://example.com/")
    assert time.monotonic() - start < 5


def test_decode_prefers_the_header_then_the_meta_charset():
    body = "café".encode("latin-1")
    assert browser_mod._decode_html(body, "latin-1") == "café"
    assert browser_mod._decode_html(b'<meta charset="latin-1">' + body, None).endswith("café")


def test_legacy_labels_and_unlabelled_pages_decode_as_windows_1252():
    quoted = "\u201cquoted\u201d \u2014 caf\u00e9".encode("cp1252")
    assert browser_mod._decode_html(quoted, "ISO-8859-1") == "\u201cquoted\u201d \u2014 caf\u00e9"
    assert browser_mod._decode_html(quoted, None) == "\u201cquoted\u201d \u2014 caf\u00e9"


def test_an_unquoted_refresh_is_followed():
    _, _, refresh = browser_mod._prepare_page(
        "<meta http-equiv=refresh content=0;url=/next><p>x</p>", "https://example.com/a"
    )
    assert refresh == {"delay": 0.0, "url": "https://example.com/next"}


def _fetch(
    monkeypatch,
    result,
    meta = None,
):
    calls = []

    def fake_fetch(url, **kwargs):
        calls.append(kwargs)
        kwargs["meta_out"].update(meta or {})
        return result

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    return calls


class _Client:
    def __init__(
        self,
        disconnected = False,
        headers = None,
    ):
        self.disconnected = disconnected
        self.headers = headers or {}

    async def is_disconnected(self):
        return self.disconnected


def _call(client = None, **request):
    request.setdefault("url", "https://example.com/")
    return asyncio.run(
        browser_mod.browser_fetch(
            browser_mod.BrowserFetchRequest(**request), client or _Client(), current_subject = "user"
        )
    )


def test_html_comes_back_as_json_with_its_final_url(monkeypatch):
    _fetch(
        monkeypatch,
        (None, b"<html><head><title>x</title></head></html>", "text/html"),
        {"url": "https://example.com/final", "charset": "utf-8"},
    )
    response = _call(url = "example.com")
    assert response.headers["x-unsloth-browser-kind"] == "html"
    payload = json.loads(response.body)
    assert payload["url"] == payload["base"] == "https://example.com/final"
    assert payload["ownBase"] is False
    assert payload["anyOrigin"] is False
    assert "<title>x</title>" in payload["html"]


@pytest.mark.parametrize(
    "allow, any_origin", [("*", True), ("null", True), ("https://a.test", False)]
)
def test_a_page_whose_site_answers_any_origin_says_so(monkeypatch, allow, any_origin):
    # The shell then leaves the page's own-site requests to the browser, which can read them.
    _fetch(
        monkeypatch,
        (None, b"<html></html>", "text/html"),
        {"url": "https://example.com/", "charset": "utf-8", "allow_origin": allow},
    )
    assert json.loads(_call(url = "example.com").body)["anyOrigin"] is any_origin


def test_a_page_base_equal_to_its_url_is_still_its_own(monkeypatch):
    # <base href="/"> on the site root: the shell must keep it fixed when the router moves.
    _fetch(
        monkeypatch,
        (None, b'<html><head><base href="/"></head></html>', "text/html"),
        {"url": "https://example.com/", "charset": "utf-8"},
    )
    payload = json.loads(_call(url = "example.com").body)
    assert payload["url"] == payload["base"] == "https://example.com/"
    assert payload["ownBase"] is True
    assert browser_mod._prepare_page('<base href="">', "https://example.com/a")[1] == (
        "https://example.com/a"
    )
    assert browser_mod._prepare_page('<base target="_blank">', "https://example.com/a")[1] is None


def test_raw_text_is_transcoded_from_its_charset(monkeypatch):
    body = "a,café\n".encode("latin-1")
    _fetch(
        monkeypatch,
        (None, body, "text/csv"),
        {"url": "https://example.com/c.csv", "charset": "iso-8859-1"},
    )
    response = _call(url = "https://example.com/c.csv")
    assert response.body.decode("utf-8") == "a,café\n"
    assert response.headers["content-type"] == "text/csv; charset=utf-8"


@pytest.mark.parametrize(
    "body, text",
    [
        ("a,café\n".encode("utf-8"), "a,café\n"),
        ("a,caf\xe9\n".encode("cp1252"), "a,café\n"),
        (codecs.BOM_UTF8 + "a,café\n".encode("utf-8"), "a,café\n"),
        (codecs.BOM_UTF16_LE + "a,café\n".encode("utf-16-le"), "a,café\n"),
    ],
)
def test_unlabelled_raw_text_is_read_as_a_browser_would(monkeypatch, body, text):
    _fetch(monkeypatch, (None, body, "text/plain"), {"url": "https://example.com/x.txt"})
    response = _call(url = "https://example.com/x.txt")
    assert response.body == text.encode("utf-8")
    assert response.headers["content-type"] == "text/plain; charset=utf-8"


def test_html_behind_a_bom_without_a_content_type_is_a_page(monkeypatch):
    body = codecs.BOM_UTF8 + b"<!DOCTYPE html><html><body><p>hi</p></body></html>"
    _fetch(monkeypatch, (None, body, ""), {"url": "https://example.com/"})
    response = _call(url = "https://example.com/")
    assert response.headers[browser_mod.KIND_HEADER] == "html"
    assert "<p>hi</p>" in json.loads(response.body)["html"]


@pytest.mark.parametrize(
    "text, label, encoding",
    [("a,😀\n", "utf-32", "utf-32"), ("a,Ç\n", "ibm437", "cp437")],
)
def test_raw_text_is_transcoded_from_non_whatwg_charsets(monkeypatch, text, label, encoding):
    _fetch(
        monkeypatch,
        (None, text.encode(encoding), "text/plain"),
        {"url": "https://example.com/x.txt", "charset": label},
    )
    response = _call(url = "https://example.com/x.txt")
    assert response.body == text.encode("utf-8")
    assert response.headers["content-type"] == "text/plain; charset=utf-8"


@pytest.mark.parametrize(
    "text, label, encoding",
    [
        ("<p>朱镕基 中央广播电视总台</p>", "gb2312", "gbk"),
        ("<p>丸数字①の日本語</p>", "shift_jis", "cp932"),
        ("<p>똠방각하 한국어</p>", "euc-kr", "cp949"),
        ("<p>廣東話嘅中文</p>", "big5", "big5hkscs"),
    ],
)
def test_a_page_decodes_as_browsers_read_its_label(monkeypatch, text, label, encoding):
    page = f"<html><meta charset={label}>{text}</html>"
    _fetch(
        monkeypatch,
        (None, page.encode(encoding), "text/html"),
        {"url": "https://example.com/", "charset": label},
    )
    assert text in json.loads(_call().body)["html"]
    assert browser_mod._decode_html(page.encode(encoding), None) == page


def test_a_stray_byte_does_not_garble_a_labelled_page(monkeypatch):
    body = "<p>नमस्ते दुनिया</p><p>हिन्दी ".encode("utf-8") + b"\xff" + " पाठ</p>".encode("utf-8")
    _fetch(
        monkeypatch, (None, body, "text/html"), {"url": "https://example.com/", "charset": "utf-8"}
    )
    html = json.loads(_call().body)["html"]
    assert "<p>नमस्ते दुनिया</p><p>हिन्दी \ufffd पाठ</p>" in html
    assert html.count("\ufffd") == 1


def test_a_malformed_header_charset_does_not_fall_through_to_meta_or_utf8(monkeypatch):
    body = b"<html><meta charset=utf-8><p>\xc2\x81</p></html>"
    _fetch(
        monkeypatch,
        (None, body, "text/html"),
        {"url": "https://example.com/", "charset": "shift_jis"},
    )
    html = json.loads(_call().body)["html"]
    assert "<p>\uff82\ufffd</p>" in html
    assert "\x81" not in html


def test_a_commented_meta_charset_is_ignored(monkeypatch):
    body = b"<!-- <meta charset=shift_jis> --><p>caf\xc3\xa9</p>"
    _fetch(
        monkeypatch,
        (None, body, "text/html"),
        {"url": "https://example.com/", "charset": None},
    )
    assert "<p>café</p>" in json.loads(_call().body)["html"]


@pytest.mark.parametrize(
    "body, charset",
    [
        (b"<html><p>caf\xc3\xa9</p></html>", "undefined"),
        (b"<html><meta charset=undefined><p>caf\xc3\xa9</p></html>", None),
    ],
)
def test_a_page_with_an_undecodable_charset_still_renders(monkeypatch, body, charset):
    _fetch(
        monkeypatch, (None, body, "text/html"), {"url": "https://example.com/", "charset": charset}
    )
    assert "<p>café</p>" in json.loads(_call().body)["html"]


@pytest.mark.parametrize("charset", ["undefined", "idna"])
def test_text_with_an_undecodable_charset_passes_through(monkeypatch, charset):
    body = "a,café\n".encode("utf-8")
    _fetch(
        monkeypatch,
        (None, body, "text/csv"),
        {"url": "https://example.com/c.csv", "charset": charset},
    )
    assert _call(url = "https://example.com/c.csv").body == body


def test_other_bodies_pass_through_untouched(monkeypatch):
    pdf = b"%PDF-1.7\n..."
    _fetch(monkeypatch, (None, pdf, "application/pdf"), {"url": "https://example.com/p.pdf"})
    response = _call(url = "https://example.com/p.pdf")
    assert response.headers["x-unsloth-browser-kind"] == "raw"
    assert response.headers["x-unsloth-browser-url"] == "https://example.com/p.pdf"
    assert response.body == pdf and response.media_type == "application/pdf"
    assert response.headers["content-security-policy"] == "sandbox"
    assert "x-unsloth-browser-filename" not in response.headers


def test_a_download_keeps_the_servers_file_name(monkeypatch):
    meta = {"url": "https://example.com/download?id=1", "filename": "../x/re\x07port 1.pdf"}
    _fetch(monkeypatch, (None, b"%PDF", "application/pdf"), meta)
    assert _call().headers["x-unsloth-browser-filename"] == "report%201.pdf"
    assert browser_mod.NAME_HEADER in browser_mod.EXPOSED_HEADERS


@pytest.mark.parametrize(
    "disposition, attachment",
    [
        ("attachment; filename=x.csv", True),
        ('Attachment ; filename="x.csv"', True),
        ("inline; filename=x.csv", False),
        (None, False),
    ],
)
def test_an_attachment_is_marked_so_the_panel_saves_it(monkeypatch, disposition, attachment):
    headers = [("Content-Type", "text/csv")] + (
        [("Content-Disposition", disposition)] if disposition else []
    )
    meta = {"url": "https://example.com/export", "headers": headers}
    _fetch(monkeypatch, (None, b"a,b\n1,2\n", "text/csv"), meta)
    response = _call()
    assert response.headers["x-unsloth-browser-kind"] == "raw"
    assert (response.headers.get("x-unsloth-browser-attachment") == "1") is attachment
    assert browser_mod.ATTACHMENT_HEADER in browser_mod.EXPOSED_HEADERS


def test_an_html_attachment_is_saved_not_shown(monkeypatch):
    page = b"<!doctype html><html><head><base href=/x/></head><body>report</body></html>"
    headers = [("Content-Disposition", 'attachment; filename="report.html"')]
    meta = {"url": "https://example.com/export", "headers": headers, "filename": "report.html"}
    _fetch(monkeypatch, (None, page, "text/html"), meta)
    response = _call()
    assert response.headers["x-unsloth-browser-kind"] == "raw"
    assert response.headers["x-unsloth-browser-attachment"] == "1"
    assert response.headers["x-unsloth-browser-filename"] == "report.html"
    assert response.body == page


def test_fetch_arguments(monkeypatch):
    calls = _fetch(monkeypatch, (None, b"<html></html>", "text/html"))
    _call(method = "POST", body = "q=a+b", max_bytes = 4096)
    assert calls[0]["post_data"] == b"q=a+b"
    assert calls[0]["raw_bytes_max"] == 4096
    assert isinstance(calls[0]["cancel_event"], threading.Event)
    with pytest.raises(Exception):
        browser_mod.BrowserFetchRequest(
            url = "https://example.com/", max_bytes = browser_mod._MAX_BROWSER_FETCH_BYTES + 1
        )


_CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/160.0.0.0 Safari/537.36"
)


def test_pages_load_with_the_viewers_browser_user_agent(monkeypatch):
    calls = _fetch(monkeypatch, (None, b"<html></html>", "text/html"))
    _call(_Client(headers = {"user-agent": _CHROME_UA}))
    assert calls[0]["extra_headers"]["User-Agent"] == _CHROME_UA


@pytest.mark.parametrize(
    "agent",
    [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1",
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/133.0 Mobile/15E148 Safari/605.1.15",
    ],
)
def test_other_browsers_send_their_own_user_agent(monkeypatch, agent):
    calls = _fetch(monkeypatch, (None, b"<html></html>", "text/html"))
    _call(_Client(headers = {"user-agent": agent}))
    assert calls[0]["extra_headers"]["User-Agent"] == agent


@pytest.mark.parametrize(
    "agent",
    [
        None,
        "curl/8.5.0",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko)",
        "Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/160.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11) Chrome/160\r\nX-Injected: 1",
        "Mozilla/5.0 (X11) Chrome/160 " + "a" * 600,
        "Mozilla/5.0 (iPhone) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.3 Mobile/15\u00c9148 Safari/604.1",
    ],
)
def test_a_client_that_is_not_a_browser_gets_the_hosts_default_user_agent(monkeypatch, agent):
    calls = _fetch(monkeypatch, (None, b"<html></html>", "text/html"))
    _call(_Client(headers = {} if agent is None else {"user-agent": agent}))
    assert calls[0]["extra_headers"]["User-Agent"] == browser_mod._DEFAULT_BROWSER_UA
    assert browser_mod._HOST_UA_PLATFORM in browser_mod._DEFAULT_BROWSER_UA


def test_only_unsloth_hosts_get_the_studio_header(monkeypatch):
    calls = _fetch(monkeypatch, (None, b"<html></html>", "text/html"))
    _call()
    headers = calls[0]["host_headers"]
    for host in ("unsloth.ai", "www.unsloth.ai", "docs.UNSLOTH.ai", "unsloth.ai."):
        assert headers(host) == {"X-Unsloth-Studio": "1"}, host
    for host in ("example.com", "notunsloth.ai", "unsloth.ai.example.com", "unsloth.aix"):
        assert headers(host) == {}, host


@pytest.mark.parametrize(
    "result, detail",
    [
        (("Blocked: refusing to fetch non-public address 127.0.0.1.", "", ""), "non-public"),
        ((None, b"x" * (browser_mod._MAX_BROWSER_HTML_BYTES + 1), "text/html"), "byte limit"),
    ],
)
def test_refused_and_oversized_fetches_are_a_bad_gateway(monkeypatch, result, detail):
    _fetch(monkeypatch, result)
    with pytest.raises(HTTPException) as caught:
        _call()
    shown = caught.value.detail
    assert caught.value.status_code == 502
    assert detail in (shown["message"] if isinstance(shown, dict) else shown)


@pytest.mark.parametrize(
    "result, limit",
    [
        (
            (f"(content exceeds the {browser_mod._MAX_BROWSER_FETCH_BYTES} byte limit)", "", ""),
            browser_mod._MAX_BROWSER_FETCH_BYTES,
        ),
        (("(compressed content exceeds the 1000 byte limit)", b"", ""), 1000),
        (
            (None, b"x" * (browser_mod._MAX_BROWSER_HTML_BYTES + 1), "text/html"),
            browser_mod._MAX_BROWSER_HTML_BYTES,
        ),
    ],
)
def test_an_answer_over_the_limit_says_so_and_how_much_fits(monkeypatch, result, limit):
    _fetch(monkeypatch, result)
    with pytest.raises(HTTPException) as caught:
        _call()
    assert caught.value.detail["sizeLimit"] == limit


def test_fetches_run_in_their_own_pool(monkeypatch):
    threads = []

    def fake_fetch(url, **kwargs):
        threads.append(threading.current_thread().name)
        return None, b"<html></html>", "text/html"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    _call()
    assert threads[0].startswith("browser-fetch")


def test_a_closed_request_cancels_the_fetch(monkeypatch):
    seen = {}
    # The route returns 499 before its pool task ends, so wait on the fetch itself; draining with
    # no-ops left a loaded CI worker reading an empty dict (KeyError).
    finished = threading.Event()

    def slow_fetch(url, **kwargs):
        try:
            seen["cancelled"] = kwargs["cancel_event"].wait(5)
        finally:
            finished.set()
        return "cancelled", "", ""

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", slow_fetch)
    with pytest.raises(HTTPException) as caught:
        _call(_Client(disconnected = True))
    assert caught.value.status_code == 499
    assert finished.wait(10), "the pooled fetch never ran"
    assert seen["cancelled"] is True


def test_a_bot_check_is_reported_as_one(monkeypatch):
    _fetch(monkeypatch, ("Failed to fetch URL: HTTP 403 Forbidden", "", ""), {"bot_check": True})
    with pytest.raises(HTTPException) as caught:
        _call()
    assert caught.value.status_code == 502
    assert caught.value.detail == {
        "message": "Failed to fetch URL: HTTP 403 Forbidden",
        "botCheck": True,
    }


def test_bot_checks_are_told_apart_from_plain_refusals():
    from core.inference.tools import _is_bot_check

    def headers(**values):
        message = Message()
        for name, value in values.items():
            message[name.replace("_", "-")] = value
        return message

    assert _is_bot_check(403, headers(cf_mitigated = "challenge"))
    assert _is_bot_check(503, headers(cf_mitigated = "challenge"))
    assert _is_bot_check(403, headers(x_datadome = "protected"))
    assert _is_bot_check(403, headers(Server = "cloudflare"))
    assert not _is_bot_check(429, headers(Server = "cloudflare"))
    assert not _is_bot_check(503, headers(Server = "cloudflare"))
    assert not _is_bot_check(404, headers(Server = "cloudflare"))
    assert not _is_bot_check(403, headers(Server = "nginx"))
    assert not _is_bot_check(403, headers(Server = "cloudflare", cf_cache_status = "DYNAMIC"))


def test_a_byte_order_mark_decides_the_encoding():
    page = "<p>caf\u00e9</p>"
    assert browser_mod._decode_html(page.encode("utf-16"), None) == page
    assert browser_mod._decode_html(b"\xef\xbb\xbf" + page.encode("utf-8"), "iso-8859-1") == page


@pytest.fixture(autouse = True)
def _empty_module_cache(monkeypatch):
    monkeypatch.setattr(browser_mod, "_MODULE_CACHE", browser_mod.OrderedDict())
    monkeypatch.setattr(browser_mod, "_module_cache_chars", 0)


def _modules(
    monkeypatch,
    scripts,
    allow_origin = None,
    cache_control = None,
    age = None,
):
    """Serve each URL in `scripts` as (error, body, content_type); return the URLs fetched."""
    fetched = []

    def fake_fetch(url, **kwargs):
        fetched.append(url)
        if allow_origin is not None:
            kwargs["meta_out"]["allow_origin"] = allow_origin
        kwargs["meta_out"].update(cache_control = cache_control, age = age)
        return scripts.get(url, ("Failed to fetch URL: HTTP 404", "", ""))

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    return fetched


def test_inlined_modules_are_fetched_with_the_pages_user_agent(monkeypatch):
    agents = []

    def fake_fetch(url, **kwargs):
        agents.append(kwargs["extra_headers"]["User-Agent"])
        return None, b"ready()", "text/javascript"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    page = '<script type="module" src="https://example.com/js/agent-check.js"></script>'
    out = browser_mod._inline_module_scripts(page, "https://example.com/", None, _CHROME_UA)
    assert "ready()" in out
    assert agents == [_CHROME_UA]


def test_a_cached_module_is_not_served_to_another_browser(monkeypatch):
    firefox = "Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0"

    agents = []

    def fake_fetch(url, **kwargs):
        agent = kwargs["extra_headers"]["User-Agent"]
        agents.append(agent)
        kwargs["meta_out"].update(cache_control = "max-age=600", age = None)
        return None, f"built({agent.split()[-1]!r})".encode(), "text/javascript"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    page = '<script type="module" src="https://example.com/js/per-browser.js"></script>'
    chrome_out = browser_mod._inline_module_scripts(page, "https://example.com/", None, _CHROME_UA)
    firefox_out = browser_mod._inline_module_scripts(page, "https://example.com/", None, firefox)
    assert "Safari/537.36" in chrome_out
    assert "Firefox/162.0" in firefox_out
    assert (
        browser_mod._inline_module_scripts(page, "https://example.com/", None, _CHROME_UA)
        == chrome_out
    )
    assert agents == [_CHROME_UA, firefox]


def test_self_contained_module_scripts_are_inlined(monkeypatch):
    _modules(
        monkeypatch,
        {
            "https://example.com/js/app.js": (
                None,
                b'customElements.define("x-a", A);s="</script>"',
                "text/javascript",
            )
        },
    )
    page = '<p>hi</p><script type="module" defer src="js/app.js" crossorigin integrity="sha-x" data-k="a>b"></script><p>end</p>'
    out = browser_mod._inline_module_scripts(page, "https://example.com/")
    assert out == (
        '<p>hi</p><script type="module" defer data-k="a>b">'
        'customElements.define("x-a", A);s="<\\/script>"</script><p>end</p>'
    )


@pytest.mark.parametrize(
    "result",
    [
        (None, b'import {a} from "./b.js";a()', "text/javascript"),
        (None, b'const m = await import("./lazy.js")', "application/javascript"),
        (None, b'export * from "./c.js"', "text/javascript"),
        # Resolves against the module's own URL, which inlining would change to the page's.
        (None, b'new Worker(new URL("./w.js", import.meta.url))', "text/javascript"),
        (None, b'import /* webpackChunkName: "lazy" */ ("./chunk.js")', "text/javascript"),
        (None, b'import//x\n("./chunk.js")', "text/javascript"),
        (None, b'export { a } from /* re-export */ "./a.js"', "text/javascript"),
        (None, b'x="<!--";y="<script>"', "text/javascript"),
        (None, b"a()", "text/plain"),
        ("Failed to fetch URL: HTTP 404", "", ""),
    ],
)
def test_modules_that_cannot_be_inlined_keep_their_tag(monkeypatch, result):
    _modules(monkeypatch, {"https://example.com/m.js": result})
    page = '<script type="module" src="/m.js"></script>'
    assert browser_mod._inline_module_scripts(page, "https://example.com/page") == page


def test_only_live_https_module_tags_are_fetched(monkeypatch):
    fetched = _modules(monkeypatch, {})
    page = (
        '<script src="/classic.js"></script>'
        '<script type="module">inline()</script>'
        '<script type="module" src="http://example.com/plain.js"></script>'
        '<!-- <script type="module" src="/old.js"></script> -->'
        '<script type="module" src="/live.js"></script>'
    )
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page
    assert fetched == ["https://example.com/live.js"]


def test_a_fetched_page_gets_its_modules_inlined(monkeypatch):
    def fake_fetch(url, **kwargs):
        if url.endswith(".js"):
            assert kwargs["raw_bytes_max"] == browser_mod._MAX_MODULE_BYTES
            return None, b"ready()", "text/javascript"
        return None, b'<html><script type="module" src="/a.js"></script></html>', "text/html"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    html = json.loads(_call().body)["html"]
    assert '<script type="module">ready()</script>' in html


def _sri(algorithm, body):
    import base64
    import hashlib
    return f"{algorithm}-" + base64.b64encode(hashlib.new(algorithm, body).digest()).decode()


def test_an_inlined_module_still_has_its_integrity_checked(monkeypatch):
    _modules(monkeypatch, {"https://example.com/m.js": (None, b"ready()", "text/javascript")})
    tag = '<script type="module" src="/m.js" integrity="{}"></script>'
    good = tag.format(f"{_sri('sha256', b'other')} {_sri('sha384', b'ready()')}")
    bad = tag.format(f"{_sri('sha256', b'ready()')} {_sri('sha512', b'other')}")
    assert "ready()" in browser_mod._inline_module_scripts(good, "https://example.com/")
    assert browser_mod._inline_module_scripts(bad, "https://example.com/") == bad


def test_modules_any_origin_may_load_keep_their_tag(monkeypatch):
    _modules(
        monkeypatch,
        {"https://cdn.example/m.js": (None, b"ready()", "application/javascript")},
        allow_origin = "*",
    )
    page = '<script type="module" src="https://cdn.example/m.js"></script>'
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page
    # A wildcard doesn't cover a credentialed request.
    credentialed = page.replace("<script ", '<script crossorigin="use-credentials" ')
    out = browser_mod._inline_module_scripts(credentialed, "https://example.com/")
    assert out == '<script type="module">ready()</script>'


def test_a_module_is_fetched_once_for_many_pages(monkeypatch):
    fetched = _modules(
        monkeypatch,
        {"https://example.com/m.js": (None, b"ready()", "text/javascript")},
        cache_control = "public, max-age=31536000, immutable",
    )
    page = '<script type="module" src="/m.js"></script>'
    for _ in range(3):
        assert "ready()" in browser_mod._inline_module_scripts(page, "https://example.com/")
    assert fetched == ["https://example.com/m.js"]


@pytest.mark.parametrize(
    "cache_control, age",
    [
        (None, None),
        ("private, max-age=0", None),
        ("max-age=600, no-cache", None),
        ("no-store", None),
        ("public, max-age=300", "300"),
        ("private, max-age=600", None),
    ],
)
def test_a_module_the_host_says_to_recheck_is_fetched_again(monkeypatch, cache_control, age):
    fetched = _modules(
        monkeypatch,
        {"https://example.com/m.js": (None, b"ready()", "text/javascript")},
        cache_control = cache_control,
        age = age,
    )
    page = '<script type="module" src="/m.js"></script>'
    for _ in range(2):
        assert "ready()" in browser_mod._inline_module_scripts(page, "https://example.com/")
    assert fetched == ["https://example.com/m.js"] * 2


def test_a_module_is_kept_only_while_fresh():
    assert browser_mod._fresh_for("public, max-age=60", "20") == 40
    assert browser_mod._fresh_for("max-age=60, s-maxage=5", None) == 5
    assert browser_mod._fresh_for("max-age=99999999", None) == browser_mod._MODULE_CACHE_TTL_S
    assert browser_mod._fresh_for("max-age=" + "9" * 5000, None) == browser_mod._MODULE_CACHE_TTL_S


def test_inlined_modules_stay_within_the_page_limit(monkeypatch):
    _modules(
        monkeypatch,
        {
            "https://example.com/a.js": (None, b"a" * 60, "text/javascript"),
            "https://example.com/b.js": (None, b"b" * 30, "text/javascript"),
        },
    )
    page = '<script type="module" src="/a.js"></script><script type="module" src="/b.js"></script>'
    monkeypatch.setattr(browser_mod, "_MAX_BROWSER_HTML_BYTES", len(page) + 50)
    out = browser_mod._inline_module_scripts(page, "https://example.com/")
    assert (
        out
        == '<script type="module" src="/a.js"></script><script type="module">'
        + "b" * 30
        + "</script>"
    )


def test_a_module_fetch_that_raises_leaves_the_page_alone(monkeypatch):
    def boom(url, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", boom)
    page = '<p>x</p><script type="module" src="/m.js"></script>'
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page


def test_script_attributes_are_read_from_the_tag_not_from_values(monkeypatch):
    fetched = _modules(
        monkeypatch,
        {
            "https://example.com/main.js": (None, b"main()", "text/javascript"),
            "https://example.com/fallback.js": (None, b"fallback()", "text/javascript"),
            "https://example.com/classic.js": (None, b"classic()", "text/javascript"),
        },
    )
    page = (
        """<script type="module" onerror="this.src='/fallback.js'" src="/main.js"></script>"""
        '<script data-note="type=module" src="/classic.js"></script>'
        '<script type="text/javascript" type="module" src="/classic.js"></script>'
    )
    out = browser_mod._inline_module_scripts(page, "https://example.com/")
    assert out == (
        """<script type="module" onerror="this.src='/fallback.js'">main()</script>"""
        '<script data-note="type=module" src="/classic.js"></script>'
        '<script type="text/javascript" type="module" src="/classic.js"></script>'
    )
    assert fetched == ["https://example.com/main.js"]


@pytest.mark.parametrize(
    "wrap",
    [
        "<textarea>{}</textarea>",
        "<title>{}</title>",
        "<style>{}</style>",
        "<noscript>{}</noscript>",
        "<xmp>{}</xmp>",
        "<textarea>{}",
        "<plaintext>{}",
    ],
)
def test_a_module_tag_written_as_text_is_left_alone(monkeypatch, wrap):
    fetched = _modules(
        monkeypatch, {"https://example.com/m.js": (None, b"ready()", "text/javascript")}
    )
    page = wrap.format('<script type="module" src="/m.js"></script>')
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page
    assert fetched == []


def test_text_elements_in_script_code_dont_hide_later_modules(monkeypatch):
    _modules(monkeypatch, {"https://example.com/m.js": (None, b"ready()", "text/javascript")})
    page = (
        "<script>var css = '<style' + '>'; var t = '<textarea>';</script>"
        "<!-- <title> -->"
        '<textarea><script type="module" src="/m.js"></script></textarea>'
        '<script type="module" src="/m.js"></script>'
    )
    out = browser_mod._inline_module_scripts(page, "https://example.com/")
    assert out.endswith('</textarea><script type="module">ready()</script>')
    assert out.count("ready()") == 1


def test_the_page_limit_is_counted_in_bytes(monkeypatch):
    # 60 two-byte characters: counted as characters, the page would seem to have room.
    _modules(monkeypatch, {"https://example.com/m.js": (None, b"m" * 50, "text/javascript")})
    page = "é" * 60 + '<script type="module" src="/m.js"></script>'
    monkeypatch.setattr(browser_mod, "_MAX_BROWSER_HTML_BYTES", 200)
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page
    monkeypatch.setattr(browser_mod, "_MAX_BROWSER_HTML_BYTES", 220)
    out = browser_mod._inline_module_scripts(page, "https://example.com/")
    assert "m" * 50 in out and len(out.encode()) <= 220


@pytest.mark.parametrize(
    "page",
    [
        """<div data-example='<script type="module" src="/m.js"></script>'>x</div>""",
        """<a title="a > b" data-x='<script type=module src=/m.js></script>'>x</a>""",
        """<img alt="<script type='module' src='/m.js'></script>">""",
    ],
)
def test_a_module_tag_inside_an_attribute_value_is_left_alone(monkeypatch, page):
    fetched = _modules(
        monkeypatch, {"https://example.com/m.js": (None, b"ready()", "text/javascript")}
    )
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page
    assert fetched == []


def test_a_module_redirected_to_plain_http_keeps_its_tag(monkeypatch):
    def fake_fetch(url, **kwargs):
        kwargs["meta_out"]["url"] = "http://example.com/m.js"
        return None, b"ready()", "text/javascript"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    page = '<p class="a">x</p><script type="module" src="/m.js"></script>'
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page


@pytest.mark.parametrize(
    "page",
    [
        '<template><script type="module" src="/m.js"></script></template>',
        '<template><template></template><script type="module" src="/m.js"></script></template>',
        '<template id="t"><div><script type="module" src="/m.js"></script>',
    ],
)
def test_a_module_tag_in_a_template_is_left_alone(monkeypatch, page):
    fetched = _modules(
        monkeypatch, {"https://example.com/m.js": (None, b"ready()", "text/javascript")}
    )
    assert browser_mod._inline_module_scripts(page, "https://example.com/") == page
    assert fetched == []


def test_a_module_after_a_template_is_still_inlined(monkeypatch):
    _modules(monkeypatch, {"https://example.com/m.js": (None, b"ready()", "text/javascript")})
    page = '<template><p>x</p></template><script type="module" src="/m.js"></script>'
    out = browser_mod._inline_module_scripts(page, "https://example.com/")
    assert out == '<template><p>x</p></template><script type="module">ready()</script>'


def test_a_redirected_module_is_not_cached(monkeypatch):
    fetched = []

    def fake_fetch(url, **kwargs):
        fetched.append(url)
        kwargs["meta_out"].update(
            url = "https://example.com/v1.js", cache_control = "public, max-age=600", age = None
        )
        return None, b"ready()", "text/javascript"

    monkeypatch.setattr(browser_mod, "_fetch_url_raw", fake_fetch)
    page = '<script type="module" src="/latest.js"></script>'
    for _ in range(2):
        assert "ready()" in browser_mod._inline_module_scripts(page, "https://example.com/")
    assert fetched == ["https://example.com/latest.js"] * 2


def _serve(
    monkeypatch,
    *parts,
    gap = 0,
):
    import socket

    from core.inference import tools

    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(10)

    def respond():
        with server:
            while True:
                try:
                    conn, _ = server.accept()
                except OSError:
                    return
                with conn:
                    conn.recv(65536)
                    try:
                        for part in parts:
                            conn.sendall(part)
                            time.sleep(gap)
                    except OSError:
                        pass

    threading.Thread(target = respond, daemon = True).start()
    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["127.0.0.1"])
    )
    monkeypatch.setattr(tools, "_explicit_proxy_applies", lambda scheme, host: False)
    return f"http://example.com:{server.getsockname()[1]}/missing"


def _error_response(
    code,
    body,
    headers = None,
):
    headers = {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Length": str(len(body)),
        **(headers or {}),
    }
    head = "".join(f"{name}: {value}\r\n" for name, value in headers.items())
    return f"HTTP/1.1 {code} Not Found\r\n{head}\r\n".encode() + body


_SITE_404 = b"<html><head><title>Page not found</title></head><body>SITE_404_PAGE</body></html>"


def test_a_sites_own_error_page_is_shown_in_a_tab(monkeypatch):
    from core.inference import tools

    url = _serve(monkeypatch, _error_response(404, _SITE_404))
    response = _call(url = url, error_page = True)
    assert response.headers["x-unsloth-browser-kind"] == "html"
    payload = json.loads(response.body)
    assert payload["url"] == url
    assert "SITE_404_PAGE" in payload["html"]
    assert tools._fetch_page_text(url, timeout = 5) == "Failed to fetch URL: HTTP 404 Not Found"


@pytest.mark.parametrize("request_fields", [{}, {"max_bytes": 256 * 1024}])
def test_a_download_or_icon_of_an_error_page_fails(monkeypatch, request_fields):
    url = _serve(monkeypatch, _error_response(404, _SITE_404))
    with pytest.raises(HTTPException) as caught:
        _call(url = url, **request_fields)
    assert caught.value.status_code == 502
    assert caught.value.detail == "Failed to fetch URL: HTTP 404 Not Found"


def test_a_slow_error_page_stops_at_the_fetch_deadline(monkeypatch):
    monkeypatch.setattr(browser_mod, "_FETCH_TIMEOUT_S", 1.5)
    head = _error_response(404, b"<html>" + b"x" * 9)[:-9]
    url = _serve(monkeypatch, head, *[b"x"] * 9, gap = 1)
    started = time.monotonic()
    with pytest.raises(HTTPException) as caught:
        _call(url = url, error_page = True)
    assert caught.value.status_code == 502
    assert time.monotonic() - started < 1.8


def test_an_error_that_is_not_a_page_fails_without_reading_it(monkeypatch):
    monkeypatch.setattr(browser_mod, "_FETCH_TIMEOUT_S", 1.5)
    head = _error_response(503, b"x" * 9, {"Content-Type": "application/octet-stream"})[:-9]
    url = _serve(monkeypatch, head, *[b"x"] * 9, gap = 1)
    started = time.monotonic()
    with pytest.raises(HTTPException) as caught:
        _call(url = url, error_page = True)
    assert caught.value.detail == "Failed to fetch URL: HTTP 503 Not Found"
    assert time.monotonic() - started < 1


@pytest.mark.parametrize(
    "code, body, headers, detail",
    [
        (404, b"", {}, "HTTP 404 Not Found"),
        (404, b"no such page", {"Content-Type": "text/plain"}, "HTTP 404 Not Found"),
        (
            403,
            b"<html>challenge</html>",
            {"Server": "cloudflare"},
            {"message": "Failed to fetch URL: HTTP 403 Not Found", "botCheck": True},
        ),
    ],
)
def test_error_pages_that_cannot_be_shown_stay_errors(monkeypatch, code, body, headers, detail):
    url = _serve(monkeypatch, _error_response(code, body, headers))
    with pytest.raises(HTTPException) as caught:
        _call(url = url, error_page = True)
    assert caught.value.status_code == 502
    if isinstance(detail, dict):
        assert caught.value.detail == detail
    else:
        assert caught.value.detail == f"Failed to fetch URL: {detail}"
