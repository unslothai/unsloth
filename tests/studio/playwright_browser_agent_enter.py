# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

LEAF = (
    Path(__file__).resolve().parents[2] / "studio/frontend/src/features/browser/agent/page-agent.ts"
)
EXECUTOR = LEAF.with_name("executor.ts")
SITE = "http://enter.test/"
SEARCH = "<script>window.ran = []; const log = (what) => window.ran.push(what);</script>"

FORMS = {
    "react_click_handler": """<form id="f"><input id="q" aria-label="Query"><button id="b">Search</button></form>
        <script>f.addEventListener('submit', (e) => e.preventDefault());
        b.addEventListener('click', () => log('search:' + q.value));</script>""",
    "click_handler_cancels": """<form action="/sent"><input id="q" aria-label="Query" name="q"><button id="b">Search</button></form>
        <script>b.addEventListener('click', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
    "submit_handler": """<form id="f"><input id="q" aria-label="Query"><button>Search</button></form>
        <script>f.addEventListener('submit', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
    "no_button": """<form id="f"><input id="q" aria-label="Query"><input type="checkbox" aria-label="Exact"></form>
        <script>f.addEventListener('submit', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
    "button_outside_form": """<form id="f"></form><input id="q" form="f" aria-label="Query">
        <button id="b" form="f">Search</button>
        <script>f.addEventListener('submit', (e) => e.preventDefault());
        b.addEventListener('click', () => log('search:' + q.value));</script>""",
    "first_of_two_buttons": """<form id="f"><input id="q" aria-label="Query"><button id="a">Search</button><button id="c">Clear</button></form>
        <script>f.addEventListener('submit', (e) => { e.preventDefault(); log('submit:' + e.submitter.id); });
        a.addEventListener('click', () => log('click:a')); c.addEventListener('click', () => log('click:c'));</script>""",
    "disabled_button": """<form id="f"><input id="q" aria-label="Query"><button id="b" disabled>Search</button></form>
        <script>f.addEventListener('submit', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
    "enabled_after_typing": """<form id="f"><input id="q" aria-label="Query"><button id="b" disabled>Search</button></form>
        <script>q.addEventListener('input', () => queueMicrotask(() => { b.disabled = !q.value; }));
        f.addEventListener('submit', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
    "shadow_form": """<div id="h"></div><script>const root = h.attachShadow({ mode: 'open' });
        root.innerHTML = '<form><input id="q" aria-label="Query"><input aria-label="Place"><button>Search</button></form>';
        root.querySelector('form').addEventListener('submit', (e) => { e.preventDefault(); log('search:' + root.querySelector('#q').value); });</script>""",
    "two_fields_no_button": """<form id="f"><input id="q" aria-label="Query"><input aria-label="Place"></form>
        <script>f.addEventListener('submit', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
    "required_field_empty": """<form id="f"><input id="q" aria-label="Query"><input required aria-label="Place"><button>Search</button></form>
        <script>f.addEventListener('submit', (e) => { e.preventDefault(); log('search:' + q.value); });</script>""",
}
SENT = {
    "react_click_handler",
    "submit_handler",
    "no_button",
    "button_outside_form",
    "first_of_two_buttons",
    "enabled_after_typing",
    "shadow_form",
}


def panel_errors() -> list[re.Pattern[str]]:
    block = re.search(
        r"const AGENT_ERRORS = \[(.*?)\n\];", EXECUTOR.read_text(encoding = "utf-8"), re.S
    ).group(1)
    return [re.compile(body) for body in re.findall(r"^\s*/(.*)/,$", block, re.M)]


def shipped() -> str:
    js = f"import({json.dumps(LEAF.as_uri())}).then((m) => console.log(JSON.stringify(m.pageAgentSource())))"
    cmd = ["node", "--experimental-strip-types", "--no-warnings", "-e", js]
    return json.loads(subprocess.run(cmd, check = True, capture_output = True, text = True).stdout)


@pytest.fixture(scope = "module")
def browser():
    with sync_playwright() as p:
        with getattr(p, os.environ.get("PW_BROWSER", "chromium")).launch(headless = True) as browser:
            yield browser


@pytest.fixture(scope = "module")
def source():
    return shipped()


@pytest.fixture
def open_form(browser):
    pages = []

    def open(html):
        page = browser.new_page()
        pages.append(page)
        page.route(
            "http://enter.test/**",
            lambda route: route.fulfill(
                content_type = "text/html",
                body = "<p>Sent</p>" if "/sent" in route.request.url else SEARCH + html,
            ),
        )
        page.goto(SITE)
        return page

    yield open
    for page in pages:
        page.close()


def outcome(page):
    page.wait_for_timeout(300)
    return page.url, page.evaluate("window.ran ?? 'left the page'")


def real_enter(open_form, html):
    page = open_form(html)
    page.fill("#q", "cats")
    page.press("#q", "Enter")
    return outcome(page)


def agent_enter(open_form, source, html, how):
    page = open_form(html)
    page.evaluate(source)

    def run(op, **args):
        return page.evaluate(
            "(c) => window[Symbol.for('unsloth.agent')].run(c)", {"op": op, **args}
        )

    ref = re.search(r'\[(r\d+)\] textbox "Query"', run("snapshot")["text"]).group(1)
    assert run("type", ref = ref, text = "cats")["ok"]
    answer = run("press", key = "Enter", **({"ref": ref} if how == "type_submit" else {}))
    return answer, outcome(page)


@pytest.mark.parametrize("how", ["press", "type_submit"])
@pytest.mark.parametrize("name", list(FORMS))
def test_enter_in_a_field_does_what_a_real_enter_does(open_form, source, name, how):
    if name == "shadow_form" and how == "press":
        pytest.skip("browser_press keys document.activeElement, the shadow host, as its gate does")
    expected = real_enter(open_form, FORMS[name])
    answer, got = agent_enter(open_form, source, FORMS[name], how)
    assert got == expected, (answer, got, expected)
    if name in SENT:
        assert answer == {"ok": True, "note": "Submitted the form."}, answer
    elif name == "click_handler_cancels":
        assert answer["ok"] is True and answer.get("note") != "Submitted the form.", answer
    else:
        assert expected[1] == [], expected
        assert answer["ok"] is False and "note" not in answer, answer
        assert any(pattern.fullmatch(answer["error"]) for pattern in panel_errors()), answer


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "--confcutdir", str(Path(__file__).parent)]))
