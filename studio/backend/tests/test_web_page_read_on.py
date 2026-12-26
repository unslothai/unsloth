# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import sys
from email.message import Message
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import tools

URL = "https://example.com/long"
NEEDLE = "NEEDLE-PAST-THE-FIRST-WINDOW"


@pytest.fixture(autouse = True)
def _unknown_window(monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    token = tools._REQUEST_CONTEXT_TOKENS.set(tools._UNSET_CONTEXT_TOKENS)
    tools._PROBE_COUNT_CACHE.clear()
    yield
    tools._PROBE_COUNT_CACHE.clear()
    tools._REQUEST_CONTEXT_TOKENS.reset(token)


def _read(arguments, **kwargs):
    return tools.execute_tool("web_search", arguments, **{"context_tokens": 131072, **kwargs})


def _next_start(out):
    match = re.search(r'call web_search again with the same url and "start": (\d+)\.\)$', out)
    assert match, out[-300:]
    return int(match.group(1))


def _read_until(
    needle,
    first_call,
    limit = 10,
    **kwargs,
):
    call = first_call
    for _ in range(limit):
        out = _read(call, **kwargs)
        if needle in out:
            return out
        call = {**first_call, "start": _next_start(out)}
    pytest.fail(f"{needle} never reached")


def _read_all(
    body,
    limit = 1000,
    **kwargs,
):
    parts, start = [], 0
    for _ in range(limit):
        out = _read({"url": URL, "start": start} if start else {"url": URL}, **kwargs)
        page, cut, _ = out.partition("\n\n... (truncated, ")
        parts.append(page)
        if not cut:
            return "".join(parts)
        start = _next_start(out)
    pytest.fail("page never ended")


def test_a_long_text_page_can_be_read_past_the_first_window(monkeypatch):
    body = "word " * 6000 + NEEDLE + " " + "word " * 4000
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, body))
    first = _read({"url": URL})
    assert NEEDLE not in first
    assert _next_start(first) > 0
    assert NEEDLE in _read_until(NEEDLE, {"url": URL})


def test_the_first_read_keeps_the_whole_first_window(monkeypatch):
    body = "".join(f"line {i}\n" for i in range(6000))
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, body))
    first = _read({"url": URL})
    end = body.rindex("\n", 0, tools._MAX_PAGE_CHARS) + 1
    assert first.startswith(body[:end] + "\n\n... (truncated, ")
    assert _next_start(first) == end
    assert _read_all(body) == body


@pytest.mark.parametrize("window", [4096, 131072])
@pytest.mark.parametrize(
    "unit",
    ["Gate {} opens at nine.\n", "Gate {} opens at nine. ", "{}号门九点开放。"],
    ids = ["lines", "sentences", "no spaces"],
)
def test_a_page_is_cut_between_lines_or_sentences(monkeypatch, window, unit):
    facts = [unit.format(i) for i in range(4000)]
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, "".join(facts)))
    reads, start = [], 0
    while start is not None:
        out = _read(
            {"url": URL, "start": start}, context_tokens = window, result_budget_tokens = window // 3
        )
        page, cut, _ = out.partition("\n\n... (truncated, ")
        reads.append(page)
        start = _next_start(out) if cut else None
    assert len(reads) > 1 and "".join(reads) == "".join(facts)
    assert sum(read.count(fact.strip()) for read in reads for fact in facts[1000:]) == 3000


def test_a_sentence_that_ends_at_the_cut_stays_whole():
    text = "word " * 100 + "ends here."
    assert tools._between_lines(text + " Next one", len(text)) == len(text)


def test_text_without_a_break_near_the_cut_is_cut_where_the_room_ends(monkeypatch):
    body = "x" * 50_000
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, body))
    assert _next_start(_read({"url": URL})) == tools._MAX_PAGE_CHARS
    assert _read_all(body) == body


@pytest.mark.parametrize("room", [300, 1000, 2500, 100_000])
@pytest.mark.parametrize("unit", ["line {}\n", "汉字测试内容{}\n"])
def test_the_read_on_hint_survives_a_priced_room(monkeypatch, room, unit):
    body = "".join(unit.format(i) for i in range(3000))
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, body))
    budget = {"context_tokens": 4096, "result_budget_tokens": room}
    assert _next_start(_read({"url": URL}, **budget)) > 0
    assert _read_all(body, **budget) == body


def test_a_room_too_small_for_the_hint_gets_the_short_notice(monkeypatch):
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, "word " * 9000))
    out = _read({"url": URL}, context_tokens = 4096, result_budget_tokens = 0)
    assert out == "\n\n... (truncated, 45000 chars total)"


def test_a_long_html_page_can_be_read_past_the_first_window(monkeypatch):
    paragraphs = "".join(f"<p>Paragraph {i} " + "text " * 40 + "</p>" for i in range(150))
    html = f"<html><body><main>{paragraphs}<p>{NEEDLE}</p></main></body></html>"
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("html", URL, html))
    assert NEEDLE not in _read({"url": URL})
    assert NEEDLE in _read_until(NEEDLE, {"url": URL})


class _FakeResp:
    def __init__(self, body: bytes):
        self._body = body
        self._pos = 0
        self.headers = Message()
        self.headers["Content-Type"] = "application/pdf"

    def read(self, n = None):
        chunk = self._body[self._pos :] if n is None else self._body[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


def test_a_long_pdf_can_be_read_past_the_first_window(monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for i in range(12):
        text = NEEDLE if i == 11 else f"Page {i} " + "lorem ipsum dolor " * 160
        doc.new_page().insert_textbox(pymupdf.Rect(30, 30, 580, 820), text, fontsize = 7)
    body = doc.tobytes()
    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["93.184.216.34"])
    )
    monkeypatch.setattr(
        tools.urllib.request,
        "build_opener",
        lambda *a, **k: type("O", (), {"open": lambda self, req, timeout = None: _FakeResp(body)})(),
    )
    url = "https://example.com/paper.pdf"
    first = _read({"url": url})
    assert NEEDLE not in first
    assert NEEDLE in _read_until(NEEDLE, {"url": url})


def test_a_start_past_the_end_says_so(monkeypatch):
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, "short page"))
    out = _read({"url": URL, "start": 500})
    assert "past the end" in out and "10 chars" in out


def test_start_is_offered_and_kept_in_the_call_key():
    props = tools.WEB_SEARCH_TOOL["function"]["parameters"]["properties"]
    assert props["start"]["type"] == "integer"
    assert tools.canonicalize_web_search_arguments({"url": URL, "start": "16000"}) == {
        "url": URL,
        "start": 16000,
    }
    assert tools.canonicalize_web_search_arguments({"url": URL, "start": 0}) == {"url": URL}


def test_a_continued_error_page_leaves_room_for_the_error_nudge(monkeypatch):
    from core.inference.tool_call_parser import TOOL_ERROR_NUDGE

    body = "Error: " + "x" * 60_000
    monkeypatch.setattr(tools, "_download_page", lambda *_a, **_kw: ("text", URL, body))
    monkeypatch.setattr(
        tools,
        "_loaded_token_counter",
        lambda ctx: (lambda chunk, token_budget = 0.0: len(chunk) // 3),
    )
    out = _read({"url": URL}, context_tokens = 4096, result_budget_tokens = 400)
    assert _next_start(out) > 0
    assert len(out + TOOL_ERROR_NUDGE) // 3 <= 400


def _planned(arguments, **controller):
    from core.inference.tool_loop_controller import ToolLoopController
    call = {"id": "c", "function": {"name": "web_search", "arguments": arguments}}
    return ToolLoopController(tools = [tools.WEB_SEARCH_TOOL], **controller).prepare_call(call)


def test_an_address_given_as_the_search_is_opened_and_asks_like_any_page():
    decision = _planned({"query": f" {URL} ", "start": 4000})
    assert decision.arguments == {"url": URL, "start": 4000}
    assert tools.is_potentially_unsafe_tool_call("web_search", decision.arguments)
    assert _planned({"q": "www.example.org/a"}).arguments == {"url": "www.example.org/a"}
    assert decision.key == _planned({"url": URL, "start": 4000}).key


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": f"{URL} opening hours"},
        {"query": "site:example.org/long"},
        {"query": "example.org"},
        {"query": "Node.js/Express"},
        {"query": "http://localhost"},
        {"query": "https://"},
        {"query": URL, "image_queries": ["a lighthouse"]},
    ],
)
def test_a_search_with_more_than_an_address_stays_a_search(arguments):
    assert _planned(arguments).arguments == arguments


def test_a_clients_own_search_tool_gets_what_the_model_sent():
    sent = {"query": URL, "limit": 5}
    assert _planned(sent, client_tool_names = ["web_search"]).arguments == sent
