# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Overlapped web calls are compared with a serial run in the same process."""

from __future__ import annotations

import asyncio
import http.server
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

from core.inference import llama_cpp
from core.inference import search_images
from core.inference import studio_tool_loop as loop_mod
from core.inference import tools
from core.inference.studio_tool_loop import ToolLoopPolicy, ToolLoopRun, stream_with_studio_tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_tool_loop import _make_backend, _sse as local_sse  # noqa: E402


WEB = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "url": {"type": "string"}},
        },
    },
}
PY = {
    "type": "function",
    "function": {
        "name": "python",
        "description": "",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
    },
}


def _sse(delta = None, finish = None) -> str:
    choice: dict = {"index": 0, "delta": delta or {}}
    if finish is not None:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice]})


def _batch(calls) -> list[str]:
    deltas = [
        {"index": i, "id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}
        for i, (name, args) in enumerate(calls)
    ]
    return [_sse({"tool_calls": deltas}), _sse(finish = "tool_calls"), "data: [DONE]"]


class Transport:
    heals_text_tool_calls = True

    def __init__(self, calls):
        self.turns = [
            _batch(calls),
            [_sse({"content": "done"}), _sse(finish = "stop"), "data: [DONE]"],
        ]
        self.requests: list[list[dict]] = []

    def stream(self, *, messages, tools, tool_choice, cancel_event):
        self.requests.append([dict(m) for m in messages])
        lines = self.turns.pop(0) if self.turns else ["data: [DONE]"]

        async def gen():
            for line in lines:
                yield line

        return gen()


class Recorder:
    def __init__(
        self,
        delay = 0.4,
        wait_for_cancel = False,
    ):
        self.delay = delay
        self.wait_for_cancel = wait_for_cancel
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.spans: dict[str, tuple[float, float]] = {}
        self.calls: list[str] = []
        self.saw_cancel: list[str] = []

    def __call__(self, name, arguments, **kwargs):
        label = arguments.get("url") or arguments.get("code") or arguments.get("query")
        with self.lock:
            self.calls.append(label)
            self.running += 1
            self.peak = max(self.peak, self.running)
        start = time.perf_counter()
        try:
            cancel = kwargs.get("cancel_event")
            if self.wait_for_cancel:
                if cancel.wait(5.0):
                    self.saw_cancel.append(label)
                    return "cancelled"
            else:
                time.sleep(self.delay if name == "web_search" else 0.05)
            return f"RESULT {name} {label}"
        finally:
            with self.lock:
                self.running -= 1
            self.spans[label] = (start, time.perf_counter())


@pytest.fixture
def recorder(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(loop_mod, "execute_tool", rec)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    return rec


def _run(
    transport,
    *,
    cancel_event = None,
    served_window = None,
    **policy,
):
    fields = {
        "tools": [WEB, PY],
        "max_calls": 25,
        "timeout": 60,
        "permission_mode": "off",
        "confirm_calls": False,
        "bypass_permissions": False,
        "rag_scope": None,
    }
    fields.update(policy)
    cancel_event = cancel_event or threading.Event()

    async def collect():
        out = []
        async for line in stream_with_studio_tools(
            transport,
            run = ToolLoopRun(
                messages = [{"role": "user", "content": "read"}],
                session_id = "s1",
                thread_id = "t1",
                served_window = served_window,
            ),
            policy = ToolLoopPolicy(**fields),
            cancel_event = cancel_event,
        ):
            out.append(line)
        return out

    t0 = time.perf_counter()
    lines = asyncio.run(asyncio.wait_for(collect(), timeout = 30))
    elapsed = time.perf_counter() - t0
    # Approval ids are minted fresh per call; keep-alives follow the clock.
    lines = [
        re.sub(r'"approval_id":"[^"]+"', '"approval_id":"<id>"', line)
        for line in lines
        if line != loop_mod._SSE_KEEPALIVE
    ]
    return lines, elapsed


def _serial_and_overlapped(monkeypatch, recorder, calls, **policy):
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1, raising = False)
    serial_transport = Transport(calls)
    serial_lines, serial_s = _run(serial_transport, **policy)
    serial_peak, serial_calls = recorder.peak, list(recorder.calls)
    recorder.peak, recorder.calls = 0, []
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4, raising = False)
    transport = Transport(calls)
    cancel = threading.Event()
    lines, overlapped_s = _run(transport, cancel_event = cancel, **policy)
    # A batch that finished cleanly never cancels its turn.
    assert not cancel.is_set()
    assert lines == serial_lines
    assert transport.requests == serial_transport.requests
    assert recorder.calls == serial_calls
    return serial_peak, serial_s, overlapped_s, lines


def _url(host, path = "p"):
    return ("web_search", {"url": f"https://{host}/{path}"})


def _tool_ends(lines):
    out = []
    for line in lines:
        if line.startswith("data: {"):
            payload = json.loads(line[6:])
            if payload.get("type") == "tool_end":
                out.append((payload["tool_call_id"], payload["result"]))
    return out


def test_independent_url_reads_run_together_and_replay_in_order(monkeypatch, recorder):
    calls = [_url("a.example"), _url("b.example"), _url("c.example")]
    serial_peak, serial_s, overlapped_s, lines = _serial_and_overlapped(
        monkeypatch, recorder, calls
    )
    assert serial_peak == 1
    assert recorder.peak == 3
    assert overlapped_s < serial_s - 0.5, (serial_s, overlapped_s)
    assert [cid for cid, _ in _tool_ends(lines)] == ["c0", "c1", "c2"]


def test_reads_of_one_host_stay_serial(monkeypatch, recorder):
    calls = [_url("a.example", "1"), _url("a.example", "2"), _url("b.example")]
    _serial_and_overlapped(monkeypatch, recorder, calls)
    a1, a2 = recorder.spans["https://a.example/1"], recorder.spans["https://a.example/2"]
    assert a2[0] >= a1[1]
    # b.example may start beside a.example/2, never beside a.example/1.
    assert recorder.spans["https://b.example/p"][0] >= a1[1]


def test_non_web_call_is_never_overlapped(monkeypatch, recorder):
    calls = [_url("a.example"), ("python", {"code": "print(1)"}), _url("b.example")]
    _serial_and_overlapped(monkeypatch, recorder, calls)
    a, py, b = (
        recorder.spans[k] for k in ("https://a.example/p", "print(1)", "https://b.example/p")
    )
    assert a[1] <= py[0] and py[1] <= b[0]
    assert recorder.peak == 1


def _query(text):
    return ("web_search", {"query": text})


def test_searches_run_two_at_once_and_replay_in_order(monkeypatch, recorder):
    calls = [_query("one"), _query("two"), _query("three"), _query("four")]
    serial_peak, serial_s, overlapped_s, lines = _serial_and_overlapped(
        monkeypatch, recorder, calls
    )
    assert serial_peak == 1
    assert recorder.peak == 2
    assert overlapped_s < serial_s - 0.5, (serial_s, overlapped_s)
    assert [result for _, result in _tool_ends(lines)] == [
        f"RESULT web_search {text}" for text in ("one", "two", "three", "four")
    ]


def test_a_call_that_starts_slowly_still_starts_first(monkeypatch, recorder):
    real = loop_mod.search_images_kwargs
    waits = iter([0.3, 0.1])

    def slow(*args):
        time.sleep(next(waits, 0))
        return real(*args)

    monkeypatch.setattr(loop_mod, "search_images_kwargs", slow)
    _run(Transport([_query("one"), _query("two"), _url("a.example")]))
    assert recorder.calls == ["one", "two", "https://a.example/p"]
    assert recorder.peak == 3


def test_a_search_runs_beside_page_reads(monkeypatch, recorder):
    calls = [_url("a.example"), _query("x"), _url("b.example")]
    _serial_and_overlapped(monkeypatch, recorder, calls)
    assert recorder.peak == 3


def test_a_search_never_passes_another_tool(monkeypatch, recorder):
    calls = [_query("one"), ("python", {"code": "print(1)"}), _query("two")]
    _serial_and_overlapped(monkeypatch, recorder, calls)
    assert recorder.peak == 1


def test_searches_that_ask_first_are_never_started_early(monkeypatch, recorder):
    asked: list[int] = []

    def deny(slot, approval_id, cancel_event):
        asked.append(len(recorder.calls))
        return "deny"

    monkeypatch.setattr(loop_mod, "wait_tool_decision", deny)
    calls = [_query("one"), _query("two")]
    _run(Transport(calls), permission_mode = "ask", confirm_calls = True)
    assert asked == [0, 0]
    assert recorder.calls == []


def test_a_search_does_not_start_a_page_read_that_asks_first(monkeypatch, recorder):
    waits: list[list[str]] = []

    def deny(slot, approval_id, cancel_event):
        waits.append(list(recorder.calls))
        return "deny"

    monkeypatch.setattr(loop_mod, "wait_tool_decision", deny)
    calls = [_query("one"), _url("a.example"), _query("two")]
    _run(Transport(calls), permission_mode = "auto", confirm_calls = True)
    assert waits == [["one"]]
    assert recorder.calls == ["one", "two"]


def test_budget_is_reserved_before_searches_start(monkeypatch, recorder):
    calls = [_query("one"), _query("two"), _query("three")]
    _serial_and_overlapped(monkeypatch, recorder, calls, max_calls = 2)
    assert sorted(recorder.calls) == ["one", "two"]


def test_repeated_search_keeps_duplicate_handling(monkeypatch, recorder):
    calls = [_query("one"), _query("one"), _query("two")]
    _serial_and_overlapped(monkeypatch, recorder, calls)
    assert sorted(recorder.calls) == ["one", "two"]


def test_reads_that_ask_first_are_never_started_early(monkeypatch, recorder):
    # Auto mode asks before every URL read.
    answers: list[float] = []

    def allow(slot, approval_id, cancel_event):
        answers.append(time.perf_counter())
        return "allow"

    monkeypatch.setattr(loop_mod, "wait_tool_decision", allow)
    calls = [_url("a.example"), _url("b.example"), _url("c.example")]
    _serial_and_overlapped(monkeypatch, recorder, calls, permission_mode = "auto", confirm_calls = True)
    assert recorder.peak == 1
    starts = sorted(span[0] for span in recorder.spans.values())
    assert all(start >= answer for start, answer in zip(starts, answers[-3:]))


def test_budget_is_reserved_before_reads_start(monkeypatch, recorder):
    calls = [_url("a.example"), _url("b.example"), _url("c.example")]
    _serial_and_overlapped(monkeypatch, recorder, calls, max_calls = 2)
    # The third read gets the budget card and never executes.
    assert sorted(recorder.calls) == ["https://a.example/p", "https://b.example/p"]


def test_repeated_url_keeps_duplicate_handling(monkeypatch, recorder):
    calls = [_url("a.example"), _url("b.example"), _url("a.example")]
    _serial_and_overlapped(monkeypatch, recorder, calls)
    assert sorted(recorder.calls) == ["https://a.example/p", "https://b.example/p"]


def test_cancel_stops_started_reads_promptly(monkeypatch):
    rec = Recorder(wait_for_cancel = True)
    monkeypatch.setattr(loop_mod, "execute_tool", rec)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    calls = [_url("a.example"), _url("b.example"), _url("c.example")]
    lines, elapsed = _run(Transport(calls), cancel_event = cancel)
    assert elapsed < 2.0
    # Only the call the serial loop had reached is recorded.
    assert sorted(rec.saw_cancel) == sorted(rec.calls)
    assert [cid for cid, _ in _tool_ends(lines)] == ["c0"]
    deadline = time.monotonic() + 2
    while rec.running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert rec.running == 0


def test_closing_the_stream_between_calls_stops_started_reads(monkeypatch):
    """Closing between tool streams must still stop reads started for later calls."""
    lock = threading.Lock()
    running: list = []
    seen: list = []

    def execute(name, arguments, **kwargs):
        url = arguments["url"]
        with lock:
            seen.append(url)
            running.append(url)
        try:
            if "a.example" in url:
                time.sleep(0.2)
            else:
                kwargs["cancel_event"].wait(5.0)
            return f"RESULT {url}"
        finally:
            with lock:
                running.remove(url)

    monkeypatch.setattr(loop_mod, "execute_tool", execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    cancel = threading.Event()
    calls = [_url("a.example"), _url("b.example"), _url("c.example")]

    async def close_at_second_card():
        gen = stream_with_studio_tools(
            Transport(calls),
            run = ToolLoopRun(
                messages = [{"role": "user", "content": "read"}], session_id = "s1", thread_id = "t1"
            ),
            policy = ToolLoopPolicy(
                tools = [WEB, PY],
                max_calls = 25,
                timeout = 60,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = cancel,
        )
        starts = 0
        async for line in gen:
            if '"tool_start"' in line:
                starts += 1
                if starts == 2:
                    break
        await gen.aclose()

    asyncio.run(asyncio.wait_for(close_at_second_card(), timeout = 10))
    assert len(seen) == 3
    deadline = time.monotonic() + 2
    while running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert running == []
    assert cancel.is_set()


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host.startswith("loop"):
            self._redirect(f"http://{self.headers['Host']}/again")
        elif host.startswith("private"):
            self._redirect("http://169.254.169.254/latest/meta-data/")
        else:
            content_type = "text/html"
            body = (
                b"<html><body><main><h1>Page</h1><p>" + b"word " * 80 + b"</p></main></body></html>"
            )
            if host.startswith("pdf"):
                content_type, body = "application/pdf", b"%PDF-1.4\n" + host.encode() + b"0" * 64
            if host.startswith("links"):
                links = b"".join(
                    b'<li><a href="/docs/' + b"section-%d/" % i * 12 + b'">part</a></li>'
                    for i in range(12)
                )
                body = (
                    b"<html><body><main><h1>Page</h1><ul>"
                    + links
                    + b"</ul><p>LAST_FACT_MARKER</p></main></body></html>"
                )
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def _redirect(self, location):
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def local_sites(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target = server.serve_forever, daemon = True).start()
    real = tools._validate_and_resolve_host

    def resolve(host, port):
        # Only the test's public-looking names reach loopback; others are checked for real.
        if host.endswith(".sites.example"):
            return True, "", ["127.0.0.1"]
        return real(host, port)

    monkeypatch.setattr(tools, "_validate_and_resolve_host", resolve)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(tools, "_WEB_PDF_TEXTS", OrderedDict(), raising = False)
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


class _SlowPages:
    def __init__(
        self,
        monkeypatch,
        seconds = 0.4,
    ):
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.fetched = []
        real = tools._download_page

        def fetch(url, *args, **kwargs):
            with self.lock:
                self.running += 1
                self.peak = max(self.peak, self.running)
                self.fetched.append(url)
            cancel = kwargs.get("cancel_event")
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and not (cancel and cancel.is_set()):
                time.sleep(0.01)
            with self.lock:
                self.running -= 1
            if cancel and cancel.is_set():
                return "Fetch cancelled."
            return real(url, *args, **kwargs)

        monkeypatch.setattr(tools, "_download_page", fetch)


def _local_turn(
    monkeypatch,
    calls,
    cancel_event = None,
    wait_denies = False,
    **loop_kwargs,
):
    if wait_denies:
        monkeypatch.setattr(llama_cpp, "wait_tool_decision", lambda *a, **k: "deny", raising = False)

    frames = [
        local_sse(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": call["id"],
                        "type": "function",
                        "function": call["function"],
                    }
                ]
            }
        )
        for index, call in enumerate(calls)
    ]
    finish = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    streams = [
        [*frames, finish, "data: [DONE]\n\n"],
        [local_sse({"content": "done"}), "data: [DONE]\n\n"],
    ]
    payloads = []
    backend = _make_backend(monkeypatch, streams, payloads)
    backend.count_chat_tokens = lambda *a, **k: 100
    events = []
    started = time.monotonic()
    for event in backend.generate_chat_completion_with_tools(
        messages = [{"role": "user", "content": "go"}],
        tools = [WEB, PY],
        max_tool_iterations = 2,
        tool_call_timeout = 30,
        cancel_event = cancel_event or threading.Event(),
        **{"permission_mode": "off", **loop_kwargs},
    ):
        if isinstance(event, dict) and event.get("type") in ("tool_start", "tool_end"):
            events.append({key: event.get(key) for key in ("type", "tool_call_id", "result")})
    return events, payloads, time.monotonic() - started


def _local_url(index, host, port):
    return {
        "id": f"c{index}",
        "function": {
            "name": "web_search",
            "arguments": json.dumps({"url": f"http://{host}.sites.example:{port}/p"}),
        },
    }


def _tool_replay(payload):
    return [m for m in payload["messages"] if m.get("role") in ("assistant", "tool")]


def test_local_loop_reads_run_together_and_replay_in_order(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("abc")]
    slow = _SlowPages(monkeypatch)

    events, payloads, _ = _local_turn(monkeypatch, calls)

    assert slow.peak == 3
    assert [(e["type"], e["tool_call_id"]) for e in events] == [
        (kind, f"c{index}") for index in range(3) for kind in ("tool_start", "tool_end")
    ]
    ends = [e["result"] for e in events if e["type"] == "tool_end"]
    assert all("word word" in result for result in ends)
    tool_messages = [m for m in _tool_replay(payloads[1]) if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c0", "c1", "c2"]


def test_local_loop_fits_each_started_read_to_its_own_turn(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("ab")]
    budgets = []
    real = tools.execute_tool

    def execute(name, arguments, **kwargs):
        budgets.append(kwargs.get("result_budget_tokens"))
        kwargs["result_budget_tokens"] = 12
        return real(name, arguments, **kwargs)

    monkeypatch.setattr(tools, "execute_tool", execute)
    _SlowPages(monkeypatch)

    events, _, _ = _local_turn(monkeypatch, calls)

    assert len(budgets) == 2 and all(budget is not None for budget in budgets)
    ends = [e["result"] for e in events if e["type"] == "tool_end"]
    assert len(ends) == 2 and all(len(result) < 400 for result in ends)


def test_local_loop_renders_a_started_read_under_its_own_budget(monkeypatch, local_sites):
    calls = [_local_url(0, "a", local_sites), _local_url(1, "links", local_sites)]
    real = tools.execute_tool

    def execute(name, arguments, **kwargs):
        kwargs["result_budget_tokens"] = 200
        return real(name, arguments, **kwargs)

    monkeypatch.setattr(tools, "execute_tool", execute)
    slow = _SlowPages(monkeypatch)
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1, raising = False)
    serial, _, _ = _local_turn(monkeypatch, calls)
    assert slow.peak == 1
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4, raising = False)
    overlapped, _, _ = _local_turn(monkeypatch, calls)

    assert slow.peak == 2
    assert overlapped == serial
    assert "LAST_FACT_MARKER" in [e["result"] for e in overlapped if e["type"] == "tool_end"][1]


def test_local_loop_extracts_started_pdfs_one_at_a_time(monkeypatch, local_sites):
    from core.rag import parsers

    calls = [_local_url(0, "pdfa", local_sites), _local_url(1, "pdfb", local_sites)]
    lock = threading.Lock()
    state = {"running": 0, "peak": 0, "calls": 0}

    def parse(data, max_pages = None):
        with lock:
            state["calls"] += 1
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
        time.sleep(0.3)
        with lock:
            state["running"] -= 1
        return [], 1

    monkeypatch.setattr(parsers, "parse_pdf_bytes", parse)
    slow = _SlowPages(monkeypatch)

    _local_turn(monkeypatch, calls)

    assert slow.peak == 2
    assert state["calls"] == 2
    assert state["peak"] == 1


def test_local_loop_pdf_read_does_not_time_out_waiting_for_another(monkeypatch, local_sites):
    from core.rag import parsers

    calls = [_local_url(0, "pdfa", local_sites), _local_url(1, "pdfb", local_sites)]

    def parse(data, max_pages = None):
        time.sleep(1.0)
        return [], 1

    monkeypatch.setattr(parsers, "parse_pdf_bytes", parse)
    # Under two parses, well over one.
    monkeypatch.setattr(tools, "_url_read_timeout", lambda timeout: 1.8)
    slow = _SlowPages(monkeypatch)

    events, _, _ = _local_turn(monkeypatch, calls)

    assert slow.peak == 2
    ends = [e["result"] for e in events if e["type"] == "tool_end"]
    assert ends == ["(PDF contains no extractable text)"] * 2


def test_local_loop_reads_of_one_host_stay_serial(monkeypatch, local_sites):
    calls = [
        _local_url(0, "a", local_sites),
        {
            "id": "c1",
            "function": {
                "name": "web_search",
                "arguments": json.dumps({"url": f"http://a.sites.example:{local_sites}/q"}),
            },
        },
    ]
    slow = _SlowPages(monkeypatch)

    _local_turn(monkeypatch, calls)

    assert slow.peak == 1
    assert len(slow.fetched) == 2


def test_local_loop_read_that_asks_first_is_not_started(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("ab")]
    slow = _SlowPages(monkeypatch)

    events, _, _ = _local_turn(
        monkeypatch, calls, permission_mode = "ask", confirm_tool_calls = True, wait_denies = True
    )

    assert slow.fetched == []
    assert [e["tool_call_id"] for e in events if e["type"] == "tool_end"] == ["c0", "c1"]


def test_local_loop_never_starts_a_read_after_another_tool(monkeypatch, local_sites):
    calls = [
        _local_url(0, "a", local_sites),
        {"id": "c1", "function": {"name": "python", "arguments": json.dumps({"code": "1"})}},
        _local_url(2, "b", local_sites),
    ]
    slow = _SlowPages(monkeypatch)

    _local_turn(monkeypatch, calls)

    assert slow.peak == 1


def test_local_loop_cancel_stops_started_reads(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("abc")]
    slow = _SlowPages(monkeypatch)
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()

    _local_turn(monkeypatch, calls, cancel_event = cancel)

    deadline = time.monotonic() + 2
    while slow.running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert slow.running == 0


def test_guards_hold_on_every_hop_of_overlapped_reads(monkeypatch, local_sites):
    port = local_sites
    calls = [
        ("web_search", {"url": f"http://ok.sites.example:{port}/"}),
        ("web_search", {"url": f"http://private.sites.example:{port}/"}),
        ("web_search", {"url": f"http://loop.sites.example:{port}/"}),
    ]
    seen = []
    real_execute = loop_mod.execute_tool

    def counting(name, arguments, **kwargs):
        seen.append(arguments["url"])
        return real_execute(name, arguments, **kwargs)

    monkeypatch.setattr(loop_mod, "execute_tool", counting)
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1, raising = False)
    serial_lines, _ = _run(Transport(calls))
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4, raising = False)
    lines, _ = _run(Transport(calls))
    assert lines == serial_lines
    results = dict(_tool_ends(lines))
    assert "Page" in results["c0"]
    assert results["c1"].startswith("Blocked")
    assert results["c2"] == "Failed to fetch URL: too many redirects."
    assert len(seen) == 6


class _FakeDDGS:
    text_s = 0.3
    image_s = 0.3
    text_error: Exception | None = None
    image_queries: list = []

    def __init__(self, *a, **k):
        pass

    def text(self, query, **k):
        time.sleep(self.text_s)
        if self.text_error is not None:
            raise self.text_error
        return [
            {"title": f"T{i}", "href": f"https://site{i}.example.com/a", "body": f"snippet {i}"}
            for i in range(k.get("max_results") or 5)
        ]

    def images(self, query, **k):
        type(self).image_queries.append(query)
        time.sleep(self.image_s)
        return [
            {
                "title": f"{query} {i}",
                "image": f"https://img{i}.example.org/p.jpg",
                "thumbnail": f"https://img{i}.example.org/t.jpg",
                "url": f"https://src{i}.example.org/page",
            }
            for i in range(k.get("max_results") or 6)
        ]


@pytest.fixture
def fake_ddgs(monkeypatch, tmp_path):
    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", _FakeDDGS)
    monkeypatch.setattr(_FakeDDGS, "text_error", None)
    monkeypatch.setattr(_FakeDDGS, "image_queries", [])
    monkeypatch.setattr(
        tools, "_ddgs_text", lambda client, q, n, backend: client.text(q, max_results = n)
    )
    monkeypatch.setattr(tools, "_resolve_engine_tiers", lambda engines: ["auto"])
    # Another test's recorded failure must not hold back this one's lookups.
    monkeypatch.setattr(tools, "_text_search_failed_at", None, raising = False)
    monkeypatch.setattr(search_images, "_cache_dir", lambda: tmp_path)
    # Registrations must not leak into other tests' registry.
    monkeypatch.setattr(search_images, "_registry", {})
    monkeypatch.setattr(search_images, "_inflight", {})
    monkeypatch.setattr(search_images, "_cleared_unservable", set())
    registered: list = []
    real_register = search_images.register_images

    def register(*a, **k):
        entries = real_register(*a, **k)
        registered.append(len(entries))
        return entries

    monkeypatch.setattr(search_images, "register_images", register)
    return registered


def _norm(text: str) -> str:
    # Image ids are random per registration.
    return re.sub(r"\b[0-9a-f]{12}\b", "<id>", text)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_images": True},
        {"include_images": True, "image_queries": ["eiffel tower", "louvre"]},
    ],
    ids = ["generic", "named"],
)
def test_image_lookup_overlaps_text_search(monkeypatch, fake_ddgs, kwargs):
    # Untimed warm-up: the first search pays one-off imports.
    tools._web_search("paris", timeout = 20, **kwargs)
    t0 = time.perf_counter()
    overlapped = tools._web_search("paris", timeout = 20, **kwargs)
    overlapped_s = time.perf_counter() - t0
    # No sweep makes the lookup run serially after the text search.
    if hasattr(tools, "_ImageSweep"):
        monkeypatch.setattr(tools._ImageSweep, "start", classmethod(lambda cls, *a: None))
    t0 = time.perf_counter()
    serial = tools._web_search("paris", timeout = 20, **kwargs)
    serial_s = time.perf_counter() - t0
    assert "[[img:" in overlapped or "img" in overlapped
    assert _norm(overlapped) == _norm(serial)
    assert overlapped_s < serial_s - 0.2, (serial_s, overlapped_s)


def test_text_only_search_starts_no_image_lookup(fake_ddgs):
    tools._web_search("paris", timeout = 20, include_images = False)
    assert _FakeDDGS.image_queries == []


@pytest.mark.parametrize("named", [False, True], ids = ["generic", "named"])
def test_discarded_image_lookup_registers_nothing(monkeypatch, fake_ddgs, named):
    # With no fallback, the serial path never reached the images.
    monkeypatch.setattr(_FakeDDGS, "text_error", RuntimeError("engine exploded"))
    monkeypatch.setattr(
        tools, "_wikipedia_search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
    )
    extra = {"image_queries": ["eiffel tower"]} if named else {}
    result = tools._web_search("paris", timeout = 20, include_images = True, **extra)
    assert result.startswith("Search failed") and "img" not in result
    assert fake_ddgs == []


def test_wikipedia_fallback_drops_generic_images_unregistered(monkeypatch, fake_ddgs):
    monkeypatch.setattr(_FakeDDGS, "text_error", RuntimeError("engine exploded"))
    monkeypatch.setattr(
        tools,
        "_wikipedia_search",
        lambda *a, **k: [
            {"title": "Paris", "href": "https://en.wikipedia.org/wiki/Paris", "body": "x"}
        ],
    )
    result = tools._web_search("paris", timeout = 20, include_images = True)
    assert "Wikipedia-only" in result and "[[img:" not in result
    assert fake_ddgs == []


def test_cancel_during_text_search_discards_images(monkeypatch, fake_ddgs):
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    result = tools._web_search("paris", timeout = 20, include_images = True, cancel_event = cancel)
    assert result == "Search cancelled."
    assert fake_ddgs == []


def test_stop_while_waiting_for_previous_search_skips_images(monkeypatch, fake_ddgs):
    cancel = threading.Event()
    previous = threading.Event()
    monkeypatch.setattr(previous, "wait", cancel.set)
    started = []
    monkeypatch.setattr(tools._ImageSweep, "start", lambda *args: started.append(args))
    search = tools.StartedWebCall(
        {"query": "two"}, 20, cancel, None, search_images = True, previous = previous
    )
    assert search.result() == "Search cancelled."
    assert not started


def test_failing_text_engines_hold_back_the_early_image_lookup(monkeypatch, fake_ddgs):
    """While text search keeps failing, only the first failure pays a discarded lookup."""
    monkeypatch.setattr(_FakeDDGS, "text_error", RuntimeError("202 Ratelimit"))
    monkeypatch.setattr(
        tools, "_wikipedia_search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
    )
    for named in (False, True, False):
        extra = {"image_queries": ["eiffel tower"]} if named else {}
        result = tools._web_search("paris", timeout = 20, include_images = True, **extra)
        assert result.startswith("Search failed") and "img" not in result
    time.sleep(0.5)
    assert len(_FakeDDGS.image_queries) == 1
    # An empty sweep is an answer, not a failure, so it lifts the hold.
    monkeypatch.setattr(_FakeDDGS, "text_error", None)
    found = tools._web_search("paris", timeout = 20, include_images = True)
    assert "img" in found
    assert tools._text_search_failed_at is None
    before = len(_FakeDDGS.image_queries)
    real_start = tools._ImageSweep.__dict__["start"].__func__
    early: list = []

    def start(cls, *a):
        sweep = real_start(cls, *a)
        early.append(sweep)
        return sweep

    monkeypatch.setattr(tools._ImageSweep, "start", classmethod(start))
    tools._web_search("paris", timeout = 20, include_images = True)
    # Wall time is not asserted: it moves with host load.
    assert len(early) == 1 and early[0] is not None
    assert len(_FakeDDGS.image_queries) == before + 1
    monkeypatch.setattr(_FakeDDGS, "text_error", RuntimeError("202 Ratelimit"))
    tools._web_search("paris", timeout = 20, include_images = True)
    monkeypatch.setattr(
        tools, "_text_search_failed_at", time.monotonic() - tools._TEXT_SEARCH_FAILURE_HOLD_S - 1
    )
    before = len(_FakeDDGS.image_queries)
    tools._web_search("paris", timeout = 20, include_images = True)
    time.sleep(0.5)
    assert len(_FakeDDGS.image_queries) == before + 1


def _in_process_turn(
    monkeypatch,
    calls,
    cancel_event = None,
    execute_tool = None,
    **loop_kwargs,
):
    """The loop MLX and transformers chats use."""
    from core.inference import safetensors_agentic

    monkeypatch.setattr(tools, "build_rag_autoinject", lambda *a, **k: None)
    text = "".join(
        "<tool_call>"
        + json.dumps(
            {
                "name": call["function"]["name"],
                "arguments": json.loads(call["function"]["arguments"]),
            }
        )
        + "</tool_call>"
        for call in calls
    )
    turns = iter([text, "done"])
    replayed = []

    def single_turn(messages, **_kwargs):
        replayed.append([m for m in messages if m.get("role") == "tool"])
        yield next(turns, "")

    events = []
    for event in safetensors_agentic.run_safetensors_tool_loop(
        single_turn = single_turn,
        messages = [{"role": "user", "content": "go"}],
        tools = [WEB, PY],
        execute_tool = execute_tool or tools.execute_tool,
        max_tool_iterations = 2,
        tool_call_timeout = 30,
        cancel_event = cancel_event or threading.Event(),
        **{"permission_mode": "off", **loop_kwargs},
    ):
        if event.get("type") in ("tool_start", "tool_end"):
            events.append({key: event.get(key) for key in ("type", "tool_call_id", "result")})
    return events, replayed


def test_in_process_loop_reads_run_together_and_match_serial(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate(["a", "b", "links"])]
    slow = _SlowPages(monkeypatch)
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1)
    serial, _ = _in_process_turn(monkeypatch, calls, context_length = 8192)
    assert slow.peak == 1
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4)
    overlapped, replayed = _in_process_turn(monkeypatch, calls, context_length = 8192)

    assert slow.peak == 3
    assert len(slow.fetched) == 6
    assert overlapped == serial
    assert [e["type"] for e in overlapped] == ["tool_start", "tool_end"] * 3
    ends = [e["result"] for e in overlapped if e["type"] == "tool_end"]
    assert "word word" in ends[0] and "word word" in ends[1]
    assert "LAST_FACT_MARKER" in ends[2]
    assert [m["content"] for m in replayed[1]] == ends


def test_in_process_loop_reads_of_one_host_stay_serial(monkeypatch, local_sites):
    calls = [_local_url(0, "a", local_sites), _local_url(1, "a", local_sites)]
    calls[1]["function"]["arguments"] = json.dumps(
        {"url": f"http://a.sites.example:{local_sites}/q"}
    )
    slow = _SlowPages(monkeypatch)

    _in_process_turn(monkeypatch, calls)

    assert slow.peak == 1
    assert len(slow.fetched) == 2


def test_in_process_loop_read_that_asks_first_is_not_started(monkeypatch, local_sites):
    from core.inference import safetensors_agentic

    monkeypatch.setattr(safetensors_agentic, "wait_tool_decision", lambda *a, **k: "allow")
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("ab")]
    slow = _SlowPages(monkeypatch)

    events, _ = _in_process_turn(monkeypatch, calls, permission_mode = "ask", confirm_tool_calls = True)

    assert slow.peak == 1
    assert len(slow.fetched) == 2
    assert all("word word" in e["result"] for e in events if e["type"] == "tool_end")


def test_in_process_loop_never_starts_a_read_after_another_tool(monkeypatch, local_sites):
    calls = [
        _local_url(0, "a", local_sites),
        {"id": "c1", "function": {"name": "python", "arguments": json.dumps({"code": "1"})}},
        _local_url(2, "b", local_sites),
    ]

    def execute(name, arguments, **kwargs):
        return tools.execute_tool(name, arguments, **kwargs) if name == "web_search" else "1"

    slow = _SlowPages(monkeypatch)

    _in_process_turn(monkeypatch, calls, execute_tool = execute)

    assert slow.peak == 1
    assert len(slow.fetched) == 2


def test_in_process_loop_forced_tool_choice_starts_no_read_early(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("abc")]
    slow = _SlowPages(monkeypatch)

    _in_process_turn(
        monkeypatch, calls, tool_choice = {"type": "function", "function": {"name": "web_search"}}
    )

    assert slow.peak == 1
    assert len(slow.fetched) == 3


def test_in_process_loop_cancel_stops_started_reads(monkeypatch, local_sites):
    calls = [_local_url(index, host, local_sites) for index, host in enumerate("abc")]
    slow = _SlowPages(monkeypatch, seconds = 30)
    cancel = threading.Event()
    started = time.monotonic()

    def cancel_once_all_reads_started():
        # Not a fixed delay: a loaded runner can start a read late.
        while slow.peak < 3 and time.monotonic() < started + 3:
            time.sleep(0.01)
        cancel.set()

    threading.Thread(target = cancel_once_all_reads_started, daemon = True).start()

    _in_process_turn(monkeypatch, calls, cancel_event = cancel)

    while slow.running and time.monotonic() < started + 5:
        time.sleep(0.01)
    assert slow.peak == 3
    assert slow.running == 0
    assert time.monotonic() - started < 5


@pytest.mark.parametrize(
    "turn, kwargs", [(_local_turn, {}), (_in_process_turn, {"context_length": 8192})]
)
def test_an_own_file_as_address_is_not_fetched_early(
    monkeypatch, local_sites, tmp_path, turn, kwargs
):
    (tmp_path / "words.py").write_text("x")
    monkeypatch.setattr(tools, "resolve_sandbox_workdir", lambda session_id = None: str(tmp_path))
    own = {"function": {"name": "web_search", "arguments": json.dumps({"url": "words.py"})}}
    slow = _SlowPages(monkeypatch)

    calls = [_local_url(0, "a", local_sites), {"id": "c1", **own}]
    events = turn(monkeypatch, calls, **kwargs)[0]

    assert slow.fetched == [f"http://a.sites.example:{local_sites}/p"]
    assert "is a file in your working folder" in events[-1]["result"]


def _local_query(index, query, **extra):
    arguments = json.dumps({"query": query, **extra})
    return {"id": f"c{index}", "function": {"name": "web_search", "arguments": arguments}}


class _SlowSearches:
    def __init__(
        self,
        monkeypatch,
        seconds = 0.4,
    ):
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.asked = []

        def text(client, query, max_results, backend):
            with self.lock:
                self.running += 1
                self.peak = max(self.peak, self.running)
                self.asked.append(query)
            time.sleep(seconds)
            with self.lock:
                self.running -= 1
            if query == "nothing":
                return []
            return [
                {
                    "title": f"{query} {i}",
                    "href": f"https://site{i}.example.com/{query}",
                    "body": f"{query} snippet {i} " + "word " * 60,
                }
                for i in range(max_results)
            ]

        monkeypatch.setattr(tools, "_ddgs_text", text)
        monkeypatch.setattr(tools, "_wikipedia_search", lambda *a, **k: [])
        monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)


_LOCAL_LOOPS = pytest.mark.parametrize(
    "turn, kwargs", [(_local_turn, {}), (_in_process_turn, {"context_length": 8192})]
)


def test_connected_search_uses_room_left_by_previous_result(monkeypatch, fake_ddgs):
    async def window():
        return 2048

    slow = _SlowSearches(monkeypatch)
    calls = [_query("nothing"), _query("two")]
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1)
    serial = _run(Transport(calls), served_window = window)[0]
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4)
    together = _run(Transport(calls), served_window = window)[0]
    assert slow.peak == 2
    assert "two snippet" in _tool_ends(serial)[1][1]
    assert _tool_ends(together) == _tool_ends(serial)


@_LOCAL_LOOPS
def test_local_searches_run_two_at_once_and_match_serial(monkeypatch, fake_ddgs, turn, kwargs):
    calls = [_local_query(i, q) for i, q in enumerate(["one", "nothing", "three"])]
    slow = _SlowSearches(monkeypatch)
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1)
    serial, serial_replay = turn(monkeypatch, calls, **kwargs)[:2]
    assert slow.peak == 1
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4)
    overlapped, replay = turn(monkeypatch, calls, **kwargs)[:2]

    assert slow.peak == 2
    assert slow.asked == ["one", "nothing", "three"] * 2
    assert overlapped == serial
    if turn is _local_turn:
        assert _tool_replay(replay[1]) == _tool_replay(serial_replay[1])
    ends = [e["result"] for e in overlapped if e["type"] == "tool_end"]
    assert "one snippet 0" in ends[0] and "three snippet 0" in ends[2]
    assert tools.found_nothing(ends[1])


@_LOCAL_LOOPS
def test_a_started_search_fits_the_room_of_its_own_turn(monkeypatch, fake_ddgs, turn, kwargs):
    real = tools.execute_tool

    def execute(name, arguments, **kwargs):
        kwargs["result_budget_tokens"] = 600 if arguments["query"] == "one" else 300
        return real(name, arguments, **kwargs)

    monkeypatch.setattr(tools, "execute_tool", execute)
    calls = [_local_query(0, "one"), _local_query(1, "two")]
    slow = _SlowSearches(monkeypatch)
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 1)
    serial = turn(monkeypatch, calls, **kwargs)[0]
    monkeypatch.setattr(loop_mod, "_WEB_FETCH_CONCURRENCY", 4)
    overlapped = turn(monkeypatch, calls, **kwargs)[0]

    assert slow.peak == 2
    assert overlapped == serial
    first, second = [e["result"] for e in overlapped if e["type"] == "tool_end"]
    assert len(second) < len(first)
    assert second.count("URL: ") == first.count("URL: ")


@_LOCAL_LOOPS
def test_local_searches_that_ask_first_are_not_started(monkeypatch, fake_ddgs, turn, kwargs):
    from core.inference import safetensors_agentic

    slow = _SlowSearches(monkeypatch)
    asked = []

    def deny(*a, **k):
        asked.append(list(slow.asked))
        return "deny"

    monkeypatch.setattr(llama_cpp, "wait_tool_decision", deny, raising = False)
    monkeypatch.setattr(safetensors_agentic, "wait_tool_decision", deny)
    calls = [_local_query(0, "one"), _local_query(1, "two")]
    turn(monkeypatch, calls, permission_mode = "ask", confirm_tool_calls = True, **kwargs)

    assert asked == [[], []]
    assert slow.asked == []


@_LOCAL_LOOPS
def test_local_searches_keep_their_pictures(monkeypatch, fake_ddgs, turn, kwargs):
    monkeypatch.setattr(search_images, "search_images_enabled", lambda: True)
    calls = [_local_query(0, "one"), _local_query(1, "two", image_queries = ["Pug"])]
    slow = _SlowSearches(monkeypatch)
    events = turn(monkeypatch, calls, **kwargs)[0]

    assert slow.peak == 2
    first, second = [e["result"] for e in events if e["type"] == "tool_end"]
    assert "Images from this search" in first
    assert "Pug:\n- [[img:" in second


@_LOCAL_LOOPS
def test_a_search_naming_an_own_file_keeps_its_note(monkeypatch, fake_ddgs, tmp_path, turn, kwargs):
    (tmp_path / "words.py").write_text("x")
    monkeypatch.setattr(tools, "resolve_sandbox_workdir", lambda session_id = None: str(tmp_path))
    slow = _SlowSearches(monkeypatch)
    calls = [_local_query(0, "one"), _local_query(1, "words.py error")]
    events = turn(monkeypatch, calls, **kwargs)[0]

    assert slow.asked == ["one", "words.py error"]
    assert "words.py is a file in your working folder" in events[-1]["result"]


def test_searches_overlap_while_the_firewall_may_ask(monkeypatch):
    from utils import network_firewall

    monkeypatch.setattr(network_firewall, "confines_code", lambda: True)
    assert loop_mod._web_fetch_host(*_url("a.example")) is None
    assert loop_mod._web_fetch_host(*_query("one")) == loop_mod._SEARCH_ENGINES
