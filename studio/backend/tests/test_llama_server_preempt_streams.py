# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Park notices through the production stream readers (aiter_sse_lines lines, raw bytes, sync text)
and the recurrent-row wait grace."""

from __future__ import annotations

import asyncio
import itertools
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import llama_server_preempt as preempt  # noqa: E402
from core.inference.http_stream import aiter_sse_lines  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
import routes.inference as inference_mod  # noqa: E402


@pytest.fixture(autouse = True)
def _switch_auto(monkeypatch):
    monkeypatch.delenv(preempt.PREEMPT_ENV, raising = False)


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    fake = types.SimpleNamespace(monotonic = lambda: now[0], time = lambda: now[0])
    monkeypatch.setattr(lc, "time", fake)
    monkeypatch.setattr(inference_mod, "time", fake)
    monkeypatch.setattr(preempt, "time", fake)
    # A prefill progress event renews the first-token deadline to now + 10 s.
    monkeypatch.setattr(lc, "start_first_token_wait", lambda *a, **k: now[0] + 10.0)
    monkeypatch.setattr(inference_mod, "start_first_token_wait", lambda *a, **k: now[0] + 10.0)
    return now


def _data(content):
    return f'data: {json.dumps({"choices": [{"index": 0, "delta": {"content": content}}]})}\n\n'


def _progress(processed):
    return f'data: {json.dumps({"choices": [], "prompt_progress": {"processed": processed}})}\n\n'


class _TimedBytes(httpx.AsyncByteStream):
    def __init__(self, now, chunks):
        self.now, self.chunks = now, chunks

    async def __aiter__(self):
        for at, chunk in self.chunks:
            self.now[0] = at
            yield chunk.encode() if isinstance(chunk, str) else chunk

    async def aclose(self):
        pass


def _run_lines(
    now,
    chunks,
    deadline,
    sse_lines = True,
    **kw,
):
    """The OpenAI / Anthropic / Responses relays: aiter_sse_lines over a real httpx.Response."""

    async def run():
        resp = httpx.Response(200, stream = _TimedBytes(now, chunks))
        out = []
        async for item in inference_mod._aiter_llama_stream_items(
            aiter_sse_lines(resp),
            first_token_deadline = deadline,
            post_first_item_read_timeout_s = 120.0,
            sse_lines = sse_lines,
            **kw,
        ):
            out.append(item)
        return out

    return asyncio.run(run())


def _run_bytes(now, chunks, deadline, **kw):
    """The /v1/completions relay: raw bytes."""

    async def run():
        resp = httpx.Response(200, stream = _TimedBytes(now, chunks))
        out = []
        async for item in inference_mod._aiter_llama_stream_items(
            resp.aiter_bytes(),
            first_token_deadline = deadline,
            post_first_item_read_timeout_s = 120.0,
            **kw,
        ):
            out.append(item)
        return b"".join(out).decode()

    return asyncio.run(run())


class _SyncResponse:
    def __init__(self, now, chunks):
        self.now, self.chunks = now, chunks
        self.request = types.SimpleNamespace(extensions = {"timeout": {}})

    def iter_text(self):
        for at, text in self.chunks:
            self.now[0] = at
            yield text

    def close(self):
        pass


def _run_sync(
    now,
    chunks,
    deadline,
    backend = None,
):
    resp = _SyncResponse(now, chunks)
    # _open_stream grants the response when its ticket started behind R others.
    with preempt.stream_started(backend) as ticket:
        if ticket.row_wait:
            preempt.grant_row_wait(resp)
        return "".join(LlamaCppBackend._iter_text_cancellable(resp, first_token_deadline = deadline))


# A park before the first token with realistic socket splits: a notice cut mid-word, CRLF endings,
# seven keepalives past a 10 s first-token deadline, then the resume and the first token.
_PARKED_WIRE = (
    [(5.0, ": pree"), (5.0, "mpted\r\n\r\n")]
    + [
        piece
        for t in range(20, 160, 20)
        for piece in ((float(t), ": preempt-keep"), (float(t), "alive\n\n"))
    ]
    + [(170.0, ": resumed\n"), (170.0, "\n"), (171.0, _data("ok")), (171.0, "data: [DONE]\n\n")]
)


class TestLineReader:
    def test_parked_first_token_survives_through_aiter_sse_lines(self, clock):
        out = _run_lines(clock, _PARKED_WIRE, deadline = 10.0)
        assert any(line.startswith("data:") and "ok" in line for line in out)

    def test_auto_detects_logical_lines(self, clock):
        out = _run_lines(clock, _PARKED_WIRE, deadline = 10.0, sse_lines = None)
        assert any("ok" in line for line in out if isinstance(line, str))

    def test_switch_off_keeps_todays_reader(self, clock, monkeypatch):
        monkeypatch.setenv(preempt.PREEMPT_ENV, "0")
        # Today any first line counts as the first item, notices included.
        out = _run_lines(clock, _PARKED_WIRE, deadline = 10.0)
        assert any("ok" in line for line in out if isinstance(line, str))

    def test_parked_mid_response_stall(self, clock):
        wire = [(1.0, _data("a")), (2.0, ": preempted\r\n\r\n")]
        wire += [(float(t), ": preempt-keepalive\n\n") for t in range(100, 1700, 100)]
        wire += [(1700.0, ": resumed\n\n"), (1701.0, _data("b"))]
        assert any("b" in x for x in _run_lines(clock, wire, deadline = 1000.0))

    def test_park_is_capped(self, clock):
        wire = [(5.0, ": preempted\n\n")]
        wire += [(float(t), ": preempt-keepalive\n\n") for t in range(100, 2400, 100)]
        with pytest.raises(httpx.ReadTimeout, match = "first token"):
            _run_lines(clock, wire, deadline = 10.0)
        assert 1810.0 <= clock[0] <= 1900.0


class TestByteAndSyncReaders:
    @pytest.mark.parametrize("reader", ["bytes", "sync"])
    def test_parked_first_token_survives(self, clock, reader):
        run = _run_bytes if reader == "bytes" else _run_sync
        assert "ok" in run(clock, _PARKED_WIRE, deadline = 10.0)

    @pytest.mark.parametrize("reader", ["bytes", "sync"])
    def test_partial_notice_is_not_output(self, clock, reader):
        # Idle from 1 s to 100 s, then a notice still arriving: the stall clock keeps running.
        wire = [(1.0, _data("a")), (100.0, ": preemp"), (125.0, "ted\n\n"), (126.0, _data("b"))]
        run = _run_bytes if reader == "bytes" else _run_sync
        with pytest.raises(httpx.ReadTimeout, match = "mid-response"):
            run(clock, wire, deadline = 10.0)

    @pytest.mark.parametrize("reader", ["lines", "sync"])
    def test_prefill_renewal_does_not_count_an_earlier_park_twice(self, clock, reader):
        # 100 s parked, then prefill progress renews the deadline to 112 s; at 170 s it has expired
        # (before: 112 + 100 parked seconds = 212 s).
        wire = [
            (1.0, ": preempted\n\n"),
            (50.0, ": preempt-keepalive\n\n"),
            (101.0, ": resumed\n\n"),
            (102.0, _progress(512)),
            (170.0, _progress(512)),
            (171.0, _data("late")),
        ]
        if reader == "sync":
            with pytest.raises(httpx.ReadTimeout, match = "first token"):
                _run_sync(clock, wire, deadline = 10.0)
            return
        with pytest.raises(httpx.ReadTimeout, match = "first token"):
            _run_lines(clock, wire, deadline = 10.0, track_prefill_progress = True)


class TestParkGraceLines:
    def test_stripped_lines(self):
        now = [0.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: now[0])
        assert park.observe_line(": preempted") is True and park.parked and park.parks == 1
        assert park.observe_line("") is True
        now[0] = 30.0
        assert park.observe_line(": preempt-keepalive") is True and park.observe_line("") is True
        assert park.observe_line(": resumed\r") is True and not park.parked
        assert park.observe_line("") is True
        assert park.paused_s() == 30.0
        assert park.observe_line('data: {"x": 1}') is False
        assert park.observe_line("") is False
        assert park.observe_line(": ping") is False

    def test_overlapping_indexed_parks(self):
        now = [0.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: now[0])
        park.observe(": preempted 0\n\n")
        now[0] = 10.0
        park.observe(": preempted 1\n\n")
        now[0] = 20.0
        park.observe(": resumed 0\n\n")
        assert park.parked
        now[0] = 30.0
        assert park.paused_s() == 30.0
        now[0] = 40.0
        park.observe_line(": resumed 1")
        assert not park.parked and park.paused_s() == 40.0 and park.parks == 2

    def test_partial_notice_chunk(self):
        park = preempt.ParkGrace(enabled = True, clock = lambda: 0.0)
        assert park.observe(": pree") is True and not park.parked
        assert park.observe("mpted\n\n") is True and park.parked
        assert park.observe('data: {"x": 1}\n\n: pree') is False


_FAKE_PIDS = itertools.count(1 << 30)


def _hybrid(
    resident = 1,
    slots = 4,
    hybrid = True,
):
    return types.SimpleNamespace(
        # A pid of its own: an object() id can be reused by another test's leaked stream count.
        _process = types.SimpleNamespace(pid = next(_FAKE_PIDS)),
        _port = 8080,
        _kv_resident_seqs_planned = resident,
        _preempt_hybrid_rows = hybrid,
        effective_parallel_slots = slots,
    )


class TestRowWaitGrace:
    def test_grace_only_from_r_streams_in_flight(self):
        backend = _hybrid(resident = 2)
        a = preempt.stream_started(backend)
        b = preempt.stream_started(backend)
        c = preempt.stream_started(backend)
        assert (a.row_wait, b.row_wait, c.row_wait) == (False, False, True)
        assert preempt.streams_in_flight(backend) == 3
        for t in (a, b, c):
            t.close()
        t.close()
        assert preempt.streams_in_flight(backend) == 0
        assert preempt.stream_started(backend).row_wait is False

    @pytest.mark.parametrize(
        "backend", [_hybrid(hybrid = False), _hybrid(resident = 0), _hybrid(resident = 4), None]
    )
    def test_not_applied(self, backend):
        tickets = [preempt.stream_started(backend) for _ in range(4)]
        try:
            assert not any(t.row_wait for t in tickets)
        finally:
            for t in tickets:
                t.close()

    def test_switch_off(self, monkeypatch):
        monkeypatch.setenv(preempt.PREEMPT_ENV, "0")
        backend = _hybrid()
        with preempt.stream_started(backend):
            with preempt.stream_started(backend) as second:
                assert second.row_wait is False

    def test_clock_paused_until_first_output_and_capped(self):
        now = [0.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: now[0], row_wait = True)
        assert park.parked and park.row_waiting
        now[0] = 50.0
        assert park.observe_line(": ping") is False and park.row_waiting
        assert park.observe_line('data: {"x": 1}') is False and not park.parked
        now[0] = 80.0
        assert park.paused_s() == 50.0
        capped = preempt.ParkGrace(enabled = True, clock = lambda: now[0], row_wait = True)
        now[0] = 80.0 + 5000.0
        assert capped.paused_s() == preempt.PARK_GRACE_CAP_S

    def test_a_real_park_takes_over(self):
        now = [0.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: now[0], row_wait = True)
        now[0] = 10.0
        park.observe(": preempted\n\n")
        assert park.parked and not park.row_waiting and park.parks == 1
        now[0] = 20.0
        park.observe(": resumed\n\n")
        assert not park.parked and park.paused_s() == 20.0

    @pytest.mark.parametrize("reader", ["lines", "sync"])
    def test_queued_stream_outlives_the_first_token_deadline(self, clock, reader):
        backend = _hybrid(resident = 1)
        # No notice while it waits for the only row: a ping, then its first token at 201 s.
        wire = [(5.0, ": ping\n\n"), (200.0, ": ping\n\n"), (201.0, _data("ok"))]

        def run():
            if reader == "sync":
                return _run_sync(clock, wire, deadline = 10.0, backend = backend)
            out = _run_lines(
                clock, wire, deadline = 10.0, llama_backend = backend, track_prefill_progress = True
            )
            return "".join(x for x in out if isinstance(x, str))

        held = preempt.stream_started(backend)
        try:
            assert "ok" in run()
        finally:
            held.close()
        assert preempt.streams_in_flight(backend) == 0
        # Alone it gets no grace: the server would have started it.
        clock[0] = 0.0
        with pytest.raises(httpx.ReadTimeout, match = "first token"):
            run()


def test_open_stream_counts_the_stream_and_grants_the_row_wait(monkeypatch):
    import contextlib

    inst = LlamaCppBackend.__new__(LlamaCppBackend)
    backend_attrs = _hybrid(resident = 1)
    for name in ("_process", "_port", "_kv_resident_seqs_planned", "_preempt_hybrid_rows"):
        monkeypatch.setattr(inst, name, getattr(backend_attrs, name), raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "effective_parallel_slots", property(lambda self: 4), raising = False
    )
    monkeypatch.setattr(LlamaCppBackend, "_auth_headers", {}, raising = False)
    seen = []

    @contextlib.contextmanager
    def fake_stream(client, url, payload, cancel_event, **kw):
        yield type("Resp", (), {"status_code": 200})()

    monkeypatch.setattr(inst, "_stream_with_retry", fake_stream, raising = False)
    held = preempt.stream_started(inst)
    try:
        with inst._open_stream("http://x/v1/chat/completions", {}, None) as (resp, _d):
            seen.append((preempt.streams_in_flight(inst), preempt.row_wait_granted(resp)))
    finally:
        held.close()
    with inst._open_stream("http://x/v1/chat/completions", {}, None) as (resp, _d):
        seen.append((preempt.streams_in_flight(inst), preempt.row_wait_granted(resp)))
    assert seen == [(2, True), (1, False)]
    assert preempt.streams_in_flight(inst) == 0


@pytest.mark.parametrize("behind", [True, False])
def test_silent_row_wait_gets_no_socket_ceiling_on_the_first_read(clock, monkeypatch, behind):
    """Responses / Anthropic relays read without prefill tracking; a silent row wait must not hit the
    finite first-read socket timeout while its logical grace is still running."""
    ceilings = []
    monkeypatch.setattr(
        inference_mod, "_set_stream_response_read_timeout", lambda resp, s: ceilings.append(s)
    )
    backend = _hybrid(resident = 1)
    held = preempt.stream_started(backend) if behind else None
    try:
        out = _run_lines(
            clock,
            [(1.0, _data("ok")), (1.0, "data: [DONE]\n\n")],
            deadline = 10.0,
            response = httpx.Response(200, request = httpx.Request("POST", "http://x")),
            llama_backend = backend,
        )
    finally:
        if held is not None:
            held.close()
    assert any("ok" in line for line in out)
    assert (ceilings[0] is None) is behind
