# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama-server pauses a chat without a word when the shared context is full; the page is told why nothing comes."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import routes.inference as route


def _slot(
    decoded,
    held,
    *,
    busy = True,
    parked = False,
):
    return {
        "is_processing": busy,
        "is_preempted": parked,
        "n_prompt_tokens": held,
        "next_token": [{"n_decoded": decoded}],
    }


def _run(
    monkeypatch,
    slots,
    *,
    heard = 308,
    tool_running = False,
    parallel = 4,
    live = True,
    later = None,
):
    """The frames while one step stays silent; `later` is a sample that arrives before the step ends."""
    monkeypatch.setattr(route, "_LIVE_PROGRESS_POLL_S", 0.005)
    monkeypatch.setattr(route, "_PAUSE_POLL_S", 0.01)
    asked = []

    async def read(_backend):
        asked.append(1)
        return slots

    monkeypatch.setattr(route, "_llama_slots", read)
    signal = route._PrefillProgressSignal(None, live = live)
    if heard:
        signal({"predicted_n": heard})
    signal.tool_running = tool_running
    pause = route._PauseWatch(SimpleNamespace(effective_parallel_slots = parallel), signal)

    async def scenario():
        release = asyncio.Event()
        task = asyncio.create_task(release.wait())
        lines = []

        async def collect():
            async for line in route._stall_wait_frames(task, signal, 15.0, None, pause):
                lines.append(line)

        collector = asyncio.create_task(collect())
        await asyncio.sleep(0.15)
        if later:
            signal(later)
            await asyncio.sleep(0.03)
        silent = list(lines)
        release.set()
        await collector
        return silent, lines

    silent, lines = asyncio.run(scenario())
    frames = [json.loads(line[6:]) for line in lines if "admission_status" in line]
    return frames, len(asked), len(silent)


WAITING = {"type": "admission_status", "state": "waiting", "reason": "context_full"}
ADMITTED = {"type": "admission_status", "state": "admitted"}
OTHERS = [_slot(400, 604), _slot(0, 0, busy = False)]


@pytest.mark.parametrize("paused", [_slot(308, 0), _slot(310, 0), _slot(308, 512, parked = True)])
def test_a_paused_chat_says_so_once_and_clears_it_when_it_goes_on(monkeypatch, paused):
    frames, _, _ = _run(monkeypatch, [*OTHERS, paused])
    assert frames == [WAITING, ADMITTED]


def test_a_new_chat_behind_the_paused_one_waits_for_the_same_memory(monkeypatch):
    frames, _, _ = _run(monkeypatch, [*OTHERS, _slot(308, 0)], heard = 0)
    assert frames == [WAITING, ADMITTED]


def test_the_notice_goes_when_the_prompt_is_read_again(monkeypatch):
    frames, _, silent = _run(
        monkeypatch,
        [*OTHERS, _slot(308, 0)],
        later = {"prompt_progress": {"total": 512, "processed": 512}},
    )
    assert frames[:2] == [WAITING, ADMITTED] and silent >= 2


@pytest.mark.parametrize(
    ("slots", "options"),
    [
        ([*OTHERS, _slot(120, 324)], {}),
        # Another chat is the paused one; this one is only slow.
        ([*OTHERS, _slot(900, 0)], {}),
        ([*OTHERS, _slot(12, 0)], {}),
        # Another chat is paused while this one still reads a long prompt, or is slow at the same length.
        ([_slot(0, 1024), _slot(308, 0)], {"heard": 0}),
        ([_slot(308, 604), _slot(310, 0)], {}),
        (None, {}),
        ([{"next_token": None, "is_processing": True}, "x"], {}),
        # A tool runs: its own label must stay.
        ([*OTHERS, _slot(308, 0)], {"tool_running": True}),
    ],
)
def test_other_silences_keep_their_own_label(monkeypatch, slots, options):
    frames, _, _ = _run(monkeypatch, slots, **options)
    assert frames == []


@pytest.mark.parametrize("options", [{"parallel": 1}, {"live": False}])
def test_no_question_where_nothing_can_pause_or_nobody_reads_it(monkeypatch, options):
    frames, asked, _ = _run(monkeypatch, [*OTHERS, _slot(308, 0)], **options)
    assert frames == [] and asked == 0


def test_a_server_without_the_slots_endpoint_is_asked_once(monkeypatch):
    frames, asked, _ = _run(monkeypatch, False)
    assert frames == [] and asked == 1
    # A read that only failed is tried again.
    frames, asked, _ = _run(monkeypatch, None)
    assert frames == [] and asked > 1


@pytest.mark.parametrize(
    ("status", "slots", "busy"),
    [(501, False, None), (500, None, None), (200, [{"is_processing": True}], 1)],
)
def test_only_a_switched_off_endpoint_reads_as_off(monkeypatch, status, slots, busy):
    import httpx
    from routes import llama_compat

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(status, json = slots if status == 200 else {"error": {}})
    )
    monkeypatch.setattr(
        llama_compat, "_upstream_client", lambda: httpx.AsyncClient(transport = transport)
    )
    backend = SimpleNamespace(_port = 1, is_loaded = True, _auth_headers = None)
    assert asyncio.run(route._llama_slots(backend)) == slots
    assert asyncio.run(route._llama_busy_slots(backend)) == busy


def test_a_call_still_being_written_is_not_a_running_tool(monkeypatch):
    """A long call draws its card early and starts it again to run: two starts, one end."""
    from test_llama_cpp_tool_loop import (
        _backend_and_payloads,
        _done,
        _record_tool_calls,
        _run_tool_loop,
        _sse,
        _streamed_structured_tool_call,
    )

    code = "\n".join(f"total = {i}" for i in range(200))
    backend, _ = _backend_and_payloads(
        monkeypatch,
        [
            _streamed_structured_tool_call("python", {"code": code}, "call_big"),
            [_sse({"content": "Done."}), _done()],
        ],
    )
    _record_tool_calls(monkeypatch, "OK")
    signal = route._PrefillProgressSignal(None, live = True)
    seen = []
    for event in _run_tool_loop(
        backend,
        [{"role": "user", "content": "write code"}],
        [{"type": "function", "function": {"name": "python"}}],
    ):
        if event["type"] in ("tool_start", "tool_end"):
            signal.tool_event(event)
            seen.append((event["type"], signal.tool_running))
    assert seen == [("tool_start", False), ("tool_start", True), ("tool_end", False)]
