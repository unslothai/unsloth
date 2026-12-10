# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Managed engines carry speed figures to the chat: the engine's own, else Studio-measured."""

import asyncio
import itertools
import json
import types

import pytest

from core.inference import engine_transport
from core.inference import external_provider as ep_mod
from core.inference.managed_engine import ManagedEngine

_STRATA_TIMINGS = {
    "cache_n": 0,
    "prompt_n": 28,
    "prompt_ms": 61.4,
    "predicted_n": 9,
    "predicted_ms": 100.0,
    "predicted_per_second": 90.0,
}
_USAGE = {"prompt_tokens": 28, "completion_tokens": 9, "total_tokens": 37}


def _delta(content):
    return {"choices": [{"index": 0, "delta": {"content": content}}]}


@pytest.fixture
def ticks(monkeypatch):
    """time.monotonic() advances one second per call."""
    counter = itertools.count()
    monkeypatch.setattr(
        ep_mod, "time", types.SimpleNamespace(monotonic = lambda: float(next(counter)))
    )


def _generate(monkeypatch, events):
    monkeypatch.setattr(
        engine_transport,
        "stream_chat_events",
        lambda url, headers, payload, cancelled: iter(events),
    )
    engine = ManagedEngine("vllm")
    engine.base_url, engine.model, engine.context = "http://engine", "m", 4096
    engine.count_tokens = lambda *a, **k: (10, "m")
    holder = {}
    text = "".join(
        engine.generate(messages = [{"role": "user", "content": "hi"}], stats_holder = holder)
    )
    return text, holder["stats"]


def test_plain_chat_keeps_timings_sent_on_the_finish_chunk(monkeypatch, ticks):
    # Strata: timings ride the finish chunk, usage follows on its own chunk.
    events = [
        _delta("Hello there"),
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "timings": _STRATA_TIMINGS,
        },
        {"choices": [], "usage": _USAGE},
    ]
    text, stats = _generate(monkeypatch, events)
    assert text == "Hello there"
    assert stats["timings"] == _STRATA_TIMINGS
    assert stats["usage"] == _USAGE


def test_plain_chat_measures_timings_when_the_engine_sends_none(monkeypatch, ticks):
    # vLLM and SGLang report usage only.
    events = [
        _delta("Hello"),
        _delta(" there"),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": _USAGE},
    ]
    _, stats = _generate(monkeypatch, events)
    timings = stats["timings"]
    assert timings["source"] == "studio"
    assert timings["predicted_n"] == 9
    assert timings["predicted_ms"] == 1000.0
    assert timings["predicted_per_second"] > 0


def test_plain_chat_measures_from_the_last_usage_update(monkeypatch, ticks):
    # A server reporting usage as it goes: the reply's timing comes from the final count.
    events = [
        _delta("Hello"),
        {"choices": [], "usage": {"prompt_tokens": 28, "completion_tokens": 1, "total_tokens": 29}},
        _delta(" there"),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": _USAGE},
    ]
    _, stats = _generate(monkeypatch, events)
    timings = stats["timings"]
    assert timings["predicted_n"] == 9
    assert timings["predicted_ms"] == 1000.0
    assert timings["predicted_per_second"] > 0


class _Stream:
    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aclose(self):
        return None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Client:
    def __init__(self, lines):
        self._lines = lines

    def stream(self, method, url, **kwargs):
        return _Stream(self._lines)


def _transport_lines(lines):
    from routes.managed_engine_chat import ManagedToolTransport

    engine = types.SimpleNamespace(
        base_url = "http://engine",
        headers = {},
        reasoning_parser = None,
        replay_reasoning = lambda messages, preserve: messages,
    )
    transport = ManagedToolTransport(_Client(lines), engine, {"model": "m"})

    async def run():
        stream = transport.stream(
            messages = [{"role": "user", "content": "hi"}],
            tools = None,
            tool_choice = None,
            cancel_event = asyncio.Event(),
        )
        return [json.loads(line[5:]) for line in [line async for line in stream]]

    return asyncio.run(run())


def test_tool_transport_measures_timings_when_the_engine_sends_none(ticks):
    chunks = _transport_lines(
        [
            "data: " + json.dumps(_delta("Hello")),
            "data: " + json.dumps(_delta(" there")),
            "data: " + json.dumps({"choices": [], "usage": _USAGE}),
        ]
    )
    assert chunks[-1]["timings"]["source"] == "studio"
    assert chunks[-1]["timings"]["predicted_n"] == 9


def test_tool_transport_carries_the_engine_timings_onto_usage(ticks):
    chunks = _transport_lines(
        [
            "data: " + json.dumps(_delta("Hello")),
            "data: "
            + json.dumps(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "timings": _STRATA_TIMINGS,
                }
            ),
            "data: " + json.dumps({"choices": [], "usage": _USAGE}),
        ]
    )
    assert chunks[1]["timings"] == _STRATA_TIMINGS
    # The engine's own figures, not Studio's clock, on the usage chunk the UI reads.
    assert chunks[2]["timings"] == _STRATA_TIMINGS


@pytest.mark.parametrize("early", [{"predicted_n": 1, "predicted_per_second": 10.0}, None])
def test_tool_transport_puts_the_latest_engine_timings_on_usage(ticks, early):
    # An early rate (or a null field) mid-stream, the reply's rate on the finish chunk.
    chunks = _transport_lines(
        [
            "data: " + json.dumps({**_delta("Hello"), "timings": early}),
            "data: " + json.dumps(_delta(" there")),
            "data: "
            + json.dumps(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "timings": _STRATA_TIMINGS,
                }
            ),
            "data: " + json.dumps({"choices": [], "usage": _USAGE}),
        ]
    )
    assert chunks[-1]["timings"] == _STRATA_TIMINGS


def test_tool_transport_measures_when_the_engine_sends_null_timings(ticks):
    chunks = _transport_lines(
        [
            "data: " + json.dumps({**_delta("Hello"), "timings": None}),
            "data: " + json.dumps(_delta(" there")),
            "data: " + json.dumps({"choices": [], "usage": _USAGE, "timings": None}),
        ]
    )
    assert chunks[-1]["timings"]["source"] == "studio"
    assert chunks[-1]["timings"]["predicted_n"] == 9
