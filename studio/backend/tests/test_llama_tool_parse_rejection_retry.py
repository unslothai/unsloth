# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama-server drops a reply its tool-call parser rejects; Studio re-asks with tool_choice "none" and parses it."""

from __future__ import annotations

import json

import pytest

from core.inference.stream_errors import LlamaStreamError

from .test_llama_cpp_tool_loop import (
    _done,
    _finish,
    _make_backend,
    _record_tool_calls,
    _run_tool_loop,
    _sse,
    _tool_call_sse,
    _web_search_tool,
)

_PEG = "The model produced output that does not match the expected peg-native format"
_RAW_CALL = '{"type": "function", "function": "web_search", "parameters": {"query": "mars rover"}}'


def _progress() -> str:
    return (
        "data: "
        + json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]})
        + "\n"
    )


def _error(message: str) -> str:
    return (
        "data: "
        + json.dumps({"error": {"code": 500, "message": message, "type": "server_error"}})
        + "\n"
    )


def _content_stream(text: str) -> list[str]:
    return (
        [_progress()]
        + [_sse({"content": text[i : i + 3]}) for i in range(0, len(text), 3)]
        + [_finish("stop"), _done()]
    )


@pytest.mark.parametrize(
    "message",
    [
        _PEG,
        'Failed to parse input at pos 0: {"type": "function"',
        "Failed to parse tool call arguments as JSON: [json.exception.parse_error.101]",
    ],
)
def test_rejected_reply_is_asked_again_without_the_server_parser(monkeypatch, message):
    payloads: list[dict] = []
    streams = [
        [_progress(), _error(message)],
        _content_stream(_RAW_CALL),
        _content_stream("Found it."),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search for the mars rover."}],
        [_web_search_tool()],
        max_tool_iterations = 2,
    )

    assert calls == [("web_search", {"query": "mars rover"})]
    assert [p.get("tool_choice") for p in payloads[:2]] == ["auto", "none"]
    assert payloads[1]["messages"] == payloads[0]["messages"]
    assert payloads[1]["tools"] == payloads[0]["tools"]
    shown = [e["text"] for e in events if e.get("type") == "content"]
    assert shown and shown[-1] == "Found it."
    assert not any('"function"' in text for text in shown)


def test_complete_calls_before_a_rejected_later_call_still_run(monkeypatch):
    """Llama-3.2-1B ``;``-joins two calls: the first streams whole, then the second is rejected."""
    payloads: list[dict] = []
    streams = [
        [_progress(), _tool_call_sse("web_search", {"query": "a"}, "c1"), _error(_PEG)],
        _content_stream("Done."),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        [_web_search_tool()],
        max_tool_iterations = 2,
    )

    assert calls == [("web_search", {"query": "a"})]
    assert [p.get("tool_choice") for p in payloads] == ["auto", "auto"]
    assert [e["text"] for e in events if e.get("type") == "content"][-1] == "Done."


_ANSWER = "The final answer is: $\\boxed"


def _shown(events):
    return [e["text"] for e in events if e.get("type") == "content"]


def test_answer_rejected_at_a_brace_goes_on_from_its_text(monkeypatch):
    payloads: list[dict] = []
    streams = [_content_stream(_ANSWER)[:-2] + [_error(_PEG)], _content_stream("{14}$. Done.")]
    backend = _make_backend(monkeypatch, streams, payloads)
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend, [{"role": "user", "content": "5 + 9?"}], [_web_search_tool()], max_tokens = 500
    )

    shown = _shown(events)
    assert shown[-1] == _ANSWER + "{14}$. Done."
    assert all(later.startswith(earlier) for earlier, later in zip(shown, shown[1:]))
    assert calls == [] and len(payloads) == 2
    first, second = payloads
    assert second["messages"] == [*first["messages"], {"role": "assistant", "content": _ANSWER}]
    assert second["tools"] == first["tools"] and second["tool_choice"] == "none"
    assert second["continue_final_message"] is True and second["add_generation_prompt"] is False
    assert 0 < second["max_tokens"] < 500
    assert not any("parse" in str(e.get("text")) for e in events)


def test_the_tokens_before_the_rejection_are_counted(monkeypatch):
    payloads: list[dict] = []

    def timed(text, n):
        choice = {"index": 0, "delta": {"content": text}, "finish_reason": None}
        timings = {
            "predicted_n": n,
            "predicted_ms": (n - 1) * 10.0,
            "predicted_per_second": 100.0,
        }
        return "data: " + json.dumps({"choices": [choice], "timings": timings}) + "\n"

    streams = [
        [timed(_ANSWER, 100), _error(_PEG)],
        [timed("{14}$ since", 400), _finish("length"), _done()],
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend, [{"role": "user", "content": "5 + 9?"}], [_web_search_tool()], max_tokens = 500
    )

    assert [p["max_tokens"] for p in payloads] == [500, 400]
    meta = [e for e in events if e.get("type") == "metadata"][-1]
    assert meta["usage"]["completion_tokens"] == 500
    assert meta["timings"]["predicted_n"] == 500 and meta["timings"]["predicted_ms"] == 4980.0
    assert meta["timings"]["predicted_per_second"] == pytest.approx(100.0)
    assert meta["timings"]["predicted_per_token_ms"] == pytest.approx(10.0)


def test_a_thought_before_the_rejection_is_kept(monkeypatch):
    payloads: list[dict] = []
    streams = [
        [_sse({"reasoning_content": "Five plus nine."}), _sse({"content": _ANSWER}), _error(_PEG)],
        _content_stream("{14}$"),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(backend, [{"role": "user", "content": "5 + 9?"}], [_web_search_tool()])

    assert _shown(events)[-1] == f"<think>Five plus nine.</think>{_ANSWER}{{14}}$"
    assert payloads[1]["messages"][-1] == {
        "role": "assistant",
        "content": _ANSWER,
        "reasoning_content": "Five plus nine.",
    }


def test_the_reply_joins_the_partial_the_request_goes_on_with(monkeypatch):
    payloads: list[dict] = []
    streams = [[_sse({"content": " is: $\\boxed"}), _error(_PEG)], _content_stream("{14}$")]
    backend = _make_backend(monkeypatch, streams, payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")

    _run_tool_loop(
        backend,
        [{"role": "user", "content": "5 + 9?"}, {"role": "assistant", "content": "The answer"}],
        [_web_search_tool()],
        continue_final_message = True,
    )

    assert [m["role"] for m in payloads[1]["messages"]] == ["user", "assistant"]
    assert payloads[1]["messages"][-1]["content"] == "The answer is: $\\boxed"


def test_a_call_written_after_the_text_still_runs(monkeypatch):
    payloads: list[dict] = []
    streams = [
        _content_stream("Let me look.\n")[:-2] + [_error(_PEG)],
        _content_stream(_RAW_CALL),
        _content_stream("Found it."),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        [_web_search_tool()],
        max_tool_iterations = 2,
    )

    assert calls == [("web_search", {"query": "mars rover"})]
    assert [p.get("tool_choice") for p in payloads] == ["auto", "none", "auto"]
    assert not any('"function"' in text for text in _shown(events))


def _open_call(arguments):
    call = {"index": 0, "id": "c1", "type": "function"}
    return _sse(
        {"tool_calls": [{**call, "function": {"name": "web_search", "arguments": arguments}}]}
    )


@pytest.mark.parametrize("before", ["", "Let me look. "])
def test_an_incomplete_streamed_call_is_taken_back(monkeypatch, before):
    payloads: list[dict] = []
    text = [_sse({"content": before})] if before else []
    streams = [
        [_progress(), *text, _open_call('{"query": "' + "a" * 3000), _error(_PEG)],
        _content_stream("The answer is 14."),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend, [{"role": "user", "content": "5 + 9?"}], [_web_search_tool()], max_tokens = 500
    )

    assert calls == []
    assert payloads[1]["max_tokens"] == 500 - len(text) - 1
    assert _shown(events)[-1] == before + "The answer is 14."
    assert len(payloads) == 2
    started = [e["tool_call_id"] for e in events if e.get("type") == "tool_start"]
    assert started == ["c1"] == [e["tool_call_id"] for e in events if e.get("type") == "tool_end"]


def test_a_thought_before_a_taken_back_call_is_shown_once(monkeypatch):
    streams = [
        [_sse({"reasoning_content": "Hmm."}), _open_call('{"query": "a'), _error(_PEG)],
        _content_stream("The answer is 14."),
    ]
    backend = _make_backend(monkeypatch, streams, [])
    _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(backend, [{"role": "user", "content": "5 + 9?"}], [_web_search_tool()])

    assert _shown(events)[-1] == "<think>Hmm.</think>The answer is 14."


def test_a_text_call_cut_at_a_brace_keeps_its_card(monkeypatch):
    streams = [
        [
            _sse({"content": '<tool_call>{"name": "web_search", "arguments": {"query": "'}),
            _sse({"content": "ab" * 1500}),
            _error(_PEG),
        ],
        _content_stream('{b}"}}</tool_call>'),
        _content_stream("Done."),
    ]
    backend = _make_backend(monkeypatch, streams, [])
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        [_web_search_tool()],
        max_tool_iterations = 2,
    )

    assert calls == [("web_search", {"query": "ab" * 1500 + "{b}"})]
    card = [e["type"] for e in events if e["type"] in ("tool_args", "tool_end")]
    assert card.count("tool_end") == 1 and card[-1] == "tool_end"


def test_the_step_is_asked_again_at_most_once(monkeypatch):
    payloads: list[dict] = []
    rejected = [_sse({"content": _ANSWER}), _error(_PEG)]
    backend = _make_backend(monkeypatch, [rejected, rejected], payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")

    with pytest.raises(LlamaStreamError):
        _run_tool_loop(backend, [{"role": "user", "content": "5 + 9?"}], [_web_search_tool()])
    assert len(payloads) == 2


def test_other_stream_errors_are_not_retried(monkeypatch):
    payloads: list[dict] = []
    streams = [[_progress(), _error("the request exceeds the available context size")]]
    backend = _make_backend(monkeypatch, streams, payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")

    with pytest.raises(LlamaStreamError):
        _run_tool_loop(
            backend,
            [{"role": "user", "content": "Search."}],
            [_web_search_tool()],
        )
    assert len(payloads) == 1


def test_well_formed_structured_call_is_untouched(monkeypatch):
    payloads: list[dict] = []
    streams = [
        [
            _progress(),
            _tool_call_sse("web_search", {"query": "a"}, "c1"),
            _finish("tool_calls"),
            _done(),
        ],
        _content_stream("Done."),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")

    _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        [_web_search_tool()],
        max_tool_iterations = 2,
    )

    assert calls == [("web_search", {"query": "a"})]
    assert [p.get("tool_choice") for p in payloads] == ["auto", "auto"]
