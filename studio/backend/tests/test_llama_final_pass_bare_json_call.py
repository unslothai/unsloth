# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""tool_choice "none" leaves a Llama 3.x bare-JSON call in the final-pass text; it must not be shown."""

from __future__ import annotations

import json

import pytest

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


def _python_tool():
    return {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run Python.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }


def _content_stream(text: str, step: int = 3) -> list[str]:
    return [_sse({"content": text[i : i + step]}) for i in range(0, len(text), step)] + [
        _finish("stop"),
        _done(),
    ]


RETRY_ANSWER = "The search found RESULT_OK."


def _final_pass(
    monkeypatch,
    final_text: str,
    tools = None,
    step: int = 3,
    payloads: list[dict] | None = None,
):
    payloads = [] if payloads is None else payloads
    # A call-only final answer is re-asked once without tools (#18820), so the third stream is that retry's answer.
    streams = [
        [_tool_call_sse("web_search", {"query": "a"}, "c1"), _finish("tool_calls"), _done()],
        _content_stream(final_text, step),
        _content_stream(RETRY_ANSWER, step),
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")
    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        tools or [_web_search_tool()],
        max_tool_iterations = 1,
    )
    assert payloads[1].get("tool_choice") == "none"
    return [e["text"] for e in events if e.get("type") == "content"]


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "web_search", "parameters": {"query": "again"}}',
        '{"type": "function", "function": "web_search", "parameters": {"query": "again"}}',
        '{"name": "web_search", "parameters": {"query": "a"}}; {"name": "web_search", "parameters": {"query": "b"}}',
        '{"name": "web_search", "parameters": {"query": "a"}}\n{"name": "web_search", "parameters": {"query": "b"}}',
    ],
)
@pytest.mark.parametrize("step", [1, 3])
def test_final_pass_does_not_show_a_bare_json_call(monkeypatch, text, step):
    payloads: list[dict] = []
    shown = _final_pass(monkeypatch, text, step = step, payloads = payloads)
    # No fragment either: a chained peer whose name has not arrived yet must not stream.
    assert not any("{" in s or "web_search" in s for s in shown), shown
    # The call-only answer is re-asked without tools, and that answer is what the user sees.
    assert len(payloads) == 3 and "tools" not in payloads[2], payloads
    assert "".join(shown).endswith(RETRY_ANSWER), shown


@pytest.mark.parametrize(
    "text",
    [
        "The search found RESULT_OK.",
        '{"answer": 4, "unit": "apples"}',
        'Here is the JSON: {"name": "web_search", "parameters": {"query": "x"}}',
    ],
)
def test_final_pass_answers_are_unchanged(monkeypatch, text):
    payloads: list[dict] = []
    shown = _final_pass(monkeypatch, text, payloads = payloads)
    assert shown[-1] == text
    assert len(payloads) == 2, "a real answer must not be re-asked"


CODE_CALL = '{"name": "python", "parameters": {"code": "print(1)"}}'


@pytest.mark.parametrize("text", [CODE_CALL, CODE_CALL[:-1], f"{CODE_CALL}; {CODE_CALL}"])
@pytest.mark.parametrize("step", [1, 3])
def test_a_bare_call_of_a_code_tool_as_the_final_answer_is_asked_again(monkeypatch, text, step):
    payloads: list[dict] = []
    tools = [_web_search_tool(), _python_tool()]
    shown = _final_pass(monkeypatch, text, tools, step, payloads)
    assert len(payloads) == 3 and "tools" not in payloads[2]
    assert "{" not in "".join(shown) and shown[-1] == RETRY_ANSWER, shown


def test_a_bare_call_of_a_code_tool_beside_an_answer_stays_visible(monkeypatch):
    text = f"{CODE_CALL} prints 1."
    payloads: list[dict] = []
    shown = _final_pass(monkeypatch, text, [_web_search_tool(), _python_tool()], 3, payloads)
    assert shown[-1] == text and len(payloads) == 2


def test_bare_json_name_offsets(monkeypatch):
    from core.inference import tool_call_parser as parser

    probe = (
        '{"title":"日本語","function":"web_search","name":"data","n":-1.25e3,'
        '"nested":[{"name":"ignored"}],"name":null,"bad":oops,"tail":"open'
    )
    decode = json.JSONDecoder.raw_decode
    seen = []

    def record(
        self,
        text,
        idx = 0,
    ):
        seen.append((text is probe, idx))
        return decode(self, text, idx)

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", record)
    for enabled in (False, True):
        monkeypatch.setattr(parser, "_JSON_NAME_OFFSETS", enabled)
        seen.clear()
        assert parser._top_level_bare_json_name(probe) == "web_search"
        assert len(seen) == 15
        assert all(same == enabled and (idx > 0) == enabled for same, idx in seen)


def test_final_pass_releases_unclosed_ordinary_json_at_end(monkeypatch):
    text = '{"answer": [1, 2'
    shown = _final_pass(monkeypatch, text)
    assert shown[-1] == text


@pytest.mark.parametrize("value", ['[["]"],{"name":"x"},[1,2]]', '{"a":{"name":"}"},"b":1}'])
def test_stream_json_data_resumes_until_first_value_closes(value):
    from core.inference.llama_cpp import _StreamingJsonData

    scan = _StreamingJsonData()
    text = '{"results":' + value
    for k in range(text.index(":") + 2, len(text)):
        assert scan.incomplete(text[:k])
    # A late key can now be a real call. Do not bypass the existing classifier.
    assert not scan.incomplete(text + ',"name":"web_search"}')
    assert not scan.incomplete('{"na\\u006de":[')
    assert not scan.incomplete('{"function":{')
    assert scan.incomplete('{"results":["abc' + chr(92))
    assert scan.incomplete('{"results":["abc' + chr(92) + '"]')
    assert not scan.incomplete('{"results":["abc' + chr(92) + '"]"]')
    assert scan.incomplete('{"results":[[1],')
    assert not scan.incomplete('{"results":[1],"name":"web_search"')


def test_final_pass_stream_json_data_keeps_nested_names(monkeypatch):
    from core.inference import llama_cpp

    answer = json.dumps({"rows": [{"name": "web_search", "kinds": ["nested"]}] * 600})
    old = llama_cpp.strip_leading_bare_json_call
    calls = []

    def record(text, *args, **kwargs):
        calls.append(text)
        return old(text, *args, **kwargs)

    monkeypatch.setattr(llama_cpp, "strip_leading_bare_json_call", record)
    monkeypatch.setattr(llama_cpp, "_STREAM_JSON_DATA", False)
    baseline = _final_pass(monkeypatch, answer, step = 231)
    assert any(16384 <= len(t) < len(answer) for t in calls)
    calls.clear()
    monkeypatch.setattr(llama_cpp, "_STREAM_JSON_DATA", True)
    assert _final_pass(monkeypatch, answer, step = 231) == baseline
    assert baseline[-1] == answer
    assert not any(16384 <= len(t) < len(answer) for t in calls)
    assert answer in calls


def test_stream_json_scalar_header():
    from core.inference.llama_cpp import _StreamingJsonData

    scan = _StreamingJsonData()
    start = '{"v":1, "ok": true, "x":null, "title":"a,[]", "rows":['
    for suffix in ("", '[1],{"name":"x"},', '"a' + chr(92), '"]'):
        start += suffix
        assert scan.incomplete(start)
    assert not scan.incomplete(start + '"],"name":"web_search"}')
    assert not scan.incomplete('{"v":1,"na\\u006de":[')
    assert not scan.incomplete('{"function":"web_search","rows":[')
    assert not scan.incomplete('{"v":1e,"rows":[')
    assert scan.incomplete('{"v":1,"data":{"name":"example"}'[:-1])
    assert scan.incomplete('{"rows":[1,')


@pytest.mark.parametrize("tail", ["]}", '],"name":"web_search","parameters":{}}', '},"name":"web_'])
def test_final_pass_header_keeps_pending_key_hold(monkeypatch, tail):
    from core.inference import llama_cpp

    prefix = json.dumps({"version": 1, "rows": [{"name": "x", "tags": [1]}] * 600})[:-2]
    monkeypatch.setattr(llama_cpp, "_STREAM_JSON_DATA", False)
    baseline = _final_pass(monkeypatch, prefix + tail, step = 157)
    monkeypatch.setattr(llama_cpp, "_STREAM_JSON_DATA", True)
    assert _final_pass(monkeypatch, prefix + tail, step = 157) == baseline
