# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference.llama_cpp import LlamaCppBackend
import routes.inference as inference_route
from .llama_backend_double import FakeLlamaCppBackend

_ANSWER = 'Use re.sub(r"<think>.*?</think>", "", text) to drop the block.'


def _sse(delta: dict) -> str:
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n"


def _llama_server(
    monkeypatch,
    frames,
    model_identifier = None,
    gguf_name = None,
):
    real = LlamaCppBackend.__new__(LlamaCppBackend)
    real._process = object()
    real._healthy = True
    real._port = 48847
    real._api_key = None
    real._effective_context_length = 4096
    real._supports_reasoning = True
    real._reasoning_always_on = True
    real._reasoning_style = "enable_thinking"
    real._supports_preserve_thinking = False
    real._model_identifier = model_identifier
    real._gguf_name = gguf_name

    @contextlib.contextmanager
    def fake_stream(
        _client,
        _url,
        _payload,
        _cancel_event,
        headers = None,
        first_token_deadline = None,
    ):
        yield type("R", (), {"status_code": 200, "chunks": frames, "close": lambda self: None})()

    monkeypatch.setattr(real, "_stream_with_retry", fake_stream)
    monkeypatch.setattr(
        real,
        "_iter_text_cancellable",
        lambda response, _c, first_token_deadline = None: iter(response.chunks),
    )
    monkeypatch.setattr(real, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)
    return real


class _ThinkingGguf(FakeLlamaCppBackend):
    reasoning_always_on = True
    supports_reasoning = True
    supports_tools = True

    def __init__(self, real = None):
        self._real = real

    def _request_reasoning_kwargs(self, *args, **kwargs):
        return {}

    def generate_chat_completion(self, **kwargs):
        return self._real.generate_chat_completion(**kwargs)

    def generate_chat_completion_with_tools(self, **kwargs):
        return self._real.generate_chat_completion_with_tools(**kwargs)


def _post(
    monkeypatch,
    backend,
    *,
    stream = True,
    tools = False,
    messages = None,
    **body,
):
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: tools)

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "web_search"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app).post(
        "/chat/completions",
        json = {
            "messages": messages or [{"role": "user", "content": "hi"}],
            "stream": stream,
            "enable_tools": tools,
            "continue_final_message": messages is not None,
            **body,
        },
        headers = {"X-Unsloth-Events": "1"} if tools else {},
    )
    assert response.status_code == 200, response.text
    if not stream:
        message = response.json()["choices"][0]["message"]
        return message.get("reasoning_content") or "", message["content"]
    reasoning = content = ""
    for line in response.text.splitlines():
        if not line.startswith("data: {"):
            continue
        for choice in json.loads(line[len("data: ") :]).get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
    return reasoning, content


def _stream(monkeypatch, frames, **kwargs):
    return _post(monkeypatch, _ThinkingGguf(_llama_server(monkeypatch, frames)), **kwargs)


class _ScriptedToolLoop(_ThinkingGguf):
    """Replays tool-loop events, recording one leading wrap per turn as the backend does."""

    def __init__(self, turns, answer):
        self._turns, self._answer = turns, answer

    def generate_chat_completion_with_tools(self, **kwargs):
        prov = kwargs["reasoning_provenance"]
        for index, trace in enumerate(self._turns):
            if index:
                yield {"type": "status", "text": ""}
            prov.setdefault("wraps", []).append({"len": len(trace)})
            yield {"type": "content", "text": f"<think>{trace}"}
            yield {"type": "content", "text": f"<think>{trace}</think>"}
        yield {"type": "content", "text": f"<think>{self._turns[-1]}</think>{self._answer}"}
        yield {"type": "status", "text": ""}
        yield {"type": "metadata", "finish_reason": "stop"}


class _InklingGguf(_ThinkingGguf):
    reasoning_always_on = False
    _chat_template = "<|message_model|><|content_thinking|>{{ r }}<|end_message|>"

    def _request_reasoning_kwargs(self, *args, **kwargs):
        return {"reasoning_effort": "none"}


@pytest.mark.parametrize("stream", [True, False], ids = ["sse", "json"])
@pytest.mark.parametrize("thought", ["Plan.", ""], ids = ["thought", "no_thought"])
def test_an_inkling_reply_at_effort_none_splits_only_the_servers_thought(
    monkeypatch, stream, thought
):
    frames = [_sse({"reasoning_content": thought})] if thought else []
    frames += [_sse({"content": _ANSWER}), "data: [DONE]\n"]
    backend = _InklingGguf(_llama_server(monkeypatch, frames))

    reasoning, content = _post(monkeypatch, backend, stream = stream, reasoning_effort = "none")

    assert (reasoning, content) == (thought, _ANSWER)


def test_literal_think_tags_in_the_answer_stay_answer_text(monkeypatch):
    frames = [_sse({"reasoning_content": "Plan the regex."})]
    frames += [_sse({"content": piece}) for piece in (_ANSWER[:12], _ANSWER[12:30], _ANSWER[30:])]
    frames.append("data: [DONE]\n")

    reasoning, content = _stream(monkeypatch, frames)

    assert reasoning == "Plan the regex."
    assert content == _ANSWER


def test_a_trace_that_quotes_the_closing_tag_stays_reasoning(monkeypatch):
    trace = "I'll match <think> up to </think> lazily."
    frames = [_sse({"reasoning_content": trace[:20]}), _sse({"reasoning_content": trace[20:]})]
    frames += [_sse({"content": "Here it is."}), "data: [DONE]\n"]

    reasoning, content = _stream(monkeypatch, frames)

    assert reasoning == trace
    assert content == "Here it is."


def test_a_reply_cut_off_while_thinking_leaves_no_stray_closing_tag(monkeypatch):
    frames = [_sse({"reasoning_content": "Still thinking about <think> tags"})]
    frames.append(
        "data: "
        + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
        + "\n"
    )
    frames.append("data: [DONE]\n")

    reasoning, content = _stream(monkeypatch, frames)

    assert reasoning == "Still thinking about <think> tags"
    assert content == ""


def test_a_later_reasoning_segment_stays_reasoning(monkeypatch):
    frames = [
        _sse({"reasoning_content": "Plan."}),
        _sse({"content": "Literal <think>x</think> first. "}),
        _sse({"reasoning_content": "Check."}),
        _sse({"content": _ANSWER}),
        "data: [DONE]\n",
    ]

    reasoning, content = _stream(monkeypatch, frames)

    assert reasoning == "Plan.Check."
    assert content == "Literal <think>x</think> first. " + _ANSWER


def test_a_trace_quoting_tool_tags_keeps_the_answer_with_tools_on(monkeypatch):
    trace = "Quote </think> and </function>."
    backend = _ScriptedToolLoop([trace], "OK")

    assert _post(monkeypatch, backend, tools = True) == (trace, "OK")


def test_a_later_reasoning_segment_stays_reasoning_with_tools_on(monkeypatch):
    frames = [
        _sse({"reasoning_content": "Plan."}),
        _sse({"content": "Literal <think>x</think> first. "}),
        _sse({"reasoning_content": "Check."}),
        _sse({"content": "Answer"}),
        "data: [DONE]\n",
    ]

    reasoning, content = _stream(monkeypatch, frames, tools = True)

    assert reasoning == "Plan.Check."
    assert content == "Literal <think>x</think> first. Answer"


def test_a_trace_quoting_a_tool_call_keeps_the_answer_with_tools_on(monkeypatch):
    trace = "Quote </think> and <tool_call>{}</tool_call>."
    frames = [_sse({"reasoning_content": trace}), _sse({"content": "OK"}), "data: [DONE]\n"]

    assert _stream(monkeypatch, frames, tools = True) == (trace, "OK")


def test_a_non_streamed_reply_keeps_literal_tags_where_they_were_written(monkeypatch):
    trace = "Match <think> up to </think> lazily."
    frames = [_sse({"reasoning_content": trace}), _sse({"content": _ANSWER}), "data: [DONE]\n"]

    assert _stream(monkeypatch, frames, stream = False) == (trace, _ANSWER)


def test_a_non_streamed_tool_loop_reply_keeps_literal_tags(monkeypatch):
    trace = "Quote </think> and <tool_call>{}</tool_call>."
    backend = _ScriptedToolLoop(["Search.", trace], _ANSWER)

    assert _post(monkeypatch, backend, stream = False, tools = True) == (trace, _ANSWER)


def _extract(chunks, ledger):
    extractor = inference_route._ResponsesReasoningExtractor(
        parse_think_markers = True, think_provenance = ledger
    )
    parts = [extractor.feed(chunk) for chunk in chunks] + [extractor.finish()]
    return "".join(r for r, _ in parts), "".join(v for _, v in parts)


def test_inline_reasoning_still_parses_when_the_server_split_none_out():
    chunks = ["\n", "<thi", "nk>plan</think>answer"]

    assert _extract(chunks, {"wrapped": 0}) == ("plan", "\nanswer")


def test_a_leading_literal_tag_is_answer_once_the_server_splits_reasoning():
    ledger = {"wrapped": 1, "wraps": [{"len": 5}], "claimed": 1}

    assert _extract(["<think>x</think> is the tag."], ledger) == (
        "",
        "<think>x</think> is the tag.",
    )


def test_reasoning_split_out_after_a_preface_takes_over_from_inline_parsing():
    trace = "Quote </think> literally."
    ledger = {"wrapped": 0}
    extractor = inference_route._ResponsesReasoningExtractor(
        parse_think_markers = True, think_provenance = ledger
    )
    parts = [extractor.feed("Preface. ")]
    ledger["later"] = [{"len": len(trace), "at": len("Preface. ")}]
    parts += [extractor.feed(f"<think>{trace}</think>Use <think>x</think>."), extractor.finish()]

    assert "".join(r for r, _ in parts) == trace
    assert "".join(v for _, v in parts) == "Preface. Use <think>x</think>."


def test_a_continued_answer_after_split_reasoning_keeps_literal_tags(monkeypatch):
    frames = [_sse({"content": '<think>.*?</think>", "", text).'}), "data: [DONE]\n"]
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": 'Use re.sub(r"', "reasoning_content": "Plan."},
    ]

    assert _stream(monkeypatch, frames, messages = messages) == (
        "",
        '<think>.*?</think>", "", text).',
    )
    del messages[-1]["reasoning_content"]
    inline = [_sse({"content": "<think>plan</think>answer"}), "data: [DONE]\n"]
    assert _stream(monkeypatch, inline, messages = messages) == ("plan", "answer")
    # Resuming inside a thought an inline server opened: its closing tag is still a delimiter.
    messages[-1] = {"role": "assistant", "content": "", "reasoning_content": "Plan the regex"}
    closing = [_sse({"content": " carefully.</think>Use regex."}), "data: [DONE]\n"]
    assert _stream(monkeypatch, closing, messages = messages) == ("", " carefully.Use regex.")


def test_a_split_after_an_inline_block_still_claims_its_wrap():
    ledger = {"wrapped": 0}
    extractor = inference_route._ResponsesReasoningExtractor(
        parse_think_markers = True, think_provenance = ledger
    )
    parts = [extractor.feed("<think>Inline.</think>")]
    ledger["later"] = [{"len": len("Split."), "at": len("<think>Inline.</think>")}]
    parts += [extractor.feed("<think>Split.</think>Answer <think>"), extractor.finish()]

    assert "".join(r for r, _ in parts) == "Inline.Split."
    assert "".join(v for _, v in parts) == "Answer <think>"


def test_a_held_indented_answer_after_reasoning_keeps_its_indentation(monkeypatch):
    answer = '    {"value": "hello'
    frames = [_sse({"reasoning_content": "Plan."}), _sse({"content": answer}), "data: [DONE]\n"]

    assert _stream(monkeypatch, frames, tools = True) == ("Plan.", answer)


_MARCO_MODEL = "ATH-MaaS/Marco-DeepResearch-8B-GGUF"
_MARCO_LEAK = "Draft answer.\n</think>\n\nCheck the result.\n</think>\n\nFinal answer.\n"


def _marco_completion(
    monkeypatch,
    content,
    *,
    trace = "Plan.\n",
    metadata = True,
    **kwargs,
):
    frames = [_sse({"reasoning_content": trace})] if trace else []
    for piece in content:
        frame = _sse({"content": piece})
        frames.extend((frame[:14], frame[14:]))
    frames += [
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        "data: [DONE]\n",
    ]
    real = _llama_server(
        monkeypatch,
        frames,
        gguf_name = "Marco DeepResearch 8B" if metadata else None,
        model_identifier = None if metadata else _MARCO_MODEL,
    )
    real._reasoning_always_on = False
    return _post(monkeypatch, _ThinkingGguf(real), **kwargs)


@pytest.mark.parametrize("stream", [True, False], ids = ["sse", "json"])
@pytest.mark.parametrize("tools", [True, False], ids = ["tools", "plain"])
def test_marco_recovers_the_final_answer_after_repeated_closers(monkeypatch, stream, tools):
    content = ["Draft answer.\n</th", "ink>\n\nCheck the result.\n</", "think>\n\nFinal answer.\n"]
    reasoning, answer = _marco_completion(monkeypatch, content, stream = stream, tools = tools)

    assert reasoning == "Plan.\nDraft answer.\n\nCheck the result.\n"
    assert answer == "Final answer.\n"


@pytest.mark.parametrize("tool_budget", [None, 1], ids = ["next-round", "final-pass"])
def test_marco_thoughts_only_tool_round_keeps_later_reasoning_fallback(monkeypatch, tool_budget):
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *_a, **_k: "4")
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "web_search", "arguments": '{"query": "2+2"}'},
    }
    done = "data: [DONE]\n"
    rounds = [
        [
            _sse({"reasoning_content": "Plan.\n"}),
            _sse({"content": "Search first.\n</think>\nStill planning.\n</think>\n"}),
            _sse({"tool_calls": [call]}),
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
            done,
        ],
        [
            _sse({"reasoning_content": "The answer is 4."}),
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
            done,
        ],
    ]
    real = _llama_server(monkeypatch, [], gguf_name = "Marco DeepResearch 8B")
    real._reasoning_always_on = False
    opened = []

    @contextlib.contextmanager
    def fake_stream(
        _client,
        _url,
        payload,
        _cancel,
        headers = None,
        first_token_deadline = None,
    ):
        opened.append(payload)
        frames = rounds[min(len(opened), len(rounds)) - 1]
        yield type("R", (), {"status_code": 200, "chunks": frames, "close": lambda self: None})()

    monkeypatch.setattr(real, "_stream_with_retry", fake_stream)
    reasoning, answer = _post(
        monkeypatch, _ThinkingGguf(real), tools = True, max_tool_calls_per_message = tool_budget
    )

    assert len(opened) == 2
    assert reasoning == "Plan.\nSearch first.\nStill planning.\nThe answer is 4."
    assert answer == "The answer is 4."


@pytest.mark.parametrize(
    "block", ["<think>\nCheck again.\n</think>", "<think>Check again.</think>"]
)
def test_marco_preserves_answer_text_between_explicit_thought_blocks(monkeypatch, block):
    content = [f"Intro.\n{block}\n\nFinal answer."]

    assert _marco_completion(monkeypatch, content, metadata = False) == (
        "Plan.\nCheck again.\n",
        "Intro.\n\nFinal answer.",
    )


@pytest.mark.parametrize("thought", ["Plan.\n", ""])
def test_marco_streams_the_answer_inside_its_tags(monkeypatch, thought):
    answer = "First sentence. Second sentence.\n```xml\n<think>\n</think>\n</answer>\n```"
    finished = False
    before_finish = []

    def frames():
        nonlocal finished
        if thought:
            yield _sse({"reasoning_content": thought})
        yield _sse({"content": "<ans"})
        yield _sse({"content": "wer>\nFirst sentence. "})
        yield _sse({"content": "Second sentence.\n```xml\n<think>\n</think>\n</answer>"})
        yield _sse({"content": "\n```\n</ans"})
        yield _sse({"content": "wer>"})
        finished = True
        yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
        yield "data: [DONE]\n"

    real = _llama_server(monkeypatch, frames(), model_identifier = _MARCO_MODEL)
    real._reasoning_always_on = False
    original_open = real._stream_with_retry
    original_generate = real.generate_chat_completion

    def open_with_boundary(client, url, payload, *args, **kwargs):
        assert payload["messages"][0]["role"] == "system"
        assert "inside <answer> and </answer>" in payload["messages"][0]["content"]
        assert '"<answer>\\n"' in payload["grammar"]
        assert '"\\n</answer>"' in payload["grammar"]
        return original_open(client, url, payload, *args, **kwargs)

    def observe_generation(**kwargs):
        for value in original_generate(**kwargs):
            if not finished and isinstance(value, str):
                before_finish.append(value)
            yield value

    monkeypatch.setattr(real, "_stream_with_retry", open_with_boundary)
    monkeypatch.setattr(real, "generate_chat_completion", observe_generation)
    assert _post(monkeypatch, _ThinkingGguf(real)) == (thought, answer)
    assert any(value.endswith("First sentence. ") for value in before_finish)


@pytest.mark.parametrize("separator", [" ", "\t", " \n", "\n \n"])
def test_marco_answer_frame_allows_the_grammar_whitespace_before_it(monkeypatch, separator):
    frames = [
        _sse({"reasoning_content": "Plan."}),
        _sse({"content": separator + "<ans"}),
        _sse({"content": "wer>\nOK\n</answer>"}),
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        "data: [DONE]\n",
    ]
    real = _llama_server(monkeypatch, frames, model_identifier = _MARCO_MODEL)
    real._reasoning_always_on = False

    assert _post(monkeypatch, _ThinkingGguf(real)) == ("Plan.", "OK")


@pytest.mark.parametrize("options", [{"stream": False}, {"max_tokens": 32}, {"stop": ["END"]}])
def test_marco_skips_answer_boundary_for_constrained_completions(monkeypatch, options):
    frames = [_sse({"reasoning_content": "Plan."}), _sse({"content": "OK"}), "data: [DONE]\n"]
    real = _llama_server(monkeypatch, frames, model_identifier = _MARCO_MODEL)
    real._reasoning_always_on = False
    original_open = real._stream_with_retry

    def open_without_boundary(client, url, payload, *args, **kwargs):
        assert "grammar" not in payload
        assert all(
            "inside <answer> and </answer>" not in message["content"]
            for message in payload["messages"]
        )
        return original_open(client, url, payload, *args, **kwargs)

    monkeypatch.setattr(real, "_stream_with_retry", open_without_boundary)
    assert _post(monkeypatch, _ThinkingGguf(real), **options) == ("Plan.", "OK")


@pytest.mark.parametrize(
    "answer",
    [
        "    indented answer\n",
        _ANSWER,
        "One literal closing tag follows.\n</think>\nEnd.",
        "```xml\n<think>\nexample\n</think>\n</think>\n```\nDone.",
        "~~~xml\n</think>\n</think>\n~~~\nDone.",
        "```html\n<answer>\n</answer>\n```\nDone.",
    ],
)
def test_marco_keeps_normal_answers_and_literal_tag_examples(monkeypatch, answer):
    assert _marco_completion(monkeypatch, [answer]) == ("Plan.\n", answer)


def test_marco_leaves_trailing_reasoning_in_its_channel_when_no_answer_arrives(monkeypatch):
    assert _marco_completion(monkeypatch, [_MARCO_LEAK.rsplit("Final answer.", 1)[0]]) == (
        "Plan.\nDraft answer.\n\nCheck the result.\n",
        "",
    )


def test_marco_keeps_the_existing_fallback_for_a_clean_reasoning_only_stop(monkeypatch):
    assert _marco_completion(monkeypatch, []) == ("Plan.\n", "Plan.\n")


def test_marco_without_native_thought_leaves_the_existing_inline_parser_in_charge(monkeypatch):
    actual = _marco_completion(monkeypatch, [_MARCO_LEAK], trace = "")
    frames = [_sse({"content": _MARCO_LEAK}), "data: [DONE]\n"]

    assert actual == _stream(monkeypatch, frames)


def test_marco_respects_explicit_thinking_off(monkeypatch):
    assert _marco_completion(monkeypatch, [_MARCO_LEAK], enable_thinking = False) == (
        "Plan.\n",
        _MARCO_LEAK,
    )


def test_other_models_keep_their_standalone_tags(monkeypatch):
    frames = [
        _sse({"reasoning_content": "Plan.\n"}),
        _sse({"content": _MARCO_LEAK}),
        "data: [DONE]\n",
    ]
    real = _llama_server(monkeypatch, frames, model_identifier = "Qwen/Qwen3-8B-GGUF")

    assert _post(monkeypatch, _ThinkingGguf(real)) == ("Plan.\n", _MARCO_LEAK)


@pytest.mark.parametrize("tools", [True, False], ids = ["tools", "plain"])
def test_marco_keeps_the_held_answer_when_the_stream_stops_early(monkeypatch, tools):
    frames = [_sse({"reasoning_content": "Plan.\n"}), _sse({"content": "Partial answer"})]
    real = _llama_server(monkeypatch, frames, model_identifier = _MARCO_MODEL)
    real._reasoning_always_on = False

    assert _post(monkeypatch, _ThinkingGguf(real), tools = tools) == ("Plan.\n", "Partial answer")


def test_marco_flushes_the_held_answer_before_a_stream_error():
    from core.inference.marco_reasoning import repair_marco_reasoning_stream

    error = 'data: {"error":{"message":"boom"}}\n'
    frames = [_sse({"reasoning_content": "Plan.\n"}), _sse({"content": "Partial answer"}), error]
    rows = list(repair_marco_reasoning_stream(frames))

    assert rows[-1] == error
    answer = "".join(
        (json.loads(row[6:])["choices"][0]["delta"].get("content") or "")
        for row in rows[:-1]
        if row.startswith("data: {") and "choices" in row
    )
    assert answer == "Partial answer"


def test_marco_flushes_the_held_answer_when_the_upstream_read_fails():
    import httpx

    from core.inference.marco_reasoning import repair_marco_reasoning_stream

    def upstream():
        yield _sse({"reasoning_content": "Plan.\n"})
        yield _sse({"content": "Partial answer"})
        raise httpx.ReadTimeout("stalled")

    rows = []
    with pytest.raises(httpx.ReadTimeout):
        for row in repair_marco_reasoning_stream(upstream()):
            rows.append(row)

    answer = "".join(
        json.loads(row[6:])["choices"][0]["delta"].get("content") or ""
        for row in rows
        if row.startswith("data: {")
    )
    assert answer == "Partial answer"
