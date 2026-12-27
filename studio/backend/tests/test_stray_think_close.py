# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json

import pytest

from core.inference.anthropic_compat import AnthropicPassthroughEmitter, AnthropicStreamEmitter
from routes import inference

THOUGHT = "The user said hi."
CASES = [
    ("\n\n</think>\n\nHello", "\n\n\n\nHello"),
    ("</think></think>Hello", "Hello"),
    ("\n\nHello", "\n\nHello"),
    ("Close it with </think> here", "Close it with </think> here"),
    ("</thing> is not a tag", "</thing> is not a tag"),
    ("</think>", ""),
]


def _blocks(events):
    blocks = []
    for event in events:
        for line in event.splitlines():
            if not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            if data["type"] == "content_block_start":
                blocks.append([data["content_block"]["type"], ""])
            delta = data.get("delta") or {}
            if delta.get("type") in ("text_delta", "thinking_delta"):
                blocks[-1][1] += delta.get("text") or delta.get("thinking")
    return blocks


def _chunks(text, size):
    return [text[i : i + size] for i in range(0, len(text), size)]


def _passthrough(
    answer,
    size,
    thinking = True,
):
    emitter = AnthropicPassthroughEmitter(reasoning_as_thinking = thinking)
    deltas = [{"reasoning_content": THOUGHT}, *({"content": c} for c in _chunks(answer, size))]
    events = []
    for delta in deltas:
        events += emitter.feed_chunk({"choices": [{"delta": delta}]})
    events += emitter.feed_chunk({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    return _blocks(events + emitter.finish())


def _in_process(answer, size):
    emitter = AnthropicStreamEmitter()
    text, events = f"<think>{THOUGHT}</think>", []
    events += emitter.feed({"type": "content", "text": text})
    for chunk in _chunks(answer, size):
        text += chunk
        events += emitter.feed({"type": "content", "text": text})
    return _blocks(events + emitter.finish())


def _relay(deltas):
    async def upstream():
        for delta in deltas:
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    async def relayed():
        return [line async for line in inference._relay_split_thinking(upstream())]

    lines = [line for line in asyncio.run(relayed()) if line.startswith("data: {")]
    return [json.loads(line[6:])["choices"][0]["delta"] for line in lines]


@pytest.mark.parametrize("size", [1, 5, 100])
@pytest.mark.parametrize("answer,shown", CASES)
@pytest.mark.parametrize("path", [_passthrough, _in_process])
def test_streamed_claude_replies(path, answer, shown, size):
    expected = [["thinking", THOUGHT], *([["text", shown]] if shown else [])]
    assert path(answer, size) == expected


def test_a_tag_rebuilt_as_text_keeps_its_closer():
    assert _passthrough("Hello", 5, thinking = False) == [["text", f"<think>{THOUGHT}</think>Hello"]]


def test_a_tool_call_after_a_stray_close_is_kept():
    emitter = AnthropicPassthroughEmitter()
    call = {"index": 0, "id": "a", "function": {"name": "Read", "arguments": "{}"}}
    events = []
    for delta in ({"reasoning_content": THOUGHT}, {"content": "</think>"}, {"tool_calls": [call]}):
        events += emitter.feed_chunk({"choices": [{"delta": delta}]})
    assert [kind for kind, _ in _blocks(events + emitter.finish())] == ["thinking", "tool_use"]


@pytest.mark.parametrize("answer,shown", CASES)
def test_whole_claude_replies(answer, shown):
    expected = [("thinking", THOUGHT), *([("text", shown.strip())] if shown else [])]
    message = {"reasoning_content": THOUGHT, "content": answer}
    response = inference._anthropic_message_from_openai_completion(
        {"choices": [{"message": message, "finish_reason": "stop"}]},
        "msg",
        "model",
        openai_tools = None,
        allowed_tools = None,
        disable_parallel_tool_use = False,
        response_format = None,
        parse_think = True,
    )
    in_process = inference._think_markup_to_blocks(f"<think>{THOUGHT}</think>{answer}")
    blocks = json.loads(response.body)["content"]
    assert [(b["type"], b.get("text") or b.get("thinking")) for b in blocks] == expected
    assert [
        (b.type, b.thinking if b.type == "thinking" else b.text.strip()) for b in in_process
    ] == expected


@pytest.mark.parametrize("size", [1, 5, 100])
@pytest.mark.parametrize("answer,shown", CASES)
def test_codex_and_chat_replies(answer, shown, size):
    extractor = inference._ResponsesReasoningExtractor(single_block = True)
    parts = [extractor.feed("", THOUGHT)]
    parts += [extractor.feed(chunk) for chunk in _chunks(answer, size)]
    parts.append(extractor.finish())
    assert "".join(p[0] for p in parts) == THOUGHT
    assert "".join(p[1] for p in parts) == shown


@pytest.mark.parametrize("size", [1, 5, 100])
def test_only_the_closer_after_the_reasoning_is_dropped(size):
    said = "</think> is the tag. "
    reply = f"{said}<think>{THOUGHT}</think></think>Hello"
    extractor = inference._ResponsesReasoningExtractor(
        parse_think_markers = True,
        single_block = True,
        think_provenance = {"later": [{"at": len(said), "len": len(THOUGHT)}]},
    )
    parts = [extractor.feed(chunk) for chunk in _chunks(reply, size)] + [extractor.finish()]
    assert "".join(p[0] for p in parts) == THOUGHT
    assert "".join(p[1] for p in parts) == f"{said}Hello"


def test_a_stream_cut_without_a_finish_keeps_its_last_text():
    emitter = AnthropicPassthroughEmitter()
    events = []
    for delta in ({"reasoning_content": THOUGHT}, {"content": "</thi"}):
        events += emitter.feed_chunk({"choices": [{"delta": delta}]})
    assert _blocks(events + emitter.finish()) == [["thinking", THOUGHT], ["text", "</thi"]]


@pytest.mark.parametrize("said", ["\n\n", "<", "</thi", "</think>\n\n"])
@pytest.mark.parametrize("then", ["tool_calls", "refusal"])
def test_text_stays_ahead_of_a_tool_call_or_refusal_for_codex(said, then):
    from models.inference import ChatCompletionRequest, ResponsesRequest

    stream = inference._ResponsesStreamTranslator(
        payload = ResponsesRequest(model = "m", input = "hi"),
        chat_req = ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}]),
        request = None,
        monitor_id = None,
        resp_id = "resp_1",
        created_at = 1,
        model = "m",
        context_length = None,
        parse_think_markers = True,
        healer = None,
    )
    call = {"index": 0, "id": "a", "function": {"name": "Read", "arguments": "{}"}}
    events = []
    last = {"tool_calls": [call], "refusal": "No."}[then]
    for delta in ({"reasoning_content": THOUGHT}, {"content": said}, {then: last}):
        events += stream.feed({"choices": [{"delta": delta}]})
    events += stream.finish()
    sent = [json.loads(event.split("data: ", 1)[1]) for event in events]
    if then == "refusal":
        parts = [e["part"]["type"] for e in sent if e["type"] == "response.content_part.added"]
        assert parts[-2:] == ["output_text", "refusal"]
        return
    added = [e["item"]["type"] for e in sent if e["type"] == "response.output_item.added"]
    assert added == ["reasoning", "message", "function_call"]


def test_text_between_two_thoughts_is_never_joined_across_them():
    deltas = [
        {"reasoning_content": THOUGHT},
        {"content": "<"},
        {"reasoning_content": "Check."},
        {"content": "/think>Answer"},
    ]
    emitter = AnthropicPassthroughEmitter()
    events = []
    for delta in deltas:
        events += emitter.feed_chunk({"choices": [{"delta": delta}]})
    assert _blocks(events + emitter.finish()) == [
        ["thinking", THOUGHT],
        ["text", "<"],
        ["thinking", "Check."],
        ["text", "/think>Answer"],
    ]
    extractor = inference._ResponsesReasoningExtractor(single_block = True)
    parts = [extractor.feed(d.get("content", ""), d.get("reasoning_content")) for d in deltas]
    assert "".join(p[1] for p in [*parts, extractor.finish()]) == "</think>Answer"


@pytest.mark.parametrize("then", ["tool_calls", "refusal"])
def test_a_connection_chat_sends_text_before_what_follows_it(then):
    call = {"index": 0, "id": "a", "function": {"name": "Read", "arguments": "{}"}}
    last = {"tool_calls": [call], "refusal": "No."}[then]

    deltas = _relay([{"reasoning_content": THOUGHT}, {"content": "</thi"}, {then: last}])
    seen = [key for delta in deltas for key in ("content", then) if delta.get(key)]
    assert seen == ["content", then]


def test_a_blank_line_between_two_thoughts_does_not_split_the_second():
    deltas = [
        {"reasoning_content": THOUGHT},
        {"content": "\n\n"},
        {"reasoning_content": "Check "},
        {"reasoning_content": "again."},
        {"content": "Hello"},
    ]
    assert _relay(deltas) == deltas


@pytest.mark.parametrize("size", [1, 5, 100])
def test_a_stray_close_after_an_empty_thought_is_dropped(size):
    deltas = _relay([{"content": c} for c in _chunks("<think></think></think>Hello", size)])
    assert "".join(d.get("content", "") for d in deltas) == "Hello"
