# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stop string ends the answer, not the reasoning, when the client brings its own tools."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.inference as inf_mod
from auth.authentication import get_current_subject
from core.inference.answer_stops import AnswerStops, cut_sse_at_answer_stop
from core.inference.llama_cpp import LlamaCppBackend

THOUGHT = "Count to 5, then say END."
CALL = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
SCHEMA = {"type": "object", "properties": {}}
TOOLS = {
    "/v1/chat/completions": [
        {"type": "function", "function": {"name": "lookup", "parameters": SCHEMA}}
    ],
    "/v1/messages": [{"name": "lookup", "input_schema": SCHEMA}],
}


class _Frames(httpx.AsyncByteStream):
    def __init__(self, lines, sent):
        self._lines, self._sent = lines, sent

    async def __aiter__(self):
        for line in self._lines:
            self._sent.append(line)
            yield line.encode()


def _llama_server(answer, calls, requests):
    """llama-server's own stop matches over the reasoning too."""

    def handler(request):
        body = json.loads(request.content)
        sent = []
        requests.append((body, sent))
        thought, text, tool_calls = THOUGHT, answer, calls
        for stop in body.get("stop") or []:
            if stop in thought:
                thought, text, tool_calls = thought[: thought.index(stop)], "", []
            elif stop in text:
                text, tool_calls = text[: text.index(stop)], []
        finish = "tool_calls" if tool_calls else "stop"
        usage = {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}
        if not body["stream"]:
            message = {"role": "assistant", "reasoning_content": thought, "content": text}
            if tool_calls:
                message["tool_calls"] = tool_calls
            return httpx.Response(
                200,
                json = {"choices": [{"message": message, "finish_reason": finish}], "usage": usage},
            )
        deltas = [{"reasoning_content": thought}]
        deltas += [{"content": text[i : i + 2]} for i in range(0, len(text), 2)]
        deltas += [{"tool_calls": [{"index": i, **call}]} for i, call in enumerate(tool_calls)]
        head = {"created": 1700000000, "system_fingerprint": "b1-test"}
        extra = {**head, "timings": {"prompt_n": 10, "cache_n": 30, "predicted_n": 7}}
        chunks = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": None}], **extra}
            for delta in deltas
        ]
        chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        chunks.append({"choices": [], "usage": usage, **extra})
        lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]
        return httpx.Response(
            200, stream = _Frames(lines, sent), headers = {"content-type": "text/event-stream"}
        )

    return handler


def _ask(
    monkeypatch,
    path,
    stream,
    stop,
    answer = "1, 2, 3, 4, 5, 6 END bye",
    calls = (),
    requests = None,
    server = None,
    effort_levels = None,
    **fields,
):
    real = LlamaCppBackend.__new__(LlamaCppBackend)
    real._supports_reasoning = True
    real._reasoning_always_on = False
    real._reasoning_style = "enable_thinking" if effort_levels is None else "reasoning_effort"
    real._supports_preserve_thinking = False
    if effort_levels is not None:
        real._chat_template = (
            f"{{%- if reasoning_effort not in {list(effort_levels)} %}}"
            "{{- raise_exception('unsupported reasoning_effort') }}{%- endif %}"
        )
    backend = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        supports_tools = True,
        supports_reasoning = True,
        model_identifier = "test-model",
        context_length = 4096,
        base_url = "http://llama.test",
        count_chat_tokens = lambda *_a, **_k: 5,
        _answer_stops = real._answer_stops,
        _request_reasoning_kwargs = real._request_reasoning_kwargs,
        _window_thinking_budget = lambda *_a, **_k: None,
    )
    monkeypatch.setattr(inf_mod, "get_llama_cpp_backend", lambda: backend)
    client = httpx.AsyncClient
    transport = httpx.MockTransport(
        server or _llama_server(answer, list(calls), [] if requests is None else requests)
    )
    monkeypatch.setattr(
        inf_mod.httpx, "AsyncClient", lambda *_a, **_k: client(transport = transport, timeout = 60)
    )
    app = FastAPI()
    app.include_router(inf_mod.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    openai = path.endswith("completions")
    body = {
        "messages": [{"role": "user", "content": "Count."}],
        "max_tokens": 64,
        "stream": stream,
        "tools": TOOLS[path],
        "stop" if openai else "stop_sequences": stop,
        **({"stream_options": {"include_usage": True}} if openai and stream else {}),
        **fields,
    }
    reply = TestClient(app).post(path, json = body)
    assert reply.status_code == 200, reply.text
    return _openai_reply(reply, stream) if openai else _anthropic_reply(reply, stream)


def _frames(reply):
    return [json.loads(l[6:]) for l in reply.text.splitlines() if l.startswith("data: {")]


def _openai_reply(reply, stream):
    if not stream:
        (choice,) = reply.json()["choices"]
        message = choice["message"]
        return SimpleNamespace(
            thought = message["reasoning_content"],
            text = message["content"] or "",
            calls = len(message.get("tool_calls") or []),
            finish = choice["finish_reason"],
            raw = reply.text,
        )
    frames = _frames(reply)
    choices = [choice for frame in frames for choice in frame.get("choices") or []]
    joined = lambda key: "".join(c["delta"].get(key) or "" for c in choices)  # noqa: E731
    return SimpleNamespace(
        thought = joined("reasoning_content"),
        text = joined("content"),
        calls = sum(bool(c["delta"].get("tool_calls")) for c in choices),
        finish = [c["finish_reason"] for c in choices if c.get("finish_reason")][-1],
        usage = [frame["usage"] for frame in frames if frame.get("usage")],
        raw = reply.text,
    )


def _anthropic_reply(reply, stream):
    if not stream:
        message = reply.json()
        blocks = message["content"]
        return SimpleNamespace(
            text = "".join(b.get("text", "") for b in blocks),
            calls = sum(b["type"] == "tool_use" for b in blocks),
            finish = message["stop_reason"],
            stop = message["stop_sequence"],
        )
    frames = _frames(reply)
    (end,) = [frame["delta"] for frame in frames if frame["type"] == "message_delta"]
    return SimpleNamespace(
        text = "".join((f.get("delta") or {}).get("text", "") for f in frames),
        calls = sum((f.get("content_block") or {}).get("type") == "tool_use" for f in frames),
        finish = end["stop_reason"],
        stop = end["stop_sequence"],
    )


@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
def test_openai_client_gets_its_answer_up_to_the_stop(monkeypatch, stream):
    reply = _ask(monkeypatch, "/v1/chat/completions", stream, ["END"])

    assert (reply.thought, reply.text) == (THOUGHT, "1, 2, 3, 4, 5, 6 ")
    assert reply.finish == "stop"
    assert "stopping_word" not in reply.raw and "timings" not in reply.raw.split("usage")[0]
    if stream:
        assert reply.usage[0]["prompt_tokens"] == 40 and reply.usage[0]["completion_tokens"] == 7
        assert reply.raw.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
def test_anthropic_client_gets_its_answer_and_the_stop_that_ended_it(monkeypatch, stream):
    reply = _ask(monkeypatch, "/v1/messages", stream, ["END"])

    assert reply.text.strip() == "1, 2, 3, 4, 5, 6"
    assert (reply.finish, reply.stop) == ("stop_sequence", "END")


@pytest.mark.parametrize("stop", ["END", "never said"])
def test_a_json_reply_keeps_what_llama_server_reports_about_itself(monkeypatch, stop):
    reply = json.loads(_ask(monkeypatch, "/v1/chat/completions", False, [stop]).raw)

    assert (reply["created"], reply["system_fingerprint"]) == (1700000000, "b1-test")
    assert reply["timings"]["predicted_n"] == 7


@pytest.mark.parametrize("path", list(TOOLS))
@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
def test_a_reply_without_the_stop_keeps_its_text_and_tool_call(monkeypatch, path, stream):
    reply = _ask(monkeypatch, path, stream, ["5,"], answer = "Looking it up: 5", calls = [CALL])

    assert reply.text == "Looking it up: 5"
    assert reply.calls == 1
    assert reply.finish in ("tool_calls", "tool_use")


@pytest.mark.parametrize("path", list(TOOLS))
@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
def test_generation_ends_at_the_stop(monkeypatch, path, stream):
    requests = []
    _ask(monkeypatch, path, stream, ["END"], "1 END" + " more" * 400, requests = requests)

    ((_body, sent),) = requests
    assert 0 < len(sent) < 20


@pytest.mark.parametrize("path", list(TOOLS))
def test_a_stopped_reply_is_not_nudged_to_call_a_tool(monkeypatch, path):
    requests = []
    reply = _ask(
        monkeypatch,
        path,
        False,
        ["the file"],
        "I will read the file.",
        requests = requests,
        nudge_tool_calls = True,
    )

    assert reply.text.strip() == "I will read"
    assert len(requests) == 1


def _cut(
    chunks,
    stop,
    done = True,
):
    async def lines():
        for chunk in chunks:
            yield f"data: {json.dumps(chunk)}"
        if done:
            yield "data: [DONE]"

    async def run():
        return [line async for line in cut_sse_at_answer_stop(lines(), AnswerStops([stop]), False)]

    out = [json.loads(line[6:]) for line in asyncio.run(run()) if line.startswith("data: {")]
    deltas = [choice["delta"] for chunk in out for choice in chunk["choices"]]
    return out, "".join(delta.get("content") or "" for delta in deltas), deltas


def _delta(**delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def test_a_tool_call_beside_the_stop_is_dropped():
    _, text, deltas = _cut([_delta(content = "a END", tool_calls = [{"index": 0, **CALL}])], "END")

    assert text == "a "
    assert not any(delta.get("tool_calls") for delta in deltas)


@pytest.mark.parametrize("usage", [[{"choices": [], "usage": {"prompt_tokens": 1}}], []])
def test_text_that_only_looked_like_a_stop_survives_an_abrupt_end(usage):
    out, text, _ = _cut([_delta(content = "FRIEND"), *usage], "ENDING", done = False)

    assert text == "FRIEND"
    assert not usage or out[-1].get("usage")


@pytest.mark.parametrize("path", list(TOOLS))
@pytest.mark.parametrize("usage", [True, False], ids = ["usage", "no-usage"])
def test_a_finished_json_reply_does_not_wait_for_the_stream_to_close(monkeypatch, path, usage):
    frames = [
        {"choices": [{"index": 0, "delta": {"reasoning_content": THOUGHT, "content": "Hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    if usage:
        frames.append({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}})

    class _HeldOpen(httpx.AsyncByteStream):
        async def __aiter__(self):
            for frame in frames:
                yield f"data: {json.dumps(frame)}\n\n".encode()
            await asyncio.sleep(5)
            raise httpx.ReadTimeout("upstream never closed")

    monkeypatch.setattr(inf_mod, "_OPENAI_PASSTHROUGH_TERMINAL_GRACE_S", 0.05)
    reply = _ask(
        monkeypatch,
        path,
        False,
        ["END"],
        server = lambda _request: httpx.Response(200, stream = _HeldOpen()),
    )
    assert reply.text.strip() == "Hi"


THINKING_OFF = {
    "/v1/chat/completions": {"enable_thinking": False},
    "/v1/messages": {"thinking": {"type": "disabled"}},
}


@pytest.mark.parametrize("path", list(TOOLS))
@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
@pytest.mark.parametrize(
    "levels,sent_effort,server_stops",
    [(("low", "high"), "low", None), (("none", "low", "high"), "none", ["END"])],
    ids = ["no-off-level", "off-level"],
)
def test_thinking_off_spares_the_reasoning_only_when_the_model_still_thinks(
    monkeypatch, path, stream, levels, sent_effort, server_stops
):
    requests = []
    reply = _ask(
        monkeypatch,
        path,
        stream,
        ["END"],
        requests = requests,
        effort_levels = levels,
        **THINKING_OFF[path],
    )

    ((body, _sent),) = requests
    assert body["chat_template_kwargs"] == {"reasoning_effort": sent_effort}
    assert body.get("stop") == server_stops
    if server_stops is None:
        assert reply.text.strip() == "1, 2, 3, 4, 5, 6"
