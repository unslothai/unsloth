# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from core.inference.chat_template_helpers import render_template_probe
from core.inference.llama_cpp import detect_reasoning_flags
from models.inference import AnthropicMessagesRequest
from routes import inference as inf
from studio.backend.tests.test_anthropic_messages import _mock_backend

THOUGHT = "the fault is in line 41"
_TURNS = (
    "{% for m in messages %}{% if m.reasoning_content and KEEP %}<think>{{ m.reasoning_content }}"
    "</think>{% endif %}{{ m.content }}{% endfor %}"
)
_SWITCH = _TURNS.replace("KEEP", "preserve_thinking | default(false)")
TEMPLATES = {
    "switch": _SWITCH + "{% if enable_thinking %}<think>{% endif %}",
    "always thinks": _SWITCH + "<think>",
    "always keeps": _TURNS.replace("KEEP", "true") + "{% if enable_thinking %}<think>{% endif %}",
}
ALWAYS_KEEPS = TEMPLATES["always keeps"]
_USER = [{"role": "user", "content": "q1"}, {"role": "user", "content": "q2"}]
REQUESTS = {
    "/v1/chat/completions": {
        "messages": [
            _USER[0],
            {"role": "assistant", "content": "a1", "reasoning_content": THOUGHT},
            _USER[1],
        ]
    },
    "/v1/messages": {
        "max_tokens": 16,
        "messages": [
            _USER[0],
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": THOUGHT, "signature": "s"},
                    {"type": "text", "text": "a1"},
                ],
            },
            _USER[1],
        ],
    },
    "/v1/responses": {
        "input": [
            _USER[0],
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": THOUGHT}],
            },
            {"role": "assistant", "content": "a1"},
            _USER[1],
        ]
    },
}


def _prompt(
    monkeypatch,
    route,
    request,
    template = ALWAYS_KEEPS,
):
    flags = detect_reasoning_flags(template, "org/model")
    seen = {}

    def generate(messages = None, **kwargs):
        seen.update(messages = messages, preserve = kwargs.get("preserve_thinking"))
        yield "done"

    async def switch(*args, **kwargs):
        return None

    _mock_backend(
        monkeypatch,
        generate_chat_completion = generate,
        preserve_thinking_default = flags["preserve_thinking_default"],
        **{k: flags[k] for k in ("supports_reasoning", "reasoning_always_on")},
    )
    monkeypatch.setattr(inf, "_maybe_auto_switch_model", switch)
    app = FastAPI()
    app.include_router(inf.router, prefix = "/v1")
    app.dependency_overrides[inf.get_current_subject] = lambda: "test"
    with TestClient(app) as client:
        response = client.post(route, json = {"model": "m", **request})
    assert response.status_code == 200, response.text

    preserve = seen["preserve"]
    return render_template_probe(
        template,
        messages = seen["messages"],
        enable_thinking = True,
        preserve_thinking = flags["preserve_thinking_default"] if preserve is None else preserve,
    )


@pytest.mark.parametrize("kind", list(TEMPLATES))
@pytest.mark.parametrize("route", list(REQUESTS))
@pytest.mark.parametrize("sent", [None, False])
def test_an_earlier_thought_reaches_the_prompt(monkeypatch, route, kind, sent):
    field = {} if sent is None else {"preserve_thinking": sent}
    if route == "/v1/responses":
        field = {"chat_template_kwargs": field}
    prompt = _prompt(monkeypatch, route, {**REQUESTS[route], **field}, TEMPLATES[kind])
    kept = sent is None or (kind == "always keeps" and route != "/v1/messages")
    assert (THOUGHT in prompt) is kept


@pytest.mark.parametrize("signature", [{"signature": "from another server"}, {"signature": ""}, {}])
@pytest.mark.parametrize("cut", [False, True])
def test_messages_take_any_signature_and_a_reply_cut_in_its_thought(monkeypatch, signature, cut):
    answer = [
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "thinking", "thinking": THOUGHT, **signature},
        *([] if cut else [{"type": "text", "text": "a1"}]),
    ]
    messages = [_USER[0], {"role": "assistant", "content": answer}, _USER[1]]
    prompt = _prompt(monkeypatch, "/v1/messages", {"max_tokens": 16, "messages": messages})
    assert THOUGHT in prompt and "opaque" not in prompt


def _run(steps):
    """An answered question with a thought, then a task with ``steps`` tool calls."""
    messages = [
        {"role": "user", "content": "first question"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "earlier " * 60, "signature": ""},
                {"type": "text", "text": "a1"},
            ],
        },
        {"role": "user", "content": "the task"},
    ]
    for n in range(steps):
        call = {"type": "tool_use", "id": f"c{n}", "name": "run", "input": {"n": n}}
        result = {"type": "tool_result", "tool_use_id": f"c{n}", "content": f"result {n}"}
        messages += [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"step{n} " * 20, "signature": ""},
                    call,
                ],
            },
            {"role": "user", "content": [result]},
        ]
    return messages


def _tokens(prompt):
    return len(prompt) // 3


def _count(messages, *args, **kwargs):
    return _tokens(render_template_probe(ALWAYS_KEEPS, messages = messages, enable_thinking = True))


@pytest.fixture
def agent(monkeypatch):
    """Sends a coding agent's request and gives the prompt that would reach llama-server."""
    sent = []

    async def passthrough(llama_backend, openai_messages, *args, **kwargs):
        sent.append(
            render_template_probe(ALWAYS_KEEPS, messages = openai_messages, enable_thinking = True)
        )
        return JSONResponse({"content": [], "usage": {}})

    async def switch(*args, **kwargs):
        return None

    backend = _mock_backend(monkeypatch, count_chat_tokens = _count, supports_reasoning = True)
    monkeypatch.setattr(inf, "_maybe_auto_switch_model", switch)
    monkeypatch.setattr(inf, "_anthropic_passthrough_non_streaming", passthrough)
    app = FastAPI()
    app.include_router(inf.router, prefix = "/v1")
    app.dependency_overrides[inf.get_current_subject] = lambda: "test"
    tools = [{"name": "run", "description": "Run.", "input_schema": {"type": "object"}}]
    with TestClient(app) as client:

        def send(
            messages,
            window,
            max_tokens = 100,
            **fields,
        ):
            backend.context_length = window
            body = {"model": "m", "max_tokens": max_tokens, "messages": messages, "tools": tools}
            response = client.post("/v1/messages", json = {**body, **fields})
            assert response.status_code == 200, response.text
            count = client.post("/v1/messages/count_tokens", json = {**body, **fields})
            assert count.json()["input_tokens"] == _tokens(sent[-1])
            return sent[-1]

        yield send


def test_earlier_thoughts_stay_only_while_the_reply_keeps_its_room(agent):
    messages = _run(2)
    kept = agent(messages, 100_000)
    assert "earlier" in kept
    assert agent(messages, _tokens(kept) + 100) == kept
    left = agent(messages, _tokens(kept) + 99)
    assert "earlier" not in left and "step0" in left and "step1" in left
    assert left == agent(messages, 100_000, preserve_thinking = False)


@pytest.mark.parametrize("max_tokens", [32_000, 1_000_000])
def test_a_max_tokens_beyond_half_the_window_reserves_half(agent, max_tokens):
    messages = _run(2)
    kept = agent(messages, 100_000)
    assert agent(messages, 2 * _tokens(kept), max_tokens = max_tokens) == kept
    assert "earlier" not in agent(messages, 2 * _tokens(kept) - 2, max_tokens = max_tokens)


def test_an_asked_for_preserve_thinking_stays(agent):
    assert "earlier" in agent(_run(2), 200, preserve_thinking = True)


PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


@pytest.mark.parametrize(
    "content, size, window, kept, counts",
    [
        ("short", None, 100_000, True, 0),
        ("short", None, 2, False, 1),
        # A picture costs its tokens, not its text.
        ([PICTURE], 100, 32_000, True, 0),
        ([PICTURE] * 8, 100, 32_000, False, 1),
        # Many tokenizers give each digit its own token.
        ("31415926535" * 1_000, 11_000, 10_000, False, 1),
        ("31415926535" * 1_000, 9_900, 10_000, True, 1),
    ],
)
def test_what_is_counted_and_what_a_failed_count_does(
    monkeypatch, content, size, window, kept, counts
):
    counted = []

    def count(*args, **kwargs):
        counted.append(1)
        return size or 1 / 0

    backend = _mock_backend(
        monkeypatch, count_chat_tokens = count, context_length = window, is_vision = True
    )
    payload = AnthropicMessagesRequest(max_tokens = 100, messages = _run(2))
    messages = [{"role": "user", "content": content}]

    async def without(preserve_thinking):
        assert preserve_thinking is False
        return "without"

    fit = inf._anthropic_messages_that_fit(backend, payload, None, messages, [], None, without)
    assert (asyncio.run(fit) is messages) is kept and len(counted) == counts


def test_a_request_that_adds_little_to_a_counted_one_is_not_counted_again(monkeypatch):
    counted = []
    backend = _mock_backend(
        monkeypatch,
        count_chat_tokens = lambda rows, *a, **k: counted.append(1) or len(str(rows)) // 3,
        context_length = 1000,
    )
    payload = AnthropicMessagesRequest(max_tokens = 100, messages = _run(2))

    async def without(preserve_thinking):
        return "without"

    def fit(*contents, model = "a"):
        backend.model_identifier = model
        rows = [{"role": "user", "content": content} for content in contents]
        done = inf._anthropic_messages_that_fit(backend, payload, None, rows, [], None, without)
        return asyncio.run(done) is rows, len(counted)

    first = "digits 0123456789 " * 60
    assert fit(first) == (True, 1) and fit(first, "more") == (True, 1)
    assert fit(first, "more", model = "b") == (True, 2)
    assert fit(first, "x" * 900) == (True, 3) and fit(first, "x" * 1900) == (False, 4)
    assert fit("other", first) == (True, 5)
    assert "0123456789" not in str(inf._anthropic_counts)


@pytest.mark.parametrize("server_tools", [False, True])
def test_what_studio_adds_to_the_prompt_counts_too(monkeypatch, server_tools):
    sent = []

    def count(
        messages,
        _system = None,
        tools = None,
        **kwargs,
    ):
        return _count(messages) + _tokens(str(tools or ""))

    def generate(
        messages = None,
        tools = None,
        **kwargs,
    ):
        sent.append((messages, count(messages, None, tools)))
        yield {"type": "content", "text": "done"} if tools else "done"

    async def switch(*args, **kwargs):
        return None

    backend = _mock_backend(
        monkeypatch,
        count_chat_tokens = count,
        generate_chat_completion = generate,
        generate_chat_completion_with_tools = generate,
        supports_reasoning = True,
        context_length = 1_000_000,
    )
    monkeypatch.setattr(inf, "_maybe_auto_switch_model", switch)
    monkeypatch.setattr(inf, "current_date_prompt_line", lambda **k: "Today is a day. " * 9)
    monkeypatch.setattr(inf, "_date_gate_blocks", lambda *a: False)
    app = FastAPI()
    app.include_router(inf.router, prefix = "/v1")
    app.dependency_overrides[inf.get_current_subject] = lambda: "test"
    body = {"model": "m", **REQUESTS["/v1/messages"], "max_tokens": 1}
    if server_tools:
        body |= {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}
    with TestClient(app) as client:

        def send(window):
            backend.context_length = window
            assert client.post("/v1/messages", json = body).status_code == 200
            tokens = client.post("/v1/messages/count_tokens", json = body).json()["input_tokens"]
            assert tokens == sent[-1][1]
            return any(m.get("reasoning_content") for m in sent[-1][0]), tokens

        size = send(1_000_000)[1]
        assert send(size + 1) == (True, size)
        assert send(size)[0] is False


def test_a_forced_tool_is_counted_without_the_others(agent, monkeypatch):
    priced, fit = [], inf._anthropic_messages_that_fit

    async def spy(*args):
        priced.append([tool["function"]["name"] for tool in args[4]])
        return await fit(*args)

    monkeypatch.setattr(inf, "_anthropic_messages_that_fit", spy)
    tools = [{"name": n, "input_schema": {"type": "object"}} for n in ("run", "other")]
    agent(_run(2), 100_000, tools = tools, tool_choice = {"type": "tool", "name": "run"})
    agent(_run(2), 100_000, tools = tools)
    assert priced == [["run"]] * 2 + [["run", "other"]] * 2
