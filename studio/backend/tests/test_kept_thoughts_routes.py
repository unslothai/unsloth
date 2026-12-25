# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A request without preserve_thinking still has the earlier thought in its prompt, on every route."""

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
# "always keeps" as NemoChonk's, Kimi-K3's or MiniMax-M3's: there is no switch.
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

    # As llama-server renders it: the launch value unless the request says otherwise.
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


def _run(steps, reminder_at = ()):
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
        note = [{"type": "text", "text": "reminder"}] if n in reminder_at else []
        messages += [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"step{n} " * 20, "signature": ""},
                    call,
                ],
            },
            {"role": "user", "content": [result, *note]},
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


def test_requests_past_the_line_start_the_same(agent):
    window = _tokens(agent(_run(2), 100_000)) + 99
    prompts = [agent(_run(steps), window) for steps in (2, 3, 4)]
    assert all("earlier" not in prompt for prompt in prompts)
    for before, after in zip(prompts, prompts[1:]):
        assert after.startswith(before.removesuffix("<think>"))


def test_a_reminder_takes_nothing_from_the_task_while_it_fits(agent):
    prompt = agent(_run(3, reminder_at = (1,)), 100_000)
    assert "earlier" in prompt and all(f"step{n}" in prompt for n in range(3))


def test_an_asked_for_preserve_thinking_stays(agent):
    assert "earlier" in agent(_run(2), 200, preserve_thinking = True)


def test_a_short_request_costs_no_count_and_a_failed_count_drops_the_thoughts(monkeypatch):
    counted = []

    def count(*args, **kwargs):
        counted.append(1)
        raise RuntimeError("busy")

    backend = _mock_backend(monkeypatch, count_chat_tokens = count, context_length = 100_000)
    payload = AnthropicMessagesRequest(max_tokens = 100, messages = _run(2))
    kept = [{"role": "user", "content": "kept"}]

    async def without(preserve_thinking):
        assert preserve_thinking is False
        return "without"

    def fit():
        return asyncio.run(
            inf._anthropic_messages_that_fit(backend, payload, None, kept, None, None, without)
        )

    assert fit() is kept and not counted
    backend.context_length = 2
    assert fit() == "without" and counted


def test_a_request_that_adds_little_to_a_counted_one_is_not_counted_again(monkeypatch):
    counted = []
    messages = [{"role": "user", "content": "digits 0123456789 " * 60}]
    backend = _mock_backend(
        monkeypatch,
        count_chat_tokens = lambda rows, *a, **k: counted.append(rows) or len(str(rows)) // 3,
        context_length = 1000,
    )
    payload = AnthropicMessagesRequest(max_tokens = 100, messages = _run(2))

    async def without(preserve_thinking):
        return "without"

    def fit(rows, model = "a"):
        backend.model_identifier = model
        done = inf._anthropic_messages_that_fit(backend, payload, None, rows, None, None, without)
        return asyncio.run(done) is rows, len(counted)

    grown = [*messages, {"role": "user", "content": "more"}]
    assert fit(messages) == (True, 1) and fit(grown) == (True, 1)
    assert fit(grown, "b") == (True, 2)
    assert fit([*messages, {"role": "user", "content": "x" * 900}]) == (True, 3)
    assert fit([*messages, {"role": "user", "content": "x" * 1900}]) == (False, 4)
    assert fit([{"role": "user", "content": "other"}, *messages]) == (True, 5)


@pytest.mark.parametrize("pictures, kept", [(1, True), (8, False)])
def test_a_picture_costs_its_tokens_not_its_text(monkeypatch, pictures, kept):
    backend = _mock_backend(
        monkeypatch, count_chat_tokens = lambda *a, **k: 100, context_length = 32_000, is_vision = True
    )
    payload = AnthropicMessagesRequest(max_tokens = 100, messages = _run(2))
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    messages = [{"role": "user", "content": [picture] * pictures}]

    async def without(preserve_thinking):
        return "without"

    fit = asyncio.run(
        inf._anthropic_messages_that_fit(backend, payload, None, messages, None, None, without)
    )
    assert (fit is messages) is kept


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


def test_numbers_are_counted_not_guessed(monkeypatch):
    """Many tokenizers give each digit its own token."""
    backend = _mock_backend(
        monkeypatch,
        count_chat_tokens = lambda messages, *a, **k: len(str(messages)),
        context_length = 10_000,
    )
    payload = AnthropicMessagesRequest(max_tokens = 100, messages = _run(2))
    messages = [{"role": "user", "content": "31415926535" * 1_000}]

    async def without(preserve_thinking):
        return "without"

    fit = inf._anthropic_messages_that_fit(backend, payload, None, messages, [], None, without)
    assert asyncio.run(fit) == "without"


@pytest.mark.parametrize("asked", [None, True])
@pytest.mark.parametrize("added", [True, False])
@pytest.mark.parametrize("over", [0, 1])
def test_a_request_without_a_fit_keeps_them_up_to_half_of_the_window(
    monkeypatch, over, added, asked
):
    window = 4096

    def size(
        rows,
        tools = None,
        kwargs = None,
        *_,
    ):
        keep = (kwargs or {}).get("preserve_thinking")
        return sum(
            len(m.get("content") or "") + len(m.get("reasoning_content") or "") * bool(keep)
            for m in rows
        )

    backend = _mock_backend(monkeypatch, context_length = window)
    backend.preserve_thinking_default = True
    backend._adds_earlier_thoughts = added
    backend._count_prompt = size
    backend._request_reasoning_kwargs = lambda enable, effort, preserve: {
        "enable_thinking": enable,
        **({} if preserve is None else {"preserve_thinking": preserve}),
    }
    request = inf.ChatCompletionRequest(
        model = "m",
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a" * 1000, "reasoning_content": "t" * 1000},
            {"role": "user", "content": "q" * (window // 2 - 2001 + over)},
        ],
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}],
        enable_thinking = True,
        preserve_thinking = asked,
    )
    body = inf._build_openai_passthrough_body(request, backend_ctx = window, llama_backend = backend)
    dropped = bool(over and added and asked is None)
    assert body["chat_template_kwargs"].get("preserve_thinking") is (False if dropped else asked)
    assert len(body["messages"]) == 3
