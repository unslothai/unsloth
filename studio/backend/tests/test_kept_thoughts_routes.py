# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A template that keeps every earlier thought gets it on every route."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference.chat_template_helpers import render_template_probe
from core.inference.llama_cpp import detect_reasoning_flags
from routes import inference as inf
from studio.backend.tests.test_anthropic_messages import _mock_backend

THOUGHT = "the fault is in line 41"
# As NemoChonk's, Kimi-K3's or MiniMax-M3's: every earlier thought stays, and there is no switch.
TEMPLATE = (
    "{% for m in messages %}{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>"
    "{% endif %}{{ m.content }}{% endfor %}{% if enable_thinking %}<think>{% endif %}"
)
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


def _prompt(monkeypatch, route, request):
    flags = detect_reasoning_flags(TEMPLATE, "org/model")
    seen = {}

    def generate(messages = None, **kwargs):
        seen["messages"] = messages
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

    return render_template_probe(TEMPLATE, messages = seen["messages"], enable_thinking = True)


@pytest.mark.parametrize("route", list(REQUESTS))
def test_an_earlier_thought_reaches_the_prompt(monkeypatch, route):
    assert THOUGHT in _prompt(monkeypatch, route, REQUESTS[route])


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
