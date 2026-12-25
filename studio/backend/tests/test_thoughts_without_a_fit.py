# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The thoughts Studio adds never make a request too long that fits without them."""

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from models.inference import ChatCompletionRequest
from routes import inference as inf
from studio.backend.tests.test_extra_chat_template_kwargs import (
    _LOOKUP_TOOL,
    _backend,
    _done,
    _sse,
    _tool_call,
)

HALF = 2048


def _size(
    self,
    messages,
    system = None,
    tools = None,
    **kwargs,
):
    """A token a character. The server was launched with the switch on."""
    asked = max(i for i, m in enumerate(messages) if m["role"] == "user")
    keep = (kwargs.get("chat_template_kwargs") or {}).get("preserve_thinking", True)
    return sum(
        len(m.get("content") or "")
        + len(m.get("reasoning_content") or "") * bool(keep or i > asked)
        for i, m in enumerate(messages)
    )


def _chat(over):
    return [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "a" * 1000,
            "reasoning_content": "t" * (HALF - 1050 + over),
        },
        {"role": "user", "content": "q" * 49},
    ]


@pytest.fixture
def model(monkeypatch):
    sent = []
    streams = [[_tool_call(), _done()], [_sse({"content": "hi"}), _done()]]
    backend = _backend(monkeypatch, streams, sent)
    backend._supports_preserve_thinking = backend._preserve_thinking_default = True
    backend._adds_earlier_thoughts = True
    monkeypatch.setattr(LlamaCppBackend, "count_chat_tokens", _size)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *a, **k: "r" * 600)
    backend.streams, backend.sent = streams, sent
    return backend


def _kept(payload):
    return payload["chat_template_kwargs"].get("preserve_thinking")


@pytest.mark.parametrize("over", [0, 1])
def test_a_plain_request(model, over):
    del model.streams[0]
    list(model.generate_chat_completion(messages = _chat(over), enable_thinking = True))
    assert _kept(model.sent[0]) is (over == 0)
    assert len(model.sent[0]["messages"]) == 3


@pytest.mark.parametrize(
    "over, kept", [(-700, [True, True]), (0, [True, False]), (1, [False, False])]
)
def test_every_step_of_a_tool_run(model, over, kept):
    list(
        model.generate_chat_completion_with_tools(
            messages = _chat(over), tools = [_LOOKUP_TOOL], enable_thinking = True
        )
    )
    assert [_kept(p) for p in model.sent] == kept


@pytest.mark.parametrize("asked", [None, True])
@pytest.mark.parametrize("over", [0, 1])
def test_a_request_with_the_callers_own_tools(model, over, asked):
    request = ChatCompletionRequest(
        model = "m",
        messages = _chat(over),
        tools = [_LOOKUP_TOOL],
        enable_thinking = True,
        preserve_thinking = asked,
    )
    body = inf._build_openai_passthrough_body(request, backend_ctx = 4096, llama_backend = model)
    assert _kept(body) is bool(asked or over == 0)


@pytest.mark.parametrize("asked", [None, True, False])
@pytest.mark.parametrize("added", [True, False])
def test_what_is_asked_for_or_not_added_by_studio_stays(model, asked, added):
    model._adds_earlier_thoughts = added
    del model.streams[0]
    list(
        model.generate_chat_completion(
            messages = _chat(1), enable_thinking = True, preserve_thinking = asked
        )
    )
    assert _kept(model.sent[0]) is (False if added and asked is None else asked)


def test_a_fitted_request_keeps_them_past_the_half(model):
    del model.streams[0]
    list(
        model.generate_chat_completion(
            messages = _chat(200), enable_thinking = True, context_overflow = "truncate_oldest"
        )
    )
    assert _kept(model.sent[0]) is True


def test_a_failed_count_leaves_them_out(monkeypatch, model):
    def fail(*args, **kwargs):
        raise RuntimeError("no count")

    monkeypatch.setattr(LlamaCppBackend, "count_chat_tokens", fail)
    assert _kept(model._with_thoughts_that_fit({"messages": _chat(0)})) is False
