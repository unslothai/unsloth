# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The thoughts Studio adds never make a request too long that fits without them."""

import asyncio
import json

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from models.inference import ChatCompletionRequest, ChatCountTokensRequest
from routes import inference as inf
from studio.backend.tests import test_sf_client_tools_passthrough as route_test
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


@pytest.mark.parametrize("url, kept", [("[image]", False), (None, True)])
def test_a_picture_is_priced_not_taken_for_its_text(monkeypatch, model, url, kept):
    monkeypatch.setattr(LlamaCppBackend, "_count_prompt", lambda *args: HALF + 1)
    chat = _chat(-900)
    if url:
        chat[2]["content"] = [{"type": "image_url", "image_url": {"url": url}}]
    assert _kept(model._with_thoughts_that_fit({"messages": chat})) is kept


SWITCH = (
    "{% for m in messages %}{% if m.reasoning_content and preserve_thinking | default(false) %}"
    "<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}{% endfor %}"
    "{% if enable_thinking %}<think>{% endif %}"
)
KEEPS = SWITCH.replace("default(false)", "default(true)")


def _other_engine(
    monkeypatch,
    engine,
    template = SWITCH,
    **info,
):
    from core.inference.llama_cpp import detect_reasoning_flags

    detect = inf._detect_safetensors_features
    backend = route_test._ScriptedBackend(route_test._fixed("plain"))
    entry = backend.models["sf-model"]
    entry.update(chat_template_info = {"template": template}, context_length = 4096, **info)
    if engine == "mlx":
        entry["is_mlx"] = True
    else:
        entry.update(engine = engine, reasoning_flags = detect_reasoning_flags(template, "m"))
    backend.counted = []

    def count(
        messages,
        system_prompt = "",
        **kwargs,
    ):
        backend.counted.append(messages)
        return _size(None, messages, chat_template_kwargs = kwargs), "m"

    backend.count_chat_tokens = count
    backend.compact_chat_context = lambda messages, system_prompt = "", **kwargs: {
        "messages": messages,
        "system_prompt": system_prompt,
    }
    route_test._install(monkeypatch, backend)
    monkeypatch.setattr(inf, "_detect_safetensors_features", detect)
    return backend


def _sent(
    backend,
    over = 0,
    **fields,
):
    fields = {"messages": _chat(over), "enable_thinking": True, "enable_tools": False, **fields}
    asyncio.run(
        inf.openai_chat_completions(route_test._request(**fields), route_test._Request(), "u")
    )
    return backend.calls[-1].get("preserve_thinking")


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_an_engine_of_studio_keeps_them_only_with_a_fit(monkeypatch, engine):
    backend = _other_engine(monkeypatch, engine)
    assert not _sent(backend) and not backend.counted
    assert _sent(backend, context_overflow = "truncate_oldest") is True
    assert _sent(backend, preserve_thinking = True) is True
    assert _sent(_other_engine(monkeypatch, engine, KEEPS)) is True


def test_mlx_and_transformers_keep_them_while_half_is_free(monkeypatch):
    backend = _other_engine(monkeypatch, "mlx")
    assert _sent(backend, -900) is True and not backend.counted
    assert _sent(backend, 0) is True and not _sent(backend, 1)
    assert len(backend.counted) == 2
    assert _sent(backend, 1, context_overflow = "truncate_oldest") is True
    assert _sent(backend, 1, preserve_thinking = True) is True
    assert len(backend.counted) == 2
    own = _other_engine(monkeypatch, "mlx", KEEPS, chat_template_override_requested = SWITCH)
    assert not _sent(own, -900)


@pytest.mark.parametrize("over", [0, 1])
def test_the_token_count_of_mlx_is_of_what_is_sent(monkeypatch, over):
    backend = _other_engine(monkeypatch, "mlx")
    request = ChatCountTokensRequest(
        model = "m", messages = _chat(over), enable_thinking = True, enable_tools = False
    )
    counted = asyncio.run(inf._mlx_count_chat_tokens(request))
    assert json.loads(counted.body)["input_tokens"] == (HALF if over == 0 else 1050)
