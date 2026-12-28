# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json

import pytest

from core.inference import llama_cpp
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
    assert _kept(llama_cpp._with_thoughts_that_fit(model, {"messages": _chat(0)})) is False


@pytest.mark.parametrize("url, kept", [("[image]", False), (None, True)])
def test_a_picture_is_priced_not_taken_for_its_text(monkeypatch, model, url, kept):
    monkeypatch.setattr(LlamaCppBackend, "_count_prompt", lambda *args: HALF + 1)
    chat = _chat(-900)
    if url:
        chat[2]["content"] = [{"type": "image_url", "image_url": {"url": url}}]
    assert _kept(llama_cpp._with_thoughts_that_fit(model, {"messages": chat})) is kept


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


def _with_tags(
    self,
    messages,
    system = None,
    tools = None,
    **kwargs,
):
    """With the switch on every answer costs a pair of empty tags as well."""
    from core.inference.context_window import counted_without_thoughts

    kwargs = kwargs.get("chat_template_kwargs") or kwargs
    keep = kwargs.get("preserve_thinking", True) and not counted_without_thoughts.get()
    size = _size(None, messages, chat_template_kwargs = {"preserve_thinking": keep})
    return size + 40 * bool(keep) * sum(m["role"] == "assistant" for m in messages)


def _nearly_full():
    turn = [{"role": "user", "content": "q" * 200}, {"role": "assistant", "content": "a" * 190}]
    return [*(dict(m) for m in turn * 10), {"role": "user", "content": "now"}]


FITTED = dict(enable_thinking = True, preserve_thinking = True, context_overflow = "truncate_oldest")


@pytest.mark.parametrize("room, kept", [(100, False), (600, True)])
def test_tags_that_do_not_fit_go_with_the_switch(monkeypatch, model, room, kept):
    monkeypatch.setattr(LlamaCppBackend, "count_chat_tokens", _with_tags)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *a, **k: "r")
    model._effective_context_length = 3903 + 64 + room
    chat, fitted = _nearly_full(), dict(FITTED, max_tokens = 64)
    list(model.generate_chat_completion_with_tools(chat, tools = [_LOOKUP_TOOL], **fitted))
    model.streams[:] = [[_sse({"content": "hi"}), _done()]]
    list(model.generate_chat_completion(chat, **fitted))
    assert [_kept(p) for p in model.sent] == [kept] * 3
    assert [len(p["messages"]) for p in model.sent] == [21, 23, 21]


@pytest.mark.parametrize("room, kept", [(100, False), (600, True)])
def test_tags_that_do_not_fit_go_with_the_switch_of_mlx(monkeypatch, room, kept):
    from core.inference.orchestrator import InferenceOrchestrator

    backend = InferenceOrchestrator()
    backend.active_model_name = "m"
    backend.models["m"] = {"is_mlx": True, "context_length": 3903 + 64 + room}
    backend.count_chat_tokens = lambda messages, *a, **k: (_with_tags(None, messages, **k), "m")
    calls = []
    backend.generate_chat_response = lambda **call: calls.append(call) or iter(["hi"])
    list(
        backend.generate_chat_completion_with_tools(
            messages = _nearly_full(), tools = [_LOOKUP_TOOL], max_tokens = 64, **FITTED
        )
    )
    assert calls[0]["preserve_thinking"] is kept and len(calls[0]["messages"]) == 21

    route = _other_engine(monkeypatch, "mlx")
    route.models["sf-model"]["context_length"] = 3903 + 64 + room
    route.models["m"] = backend.models["m"]
    route.compact_chat_context = backend.compact_chat_context
    chat = {"messages": _nearly_full(), "max_tokens": 64, "context_overflow": "truncate_oldest"}
    assert _sent(route, **chat) is kept


def test_the_token_count_of_the_page_follows_the_switch(monkeypatch, model):
    asked = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "count_chat_tokens",
        lambda self, *a, **k: asked.append(k["chat_template_kwargs"]) or 5,
    )
    monkeypatch.setattr(llama_cpp, "_sticky_compaction_details", lambda *a, **k: (2, True, False))
    monkeypatch.setattr(
        llama_cpp,
        "_fit_with_instruction_pins",
        lambda messages, **k: (messages, {"thoughts_off": True, "prompt_tokens_after": 5}),
    )
    model._supports_tools = model._is_diffusion = False
    request = ChatCountTokensRequest(
        model = "m",
        messages = _chat(0),
        thread_id = "t",
        context_overflow = "truncate_oldest",
        breakdown = True,
    )
    kwargs = {"preserve_thinking": True}
    inf._count_chat_context_tokens(model, request, _chat(0), None, kwargs, None)
    assert asked and not any(k["preserve_thinking"] for k in asked)


@pytest.mark.parametrize("rounds", [0, 5])
def test_the_switch_goes_off_in_a_payload_sent_once_more(monkeypatch, model, rounds):
    import httpx

    monkeypatch.setattr(LlamaCppBackend, "count_chat_tokens", _with_tags)
    model._effective_context_length = 3903 + 64 + 600
    model.streams[:] = [[_sse({"content": "hi"}), _done()]]
    answer = model._stream_with_retry

    def respawn():
        model._effective_context_length -= 500
        return True

    def dies_once(client, url, payload, cancel_event, **kwargs):
        if model._effective_context_length > 4500:
            raise httpx.ConnectError("server is down")
        return answer(client, url, payload, cancel_event, **kwargs)

    monkeypatch.setattr(model, "_stream_with_retry", dies_once)
    monkeypatch.setattr(model, "_respawn_if_dead", respawn)
    fitted = dict(FITTED, max_tokens = 64, max_tool_iterations = rounds)
    list(model.generate_chat_completion_with_tools(_nearly_full(), tools = [_LOOKUP_TOOL], **fitted))
    assert [(_kept(p), len(p["messages"])) for p in model.sent] == [(False, 21)]


@pytest.mark.parametrize("rounds", [0, 5])
def test_a_cut_answer_goes_on_without_the_tags(monkeypatch, model, rounds):
    from core.inference.context_window import _reply_floor

    monkeypatch.setattr(LlamaCppBackend, "count_chat_tokens", _with_tags)
    part = " ".join(f"word{n}" for n in range(40))
    window = 3903 + 250 + len(part)
    model._effective_context_length = window + _reply_floor(window)
    cut = {
        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 40, "total_tokens": 41},
    }
    model.streams[:] = [
        [_sse({"content": part}), "data: " + json.dumps(cut) + "\n", _done()],
        [_sse({"content": " end"}), _done()],
    ]
    fitted = dict(FITTED, max_tokens = 200, context_policy = "rolling")
    fitted["max_tool_iterations"] = rounds
    list(model.generate_chat_completion_with_tools(_nearly_full(), tools = [_LOOKUP_TOOL], **fitted))
    assert [(_kept(p), len(p["messages"])) for p in model.sent] == [(True, 21), (False, 22)]
