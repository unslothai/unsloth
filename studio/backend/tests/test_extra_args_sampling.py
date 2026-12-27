# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sampling flags in a model's Extra Arguments are its default for API requests."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from routes import inference as inference_routes
from utils.inference import inference_config as ic
from utils.inference.inference_config import (
    SAMPLING_FIELD_NAMES,
    resolve_effective_sampling,
    sampling_from_extra_args,
)

MODEL = "unsloth/Qwen3-0.6B-GGUF"
ARGS = ["--ctx-size", "8192", "--temp", "0.3", "--top-k", "5", "--frequency-penalty", "0.4"]


@pytest.fixture(autouse = True)
def _isolate(monkeypatch):
    for field in SAMPLING_FIELD_NAMES:
        monkeypatch.delenv(ic._SAMPLING_FIELDS[field][0], raising = False)
    monkeypatch.setattr(ic, "load_inference_config", lambda mid: {"temperature": 0.6, "top_k": 20})
    monkeypatch.setattr(ic, "_saved_sampling", lambda mid: {})
    ic._recommended_sampling.cache_clear()
    yield
    ic._recommended_sampling.cache_clear()


@pytest.mark.parametrize(
    "args, expected",
    [
        (["--temp", "0.3", "--top_k", "5"], {"temperature": 0.3, "top_k": 5}),
        (
            ["--temperature=0.9", "--temp=0.3", "--repeat-penalty", "1.1"],
            {"temperature": 0.3, "repetition_penalty": 1.1},
        ),
        (["--top-k", "-1", "--presence-penalty", "-0.5"], {"top_k": -1, "presence_penalty": -0.5}),
        (["--temp", "--top-k", "5"], {"top_k": 5}),
        (["--temp", "hot", "--top-k", "5.5", "--min-p", "nan"], {}),
        (
            ["--repeat-penalty", "0.5", "--top-k", "200", "--presence-penalty", "-3"],
            {"repetition_penalty": 0.5, "top_k": 200, "presence_penalty": -3.0},
        ),
        (None, {}),
    ],
)
def test_parse(args, expected):
    assert sampling_from_extra_args(args) == expected


@pytest.mark.parametrize(
    "saved, sent, env, expected",
    [
        ({}, None, None, (0.3, 5)),
        ({"temperature": 0.45}, None, None, (0.45, 5)),
        ({"temperature": 0.45}, 0.9, None, (0.9, 5)),
        ({}, 0.9, "40", (0.9, 40)),
    ],
)
def test_precedence(monkeypatch, saved, sent, env, expected):
    monkeypatch.setattr(ic, "_saved_sampling", lambda mid: saved)
    if env:
        monkeypatch.setenv("UNSLOTH_SAMPLING_TOP_K", env)
    explicit = {**{f: None for f in SAMPLING_FIELD_NAMES}, "temperature": sent}
    eff = resolve_effective_sampling(MODEL, explicit, extra_sampling = sampling_from_extra_args(ARGS))
    assert (eff["temperature"], eff["top_k"]) == expected


class _Loaded:
    is_loaded = True
    model_identifier = MODEL
    extra_args = ARGS


@pytest.mark.parametrize(
    "model, sent, use_extra_args, expected",
    [
        (MODEL, {}, True, (0.3, 5, 0.4)),
        (MODEL, {"temperature": 0.9, "frequency_penalty": 0.0}, True, (0.9, 5, 0.0)),
        (MODEL, {}, False, (0.6, 20, 0.0)),
        ("unsloth/gemma-3-270m-it-GGUF", {}, True, (0.6, 20, 0.0)),
    ],
)
def test_chat_completions_fill(monkeypatch, model, sent, use_extra_args, expected):
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: _Loaded())
    payload = inference_routes.ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}], **sent
    )
    inference_routes._fill_recommended_sampling_openai(
        payload, model, use_extra_args = use_extra_args
    )
    assert (payload.temperature, payload.top_k, payload.frequency_penalty) == expected


@pytest.mark.parametrize("args, expected", [(ARGS, (0.3, 5, 0.4)), ([], (0.6, 20, 0.0))])
def test_anthropic_messages_fill(monkeypatch, args, expected):
    import asyncio
    from types import SimpleNamespace

    from models.inference import AnthropicMessagesRequest

    captured = {}

    def _generate(**kwargs):
        captured.update(kwargs)
        yield "done"

    backend = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        supports_tools = False,
        supports_tool_passthrough = False,
        supports_reasoning = False,
        reasoning_always_on = False,
        reasoning_default = False,
        _is_audio = False,
        model_identifier = MODEL,
        extra_args = args,
        context_length = 4096,
        count_chat_tokens = lambda *a, **k: 2,
        generate_chat_completion = _generate,
    )

    class _Request:
        state = SimpleNamespace()
        url = SimpleNamespace(path = "/v1/messages")
        method = "POST"

        async def is_disconnected(self):
            return False

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    payload = AnthropicMessagesRequest(max_tokens = 16, messages = [{"role": "user", "content": "hi"}])
    response = asyncio.run(
        inference_routes.anthropic_messages(payload, request = _Request(), current_subject = "t")
    )
    assert response.status_code == 200
    assert (captured["temperature"], captured["top_k"], captured["frequency_penalty"]) == expected


def test_sampling_defaults_omit_launch_values_the_request_schema_rejects(monkeypatch):
    # Copying the API example must not 400: --top-k 200 stays out of it, --temp 0.3 stays in.
    monkeypatch.setattr(
        ic,
        "resolve_effective_sampling",
        lambda *a, **k: {"temperature": 0.3, "top_k": 200, "repetition_penalty": 0.5},
    )
    assert inference_routes._sampling_defaults_for("some/model") == {"temperature": 0.3}
