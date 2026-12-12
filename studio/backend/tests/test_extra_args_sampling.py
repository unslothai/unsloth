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
        (["--temp", "hot", "--top-p", "1.5", "--top-k", "5.5", "--presence-penalty", "-3"], {}),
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
