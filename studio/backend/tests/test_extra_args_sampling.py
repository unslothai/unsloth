# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sampling flags in a model's Extra Arguments are its default for API requests: below an operator
pin, the request's own value and saved sampling, above the model's recommendation."""

import asyncio
import os
import sys

import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from routes import inference as inference_routes
from utils.inference import inference_config as ic
from utils.inference.inference_config import (
    SAMPLING_FIELD_NAMES,
    resolve_effective_sampling,
    sampling_from_extra_args,
)

MODEL = "unsloth/Qwen3-0.6B-GGUF"
ARGS = ["--ctx-size", "8192", "--temp", "0.3", "--top-k", "5"]


@pytest.fixture(autouse = True)
def _isolate(monkeypatch):
    for field in SAMPLING_FIELD_NAMES:
        monkeypatch.delenv(ic._SAMPLING_FIELDS[field][0], raising = False)
    monkeypatch.setattr(
        ic, "load_inference_config", lambda mid: {"temperature": 0.6, "top_k": 20, "top_p": 0.95}
    )
    monkeypatch.setattr(ic, "_saved_sampling", lambda mid: {})
    ic._recommended_sampling.cache_clear()
    yield
    ic._recommended_sampling.cache_clear()


def _omitted():
    return {f: None for f in SAMPLING_FIELD_NAMES}


def test_both_spellings_and_last_wins():
    assert sampling_from_extra_args(
        [
            "--temperature=0.9",
            "--temp",
            "0.3",
            "--top_k",
            "5",
            "--top-p=0.8",
            "--min-p",
            "0.05",
            "--repeat-penalty",
            "1.1",
            "--presence-penalty=0.5",
            "--ctx-size",
            "4096",
        ]
    ) == {
        "temperature": 0.3,
        "top_k": 5,
        "top_p": 0.8,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.5,
    }


def test_negative_values_are_values():
    assert sampling_from_extra_args(["--top-k", "-1"]) == {"top_k": -1}
    # A chat request takes presence penalties down to -2, so the flag's may be negative too.
    assert sampling_from_extra_args(["--presence-penalty", "-0.5"]) == {"presence_penalty": -0.5}
    assert sampling_from_extra_args(["--presence-penalty", "-3"]) == {}
    assert sampling_from_extra_args(["--presence-penalty", "inf"]) == {}


def test_bad_values_are_skipped():
    assert sampling_from_extra_args(None) == {}
    assert sampling_from_extra_args(["--temp"]) == {}
    assert sampling_from_extra_args(["--temp="]) == {}
    assert sampling_from_extra_args(["--temp", "hot"]) == {}
    assert sampling_from_extra_args(["--temp", "nan", "--top-p", "1.5"]) == {}
    assert sampling_from_extra_args(["--top-k", "5.5"]) == {}
    # A flag with no value does not swallow the next flag.
    assert sampling_from_extra_args(["--temp", "--top-k", "5"]) == {"top_k": 5}
    # An earlier good value survives a later bad one.
    assert sampling_from_extra_args(["--temp", "0.3", "--temp", "x"]) == {"temperature": 0.3}


def test_extra_args_beat_the_recommendation():
    eff = resolve_effective_sampling(MODEL, _omitted(), extra_args = ARGS)
    assert (eff["temperature"], eff["top_k"], eff["top_p"]) == (0.3, 5, 0.95)


def test_saved_sampling_beats_extra_args(monkeypatch):
    monkeypatch.setattr(ic, "_saved_sampling", lambda mid: {"temperature": 0.45})
    eff = resolve_effective_sampling(MODEL, _omitted(), extra_args = ARGS)
    assert (eff["temperature"], eff["top_k"]) == (0.45, 5)


def test_request_and_pin_beat_extra_args(monkeypatch):
    eff = resolve_effective_sampling(MODEL, {**_omitted(), "temperature": 0.9}, extra_args = ARGS)
    assert (eff["temperature"], eff["top_k"]) == (0.9, 5)
    monkeypatch.setenv("UNSLOTH_SAMPLING_TOP_K", "40")
    eff = resolve_effective_sampling(MODEL, {**_omitted(), "temperature": 0.9}, extra_args = ARGS)
    assert (eff["temperature"], eff["top_k"]) == (0.9, 40)


def test_extra_args_beat_the_qwen3_thinking_recommendation():
    eff = resolve_effective_sampling(MODEL, _omitted(), thinking = False, extra_args = ARGS)
    assert (eff["temperature"], eff["top_k"]) == (0.3, 5)


class _Loaded:
    is_loaded = True
    model_identifier = MODEL
    hf_variant = "Q4_K_M"
    supports_reasoning = False
    extra_args = ARGS


@pytest.fixture
def loaded(monkeypatch):
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: _Loaded())


def test_chat_completions_fill_uses_extra_args(loaded):
    payload = inference_routes.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}])
    inference_routes._fill_recommended_sampling_openai(payload, MODEL)
    assert (payload.temperature, payload.top_k) == (0.3, 5)

    sent = inference_routes.ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}], temperature = 0.9
    )
    inference_routes._fill_recommended_sampling_openai(sent, MODEL)
    assert (sent.temperature, sent.top_k) == (0.9, 5)


def test_completions_fill_uses_extra_args(loaded):
    body = {"prompt": "hi"}
    inference_routes._fill_recommended_sampling_completions(body, MODEL)
    assert (body["temperature"], body["top_k"]) == (0.3, 5)

    sent = {"prompt": "hi", "temperature": 0.9}
    inference_routes._fill_recommended_sampling_completions(sent, MODEL)
    assert (sent["temperature"], sent["top_k"]) == (0.9, 5)


def test_another_model_or_an_external_provider_ignores_them(loaded):
    other = inference_routes.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}])
    inference_routes._fill_recommended_sampling_openai(other, "unsloth/gemma-3-270m-it-GGUF")
    assert other.temperature != 0.3

    upstream = inference_routes.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}])
    inference_routes._fill_recommended_sampling_openai(upstream, MODEL, use_extra_args = False)
    assert (upstream.temperature, upstream.top_k) == (0.6, 20)


def test_sampling_defaults_route_shows_them(loaded, monkeypatch):
    monkeypatch.setattr(inference_routes, "_monitor_active_model", lambda: MODEL)
    got = asyncio.run(inference_routes.get_sampling_defaults(model = MODEL, current_subject = "owner"))
    assert (got["temperature"], got["top_k"]) == (0.3, 5)
    assert set(got) == set(SAMPLING_FIELD_NAMES)


def test_a_hidden_resident_does_not_leak_its_extra_args(loaded, monkeypatch):
    monkeypatch.setattr(inference_routes, "_monitor_active_model", lambda: MODEL)
    monkeypatch.setattr(
        inference_routes.account_access, "resident_hidden", lambda modality, reference = None: True
    )
    got = asyncio.run(
        inference_routes.get_sampling_defaults(model = MODEL, current_subject = "managed")
    )
    assert (got["temperature"], got["top_k"]) == (0.6, 20)


def test_frequency_penalty_is_a_chat_default(loaded, monkeypatch):
    monkeypatch.setattr(_Loaded, "extra_args", ARGS + ["--frequency-penalty", "0.4"])
    eff = resolve_effective_sampling(MODEL, _omitted(), extra_args = _Loaded.extra_args)
    assert "frequency_penalty" not in eff

    payload = inference_routes.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}])
    inference_routes._fill_recommended_sampling_openai(payload, MODEL)
    assert payload.frequency_penalty == 0.4

    sent = inference_routes.ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}], frequency_penalty = 0.0
    )
    inference_routes._fill_recommended_sampling_openai(sent, MODEL)
    assert sent.frequency_penalty == 0.0

    upstream = inference_routes.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}])
    inference_routes._fill_recommended_sampling_openai(upstream, MODEL, use_extra_args = False)
    assert upstream.frequency_penalty == 0.0
    assert sampling_from_extra_args(["--frequency-penalty", "-2.5"]) == {}
