# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native renderer capabilities survive MLX capture, the real worker reply, and status."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Literal

import pytest


MODEL_ID = "custom/renamed-checkpoint"
PLAIN_TEMPLATE = "{% for message in messages %}{{ message.content }}{% endfor %}"
NATIVE_REASONING = {
    "supports_reasoning": True,
    "reasoning_style": "enable_thinking_effort",
    "reasoning_always_on": False,
    "reasoning_effort_levels": ["low", "high", "xhigh"],
    "supports_preserve_thinking": True,
    "preserve_thinking_default": True,
    "reasoning_effort_default": "high",
}
NATIVE_TOOLS = {"supports_tools": True, "replays_reasoning_content": True}


class Qwen4Tokenizer:
    """Only the documented native method contract; no model code or weights are loaded."""

    chat_template = None

    def apply_chat_template(
        self,
        conversation,
        tools = None,
        add_generation_prompt = True,
        tokenize = False,
        enable_thinking: bool | None = None,
        reasoning_effort: Literal["xhigh", "high", "low", "off"] | None = None,
        preserve_thinking: bool | None = True,
        **kwargs,
    ):
        raise AssertionError("Capability capture must not invoke the renderer")


Qwen4Tokenizer.__module__ = "transformers_modules.vendor.checkpoint.revision.tokenization_qwen4"
Qwen4Tokenizer.apply_chat_template.__module__ = Qwen4Tokenizer.__module__


def _backend(tokenizer = None, processor = None):
    from core.inference.mlx_inference import MLXInferenceBackend

    backend = MLXInferenceBackend.__new__(MLXInferenceBackend)
    backend.active_model_name = MODEL_ID
    backend._is_vlm = False
    backend.models = {
        MODEL_ID: {
            "tokenizer": Qwen4Tokenizer() if tokenizer is None else tokenizer,
            "processor": processor,
            "is_vision": False,
            "trust_remote_code": True,
        }
    }
    return backend


def _loaded_info(monkeypatch):
    from studio.backend.tests.test_pr7699_worker_audio_mirror import _drive_handle_load, _mc

    backend = _backend()
    backend._populate_chat_template_info(MODEL_ID)
    config = _mc(None, is_audio = False, has_audio_input = False)
    config.identifier = MODEL_ID
    return _drive_handle_load(monkeypatch, config, backend.models[MODEL_ID])


def _route_backend(model_info):
    return SimpleNamespace(
        active_model_name = MODEL_ID,
        models = {MODEL_ID: model_info},
        loading_models = set(),
    )


def test_native_reasoning_capture_does_not_invent_a_jinja_template():
    backend = _backend()
    backend._populate_chat_template_info(MODEL_ID)

    info = backend.models[MODEL_ID]["chat_template_info"]
    assert info.get("native_reasoning_flags") == NATIVE_REASONING
    assert info.get("native_tool_capabilities") == NATIVE_TOOLS
    assert info["template"] is None
    assert info["has_template"] is False
    assert "supports_tools" not in info["native_reasoning_flags"]
    assert json.loads(json.dumps(info)) == info


def test_native_reasoning_participates_in_automatic_window_budgeting():
    from core.inference.mlx_inference import _template_reasons

    assert _template_reasons(Qwen4Tokenizer(), None) is True
    assert _template_reasons(SimpleNamespace(chat_template = None), None) is False

    ordinary = Qwen4Tokenizer()
    ordinary.chat_template = PLAIN_TEMPLATE
    assert _template_reasons(ordinary, None) is False


def test_native_reasoning_survives_the_real_worker_load_reply(monkeypatch):
    model_info = _loaded_info(monkeypatch)

    assert model_info["is_mlx"] is True
    info = model_info["chat_template_info"]
    assert info.get("native_reasoning_flags") == NATIVE_REASONING
    assert info.get("native_tool_capabilities") == NATIVE_TOOLS
    assert info["template"] is None
    assert json.loads(json.dumps(info)) == info


def test_native_worker_metadata_reaches_the_route_classifier(monkeypatch):
    from routes.inference import _sf_rendered_features

    model_info = _loaded_info(monkeypatch)
    flags, template = _sf_rendered_features(_route_backend(model_info), model_info)

    assert flags == {**NATIVE_REASONING, "supports_tools": True}
    assert template is None


def test_native_worker_metadata_reaches_inference_status(monkeypatch):
    from routes import inference

    model_info = _loaded_info(monkeypatch)
    model_info["requires_trust_remote_code"] = True
    backend = _route_backend(model_info)
    monkeypatch.setattr(
        inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(inference, "_probe_llama_cpp_status", lambda _backend: (False, {}))
    monkeypatch.setattr(inference, "load_inference_config", lambda _model: None)
    monkeypatch.setattr(inference, "_running_load_attempt", None)
    monkeypatch.setattr(inference, "_pending_load_attempts", {})

    response = asyncio.run(inference.get_status(current_subject = "test"))

    assert response.is_mlx is True
    for name, expected in NATIVE_REASONING.items():
        assert getattr(response, name) == expected, name
    assert response.supports_tools is True
    assert response.chat_template is None


@pytest.mark.parametrize(
    "template, reasoning_fallback",
    [
        (PLAIN_TEMPLATE, True),
        (PLAIN_TEMPLATE, False),
        ("", True),
        ("{% if enable_thinking %}<think>{% endif %}", True),
    ],
)
def test_native_metadata_does_not_widen_an_explicit_template(template, reasoning_fallback):
    from core.inference.llama_cpp import detect_reasoning_flags
    from routes.inference import _detect_safetensors_features

    backend = _route_backend(
        {
            "is_mlx": True,
            "chat_template_info": {
                "template": None,
                "native_reasoning_flags": NATIVE_REASONING,
                "native_tool_capabilities": NATIVE_TOOLS,
            },
        }
    )
    flags = _detect_safetensors_features(backend, template, reasoning_fallback = reasoning_fallback)

    assert flags == detect_reasoning_flags(template, model_identifier = MODEL_ID)


def test_native_tools_do_not_depend_on_reasoning_fallback(monkeypatch):
    from core.inference.llama_cpp import detect_reasoning_flags
    from routes.inference import _detect_safetensors_features

    model_info = _loaded_info(monkeypatch)
    flags = _detect_safetensors_features(_route_backend(model_info), None, reasoning_fallback = False)

    assert flags == {
        **detect_reasoning_flags(None, model_identifier = MODEL_ID),
        "supports_tools": True,
    }


def test_reasoning_metadata_alone_does_not_advertise_tools():
    from routes.inference import _detect_safetensors_features

    backend = _route_backend(
        {
            "is_mlx": True,
            "chat_template_info": {
                "template": None,
                # Only the dedicated tool capability is authoritative for tools.
                "native_reasoning_flags": {**NATIVE_REASONING, "supports_tools": True},
            },
        }
    )

    flags = _detect_safetensors_features(backend, None)

    assert flags == {**NATIVE_REASONING, "supports_tools": False}


@pytest.mark.parametrize("rejected", [False, True], ids = ["applied", "rejected"])
def test_native_tools_follow_the_rendered_override(monkeypatch, rejected):
    from core.inference.llama_cpp import detect_reasoning_flags
    from routes.inference import _sf_rendered_features

    model_info = _loaded_info(monkeypatch)
    model_info["chat_template_override_requested"] = PLAIN_TEMPLATE
    model_info["chat_template_override_reason"] = "no replaceable template" if rejected else None

    flags, template = _sf_rendered_features(_route_backend(model_info), model_info)

    if rejected:
        assert flags == {**NATIVE_REASONING, "supports_tools": True}
        assert template is None
    else:
        assert flags == detect_reasoning_flags(PLAIN_TEMPLATE, model_identifier = MODEL_ID)
        assert template == PLAIN_TEMPLATE


def test_capture_profiles_the_selected_processor_not_its_native_tokenizer():
    processor = SimpleNamespace(
        tokenizer = Qwen4Tokenizer(),
        chat_template = PLAIN_TEMPLATE,
        apply_chat_template = lambda *_args, **_kwargs: "plain prompt",
    )
    backend = _backend(tokenizer = processor.tokenizer, processor = processor)
    backend._populate_chat_template_info(MODEL_ID, PLAIN_TEMPLATE)

    info = backend.models[MODEL_ID]["chat_template_info"]
    assert not info.get("native_reasoning_flags")
    assert not info.get("native_tool_capabilities")
    assert info["template"] == PLAIN_TEMPLATE


@pytest.mark.parametrize("known_class", [False, True], ids = ["unknown_native", "ordinary_jinja"])
def test_capture_does_not_advertise_reasoning_for_unverified_renderers(known_class):
    tokenizer = Qwen4Tokenizer() if known_class else SimpleNamespace(chat_template = None)
    if known_class:
        tokenizer.chat_template = PLAIN_TEMPLATE
    backend = _backend(tokenizer = tokenizer)
    backend._populate_chat_template_info(MODEL_ID)

    info = backend.models[MODEL_ID]["chat_template_info"]
    assert not info.get("native_reasoning_flags")
    assert not info.get("native_tool_capabilities")


def test_capture_does_not_inherit_tools_through_a_callable_override():
    tokenizer = Qwen4Tokenizer()
    tokenizer._chat_template = lambda *_args, **_kwargs: "custom renderer"
    backend = _backend(tokenizer = tokenizer)
    backend._populate_chat_template_info(MODEL_ID)

    info = backend.models[MODEL_ID]["chat_template_info"]
    assert not info.get("native_reasoning_flags")
    assert not info.get("native_tool_capabilities")
