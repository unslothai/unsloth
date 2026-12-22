# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``capabilities`` on ``GET /v1/models`` rows, for loaded models and GGUFs still on disk."""

from types import SimpleNamespace

import pytest
from gguf import GGUFWriter

import routes.inference as inf
from hub.schemas.inventory import LocalModelInfo
from studio.backend.tests.test_openai_catalog import (  # noqa: F401 - the fixture is autouse
    _FakeLlama,
    _listed,
    _no_host_default_hf_cache,
    _retrieve,
)

_TOOLS = "{% for t in tools %}{{ t | tojson }}{% endfor %}"
_EFFORTS = (
    "{% if enable_thinking and reasoning_effort == 'low' %}a"
    "{% elif reasoning_effort == 'high' %}b{% endif %}"
)


def _gguf(
    path,
    template = None,
    **bools,
):
    writer = GGUFWriter(str(path), "clip" if bools else "llama")
    if template:
        writer.add_chat_template(template)
    for key, value in bools.items():
        writer.add_bool(f"clip.{key}", value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()


@pytest.fixture
def catalog(monkeypatch, tmp_path):
    """List one on-disk repo, with nothing loaded."""
    snapshot = tmp_path / "models--org--Chat-GGUF" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)

    async def models():
        repo = str(snapshot.parents[1])
        return [
            LocalModelInfo(
                id = repo,
                path = repo,
                model_id = "org/Chat-GGUF",
                display_name = "Chat",
                source = "hf_cache",
            )
        ]

    monkeypatch.setattr(inf, "_cached_local_catalog", models)
    monkeypatch.setattr(inf, "_openai_model_objects", lambda: [])
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama(loaded = False))
    return snapshot


def _row(model_id = "org/Chat-GGUF"):
    return next(m for m in _listed() if m["id"] == model_id)


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (None, {"tools": False, "reasoning": False}),
        (_TOOLS, {"tools": True, "reasoning": False}),
        (
            "{% if enable_thinking %}<think>{% endif %}",
            {
                "tools": False,
                "reasoning": True,
                "reasoning_style": "enable_thinking",
                "reasoning_always_on": False,
            },
        ),
        (
            _TOOLS + _EFFORTS,
            {
                "tools": True,
                "reasoning": True,
                "reasoning_style": "enable_thinking_effort",
                "reasoning_always_on": False,
                "reasoning_effort_levels": ["low", "high"],
            },
        ),
        (
            "Reasoning: {{ reasoning_effort }}",
            {
                "tools": False,
                "reasoning": True,
                "reasoning_style": "reasoning_effort",
                "reasoning_always_on": False,
                "reasoning_effort_levels": ["low", "medium", "high"],
            },
        ),
    ],
)
def test_an_unloaded_gguf_reports_what_its_template_supports(catalog, template, expected):
    _gguf(catalog / "Chat-Q4_K_M.gguf", template)
    assert _row()["capabilities"] == {"vision": False, **expected}
    assert _retrieve("org/Chat-GGUF")["capabilities"] == {"vision": False, **expected}


@pytest.mark.parametrize(
    ("projector", "vision"),
    [({"has_vision_encoder": True}, True), ({"has_audio_encoder": True}, False)],
)
def test_vision_needs_a_projector_that_takes_images(catalog, projector, vision):
    _gguf(catalog / "Chat-Q4_K_M.gguf")
    _gguf(catalog / "mmproj-F16.gguf", **projector)
    assert _row()["capabilities"]["vision"] is vision


def test_quant_pins_carry_the_capabilities(catalog, monkeypatch):
    for quant in ("Q4_K_M", "Q8_0"):
        _gguf(catalog / f"Chat-{quant}.gguf", _TOOLS)
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_gguf_pinned_variant",
        lambda model, **_kwargs: model.rpartition(":")[2],
    )
    pinned = _retrieve("org/Chat-GGUF:Q8_0")
    assert pinned["quant"] == "Q8_0" and pinned["capabilities"]["tools"] is True


def test_an_unreadable_gguf_is_listed_without_capabilities(catalog, monkeypatch):
    _gguf(catalog / "Chat-Q4_K_M.gguf", _TOOLS)

    def fail(*_args, **_kwargs):
        raise OSError("gone")

    monkeypatch.setattr("core.inference.model_capabilities.unloaded_gguf_capabilities", fail)
    assert "capabilities" not in _row()


def _loaded_llama(**fields):
    llama = _FakeLlama()
    for name, value in fields.items():
        setattr(llama, name, value)
    return llama


def test_a_loaded_gguf_reports_the_running_server(monkeypatch):
    llama = _loaded_llama(
        is_vision = True,
        supports_tools = True,
        supports_reasoning = True,
        reasoning_style = "enable_thinking_effort",
        reasoning_always_on = False,
        reasoning_effort_levels = ["low", "high"],
        reasoning_effort_default = "high",
    )
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: llama)
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: None)
    (entry,) = inf._slot_model_objects()
    assert entry["capabilities"] == {
        "vision": True,
        "tools": True,
        "reasoning": True,
        "reasoning_style": "enable_thinking_effort",
        "reasoning_always_on": False,
        "reasoning_effort_levels": ["low", "high"],
        "reasoning_effort_default": "high",
    }


def test_a_loaded_speech_model_has_no_chat_capabilities(monkeypatch):
    llama = _loaded_llama(_is_audio = True, _audio_type = "snac")
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: llama)
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: None)
    (entry,) = inf._slot_model_objects()
    assert entry["task"] == "text-to-speech" and "capabilities" not in entry


def test_a_loaded_transformers_model_reports_its_capabilities(monkeypatch):
    template = _TOOLS + "<tool_call>{% if enable_thinking %}<think>{% endif %}"
    info = {"is_vision": True, "chat_template_info": {"template": template}}
    backend = SimpleNamespace(active_model_name = "org/Chat", models = {"org/Chat": info})
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama(loaded = False))
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: backend)
    (entry,) = inf._slot_model_objects()
    assert entry["capabilities"] == {
        "vision": True,
        "tools": True,
        "reasoning": True,
        "reasoning_style": "enable_thinking",
        "reasoning_always_on": False,
    }
