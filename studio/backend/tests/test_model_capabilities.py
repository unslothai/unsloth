# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``capabilities`` on ``GET /v1/models`` rows, for loaded models and GGUFs still on disk."""

import asyncio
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
    kind = None,
    **bools,
):
    writer = GGUFWriter(str(path), "clip" if bools else "llama")
    if kind:
        writer.add_type(kind)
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

    repo = str(snapshot.parents[1])
    info = LocalModelInfo(
        id = repo,
        path = repo,
        model_id = "org/Chat-GGUF",
        display_name = "Chat",
        source = "hf_cache",
    )

    async def models():
        return [info]

    monkeypatch.setattr(inf, "_CATALOG_CACHE", {"at": 0.0, "models": [info]})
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


@pytest.fixture
def pins(catalog, monkeypatch):
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_gguf_pinned_variant",
        lambda model, **_kwargs: model.rpartition(":")[2],
    )
    return catalog


def test_each_quant_pin_reports_its_own_file(pins):
    _gguf(pins / "Chat-Q4_K_M.gguf")
    _gguf(pins / "Chat-Q8_0.gguf", _TOOLS)
    for row in (_row, _retrieve):
        assert row("org/Chat-GGUF:Q4_K_M")["capabilities"]["tools"] is False
        assert row("org/Chat-GGUF:Q8_0")["capabilities"]["tools"] is True


def test_a_pin_ignores_how_another_quant_was_loaded(pins, monkeypatch):
    for quant in ("Q4_K_M", "Q8_0"):
        _gguf(pins / f"Chat-{quant}.gguf", _TOOLS)
    without_tools = {"vision": False, "tools": False, "reasoning": False}
    loaded = {
        "id": "org/Chat-GGUF",
        "object": "model",
        "quant": "Q4_K_M",
        "capabilities": without_tools,
    }
    monkeypatch.setattr(inf, "_openai_model_objects", lambda: [loaded])
    assert _row("org/Chat-GGUF:Q4_K_M")["capabilities"] == without_tools
    assert _row("org/Chat-GGUF:Q8_0")["capabilities"]["tools"] is True


@pytest.mark.parametrize("cloud_only", ["mmproj-F16.gguf", "vision.gguf", "Chat-Q8_0.gguf"])
def test_files_only_in_the_cloud_are_never_opened(pins, monkeypatch, cloud_only):
    from utils.models import gguf_metadata
    from utils.paths import path_utils

    for quant in ("Q4_K_M", "Q8_0"):
        _gguf(pins / f"Chat-{quant}.gguf", _TOOLS)
    projector = "mmproj-F16.gguf" if cloud_only.startswith("Chat") else cloud_only
    _gguf(pins / projector, has_vision_encoder = True)
    available = path_utils.file_contents_available_locally
    monkeypatch.setattr(
        path_utils,
        "file_contents_available_locally",
        lambda path, *args: not str(path).endswith(cloud_only) and available(path, *args),
    )
    opened = []
    for name in ("read_gguf_general_metadata", "_read_gguf_string", "_read_gguf_bool"):
        real = getattr(gguf_metadata, name)

        def spy(
            path,
            *args,
            _real = real,
        ):
            opened.append(str(path))
            return _real(path, *args)

        monkeypatch.setattr(gguf_metadata, name, spy)
        monkeypatch.setattr(f"utils.models.model_config.{name}", spy, raising = False)
    info = asyncio.run(inf._cached_local_catalog())[0]
    from core.inference.local_model_resolver import _local_gguf_entry, _scan_chat_capabilities

    entry = _local_gguf_entry(info.id, info)
    opened.clear()
    found = _scan_chat_capabilities(info, entry)
    assert opened and not [path for path in opened if path.endswith(cloud_only)]
    if cloud_only == projector:
        assert found == {}  # Whether it takes images is unknown, so nothing is claimed.
    else:
        assert found == {"Q4_K_M": {"vision": True, "tools": True, "reasoning": False}}


def test_a_cloud_projector_beside_a_local_one_leaves_vision_unknown(catalog, monkeypatch):
    from utils.paths import path_utils

    _gguf(catalog / "Chat-Q4_K_M.gguf", _TOOLS)
    _gguf(catalog / "mmproj-audio.gguf", has_audio_encoder = True)
    assert _row()["capabilities"]["vision"] is False
    _gguf(catalog / "mmproj-F16.gguf", has_vision_encoder = True)
    monkeypatch.setattr(
        path_utils,
        "file_contents_available_locally",
        lambda path, *_args: not str(path).endswith("mmproj-F16.gguf"),
    )
    monkeypatch.setitem(inf._SERVABLE_SCAN_CACHE, "entry", None)
    assert "capabilities" not in _row()


def test_a_lora_is_listed_without_capabilities(catalog):
    _gguf(catalog / "Chat-Q4_K_M.gguf", kind = "adapter")
    assert "capabilities" not in _row()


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


def test_a_row_naming_the_loaded_weights_otherwise_reports_the_running_server(pins, monkeypatch):
    for quant in ("Q4_K_M", "Q8_0"):
        _gguf(pins / f"Chat-{quant}.gguf", _TOOLS)
    path = str(pins / "Chat-Q8_0.gguf")
    llama = _loaded_llama(
        model_identifier = path,
        gguf_path = path,
        hf_variant = "Q8_0",
        supports_tools = False,
        is_vision = True,
    )
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: llama)
    running = {"vision": True, "tools": False, "reasoning": False}
    row = _row()
    assert row["loaded"] is True and row["quant"] == "Q8_0"
    assert row["capabilities"] == _row("org/Chat-GGUF:Q8_0")["capabilities"] == running
    assert _row("org/Chat-GGUF:Q4_K_M")["capabilities"]["tools"] is True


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


def test_a_separate_tool_use_template_counts_for_tools_only(monkeypatch):
    templates = {
        "default": "{% if enable_thinking %}<think>{% endif %}",
        "tool_use": _TOOLS + "<tool_call>",
    }
    info = {"chat_template_info": {"template": templates}}
    backend = SimpleNamespace(active_model_name = "org/Chat", models = {"org/Chat": info})
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama(loaded = False))
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: backend)
    (entry,) = inf._slot_model_objects()
    assert entry["capabilities"]["tools"] is True and entry["capabilities"]["reasoning"] is True
