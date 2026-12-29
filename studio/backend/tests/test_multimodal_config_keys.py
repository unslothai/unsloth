# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import local_model_resolver as resolver
from utils.hardware import hardware as hw


@pytest.fixture(autouse = True)
def _host_serves_non_gguf(monkeypatch):
    monkeypatch.setattr(resolver, "_host_has_a_non_gguf_backend", lambda: True)
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA, raising = False)


@pytest.fixture(autouse = True)
def _clean_resolver_index():
    resolver.invalidate_index()
    yield
    resolver.invalidate_index()


def _checkpoint(root, name: str, config: dict):
    path = root / name
    path.mkdir(parents = True)
    (path / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    (path / "model.safetensors").write_bytes(b"\0" * 32)
    (path / "tokenizer.json").write_text("{}", encoding = "utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding = "utf-8")
    return SimpleNamespace(id = str(path), path = str(path))


def _classifies(info, config: dict):
    return resolver._is_generative_chat_config(Path(info.path), config)


# A language-only MLX conversion with vision_config removed.
REPORTED_CONFIG = {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "text_config": {"hidden_size": 2048, "model_type": "qwen3_5_moe_text"},
    "image_token_id": 151655,
    "video_token_id": 151656,
    "vision_start_token_id": 151652,
    "vision_end_token_id": 151653,
}
CONTROL_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {"hidden_size": 5120, "model_type": "qwen3_5_text"},
    "vision_config": {"hidden_size": 1152, "model_type": "qwen3_5_vision"},
    "image_token_id": 151655,
    "video_token_id": 151656,
    "vision_start_token_id": 151652,
    "vision_end_token_id": 151653,
}


def test_the_reported_language_only_conversion_is_servable(tmp_path):
    """#10951: the API returned 404 model_not_found for this config."""
    info = _checkpoint(tmp_path, "Ornith-1.5-35B-A3B-MLX-4bit", REPORTED_CONFIG)

    assert _classifies(info, REPORTED_CONFIG) is True
    assert resolver.local_servable_model(info) == (False, ())


def test_the_control_from_the_same_report_stays_servable(tmp_path):
    info = _checkpoint(tmp_path, "Qwen3.8-27B-mlx-uniform-4bit", CONTROL_CONFIG)

    assert _classifies(info, CONTROL_CONFIG) is True
    assert resolver.local_servable_model(info) == (False, ())


@pytest.mark.parametrize(
    "marker",
    [
        "image_token_id",
        "video_token_id",
        "video_token_index",
        "vision_start_token_id",
        "vision_end_token_id",
    ],
)
def test_one_visual_token_id_is_enough_on_its_own(tmp_path, marker):
    """A conversion keeps whichever ids its template emits, so no id may be mandatory."""
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        marker: 151655,
    }
    info = _checkpoint(tmp_path, f"conversion-{marker}", config)

    assert resolver.local_servable_model(info) == (False, ())


@pytest.mark.parametrize(
    ("architecture", "model_type"),
    [
        ("T5ForConditionalGeneration", "t5"),
        ("BartForConditionalGeneration", "bart"),
    ],
)
def test_a_text_seq2seq_is_still_refused(tmp_path, architecture, model_type):
    config = {"architectures": [architecture], "model_type": model_type}
    info = _checkpoint(tmp_path, model_type, config)

    assert _classifies(info, config) is False
    assert resolver.local_servable_model(info) is None


@pytest.mark.parametrize(
    ("name", "config"),
    [
        (
            "clvp",
            {
                "architectures": ["ClvpModelForConditionalGeneration"],
                "model_type": "clvp",
                "text_config": {"hidden_size": 768, "model_type": "clvp_text_model"},
            },
        ),
        (
            "t5-with-text-config",
            {
                "architectures": ["T5ForConditionalGeneration"],
                "model_type": "t5",
                "text_config": {"hidden_size": 768, "model_type": "t5"},
            },
        ),
    ],
)
def test_a_nested_text_config_alone_is_not_proof_of_a_modality(tmp_path, name, config):
    info = _checkpoint(tmp_path, name, config)

    assert _classifies(info, config) is False
    assert resolver.local_servable_model(info) is None


@pytest.mark.parametrize(
    "partner",
    ["vision_config", "audio_config", "image_token_id", "video_token_id", "image_token_index"],
)
def test_a_text_config_counts_beside_a_modality_sibling(tmp_path, partner):
    value = {"hidden_size": 1} if partner.endswith("_config") else 151655
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {"hidden_size": 2048},
        partner: value,
    }
    info = _checkpoint(tmp_path, f"paired-{partner}", config)

    assert resolver.local_servable_model(info) == (False, ())


def test_text_config_is_not_recorded_as_a_modality_key():
    assert "text_config" not in resolver._VISUAL_TOKEN_ID_KEYS
    assert not resolver._config_declares_multimodality({"text_config": {"hidden_size": 1}})
    # Otherwise the word match would readmit text_config.
    assert "text" not in resolver._MODALITY_KEY_WORDS


def _safe_dir_name(text: str) -> str:
    """Windows rejects names like bad-marker-dict-{'id': 1}."""
    import re
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)[:60]


@pytest.mark.parametrize(
    "value",
    [None, False, True, -1, "151655", "", [], (), {}, {"id": 1}, [1, None], [1, "2"]],
    ids = [
        "null",
        "false",
        "true",
        "negative",
        "string",
        "empty-string",
        "empty-list",
        "empty-tuple",
        "empty-dict",
        "dict",
        "list-with-null",
        "list-with-string",
    ],
)
def test_a_visual_marker_that_is_not_a_token_id_does_not_admit_anything(tmp_path, value):
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": value,
    }
    info = _checkpoint(
        tmp_path, _safe_dir_name(f"bad-marker-{type(value).__name__}-{value!r}"), config
    )

    assert "image_token_id" in config, "the case is only interesting while the KEY is present"
    assert _classifies(info, config) is False
    assert resolver.local_servable_model(info) is None


@pytest.mark.parametrize(
    ("architecture", "model_type"),
    [("T5ForConditionalGeneration", "t5"), ("BartForConditionalGeneration", "bart")],
)
@pytest.mark.parametrize(
    "marker",
    [
        "image_token_id",
        "video_token_id",
        "video_token_index",
        "vision_start_token_id",
        "vision_end_token_id",
    ],
)
def test_a_seq2seq_carrying_a_null_visual_marker_is_still_refused(
    tmp_path, architecture, model_type, marker
):
    config = {
        "architectures": [architecture],
        "model_type": model_type,
        "text_config": {"hidden_size": 768, "model_type": model_type},
        marker: None,
    }
    info = _checkpoint(tmp_path, f"{model_type}-{marker}-null", config)

    assert _classifies(info, config) is False
    assert resolver.local_servable_model(info) is None


@pytest.mark.parametrize("value", [0, 1, 151655, [151655], [151655, 151656], (151655,)])
def test_a_real_visual_marker_still_admits_the_reported_conversion(tmp_path, value):
    """0 is a legal token id, and transformers 5 writes a list for multi-slot models."""
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": value,
    }
    info = _checkpoint(tmp_path, _safe_dir_name(f"good-marker-{value!r}"), config)

    assert _classifies(info, config) is True
    assert resolver.local_servable_model(info) == (False, ())


def test_a_visual_marker_does_not_get_an_audio_family_past_its_own_gate(tmp_path, monkeypatch):
    config = {
        "architectures": ["CsmForConditionalGeneration"],
        "model_type": "csm",
        "audio_token_id": 128002,
        "image_token_id": 151655,
    }
    info = _checkpoint(tmp_path, "csm-with-a-visual-marker", config)

    monkeypatch.setattr(resolver, "_host_serves_mlx", lambda: True)
    assert (
        _classifies(info, config) is False
    ), "a visual marker carried an audio family past the MLX refusal"
    assert resolver.local_servable_model(info) is None

    resolver.invalidate_index()
    monkeypatch.setattr(resolver, "_host_serves_mlx", lambda: False)
    assert _classifies(info, config) is True


@pytest.mark.parametrize(
    ("architecture", "model_type"),
    [
        ("HiggsAudioV2ForConditionalGeneration", "higgs_audio_v2"),
        ("VibeVoiceAsrForConditionalGeneration", "vibevoice_asr"),
    ],
)
def test_an_audio_token_id_does_not_admit_a_family_off_the_audio_allowlist(
    tmp_path, architecture, model_type
):
    """transformers 5.17 gives these TTS/ASR models audio_token_id and no audio_config."""
    config = {
        "architectures": [architecture],
        "model_type": model_type,
        "text_config": {"hidden_size": 1},
        "audio_token_id": 128003,
    }
    info = _checkpoint(tmp_path, model_type, config)

    assert resolver.local_servable_model(info) is None


def test_csm_keeps_its_host_dependent_audio_verdict(tmp_path, monkeypatch):
    config = {
        "architectures": ["CsmForConditionalGeneration"],
        "model_type": "csm",
        "audio_token_id": 128002,
    }
    info = _checkpoint(tmp_path, "csm-1b", config)

    monkeypatch.setattr(resolver, "_host_serves_mlx", lambda: False)
    assert resolver.local_servable_model(info) == (False, ())

    resolver.invalidate_index()
    monkeypatch.setattr(resolver, "_host_serves_mlx", lambda: True)
    assert _classifies(info, config) is False
