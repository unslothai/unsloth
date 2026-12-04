# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


EXPECTED = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
}

QWEN4_IDS = [
    "org/qwen4-test",
    "org/qwen4-test-gguf",
    "org/qwen4_moe-test",
    "org/qwen4-test-gguf:variant",
    "/home/u/.cache/huggingface/hub/models--org--qwen4-test-gguf/snapshots/deadbeef",
    "/data/models/qwen4-test-gguf/qwen4-test.gguf",
    "qwen4",
]

PRESERVE_TEMPLATE = (
    "{%- for message in messages %}{{- message.content }}{%- endfor %}\n"
    "{%- if enable_thinking is defined and enable_thinking %}{{- '<think>' }}{%- endif %}\n"
    "{%- if preserve_thinking %}{{- 'keep' }}{%- endif %}"
)


def _resolve(model_id):
    from utils.inference.inference_config import load_inference_config
    return load_inference_config(model_id)


@pytest.mark.parametrize("model_id", QWEN4_IDS)
def test_every_id_shape_resolves_to_recommended_sampling(model_id):
    config = _resolve(model_id)
    # repetition_penalty is manual-only, so only the JSON carries it.
    for key, want in EXPECTED.items():
        if key == "repetition_penalty":
            continue
        assert config[key] == want, f"{model_id}: {key} was {config[key]}, expected {want}"


def test_family_entry_is_registered_in_patterns():
    path = _backend_root / "assets" / "configs" / "inference_defaults.json"
    data = json.loads(path.read_text(encoding = "utf-8"))
    assert data["families"]["qwen4"] == EXPECTED
    patterns = data["patterns"]
    assert "qwen4" in patterns
    idx = patterns.index("qwen4")
    assert not any(p in "qwen4" for p in patterns[:idx])
    assert not any("qwen4" in p for p in patterns if p != "qwen4")


def test_family_lookup_is_case_insensitive_and_org_stripped():
    from utils.inference.inference_config import get_family_inference_params

    params = get_family_inference_params("ORG/QWEN4_MOE")
    assert params.get("temperature") == 1.0
    assert params.get("top_p") == 0.95


def test_unrelated_families_are_untouched():
    from utils.inference.inference_config import get_family_inference_params

    assert get_family_inference_params("org/qwen3.8-test")["temperature"] == 0.7
    assert get_family_inference_params("org/qwen3.8-test")["presence_penalty"] == 1.5
    assert get_family_inference_params("org/qwen3-4b-test")["temperature"] == 0.6
    assert get_family_inference_params("org/qwen3.6-test")["temperature"] == 0.7
    assert get_family_inference_params("org/qwen2.5-test")["temperature"] == 0.7
    assert get_family_inference_params("org/qwq-test")["temperature"] == 0.6


@pytest.mark.parametrize(
    "model_id",
    [
        "org/qwen4-test-gguf",
        "org/qwen4_moe-test",
        "/data/models/qwen4-test-gguf/qwen4-test.gguf",
    ],
)
def test_qwen4_defaults_preserve_thinking_on(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(PRESERVE_TEMPLATE, model_id)
    assert flags["supports_preserve_thinking"] is True
    assert flags["preserve_thinking_default"] is True


@pytest.mark.parametrize("model_id", ["org/qwen40-test", "org/myqwen4-test", "org/qwen3-4b-test"])
def test_preserve_thinking_default_stays_family_scoped(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(PRESERVE_TEMPLATE, model_id)
    assert flags["supports_preserve_thinking"] is True
    assert flags["preserve_thinking_default"] is False


EFFORT_TEMPLATE = (
    "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n"
    "{%- if enable_thinking is defined and enable_thinking %}{{- '<think>' }}{%- endif %}\n"
    "{%- if reasoning_effort == 'off' %}{%- elif reasoning_effort not in ['xhigh', 'high', 'low'] %}"
    "{{- raise_exception('Supported efforts are xhigh, high, low and off.') }}{%- endif %}\n"
    "{%- if preserve_thinking %}{{- 'keep' }}{%- endif %}"
)


@pytest.mark.parametrize(
    "model_id",
    [
        "org/qwen4-test-gguf",
        "org/qwen4-test-mlx-4bit",
        "/data/models/qwen4-test-gguf/qwen4-test.gguf",
        "C:\\models\\UD-Q4_K_XL\\qwen4-test-UD-Q4_K_XL-00001-of-00002.gguf",
        "/home/u/.cache/huggingface/hub/models--org--qwen4-test-gguf/snapshots/deadbeef",
    ],
)
def test_qwen4_defaults_to_high_effort_with_preserve_on(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(EFFORT_TEMPLATE, model_id)
    assert flags["reasoning_style"] == "enable_thinking_effort"
    assert flags["reasoning_effort_levels"] == ["low", "high", "xhigh"]
    # Studio's global medium is not offered and would clamp down to low.
    assert flags["reasoning_effort_default"] == "high"
    assert flags["preserve_thinking_default"] is True


@pytest.mark.parametrize("model_id", ["org/qwen40-test", "org/qwen3-4b-test", "org/other-test"])
def test_effort_default_stays_family_scoped(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(EFFORT_TEMPLATE, model_id)
    assert flags["reasoning_effort_levels"] == ["low", "high", "xhigh"]
    assert flags["reasoning_effort_default"] is None


def test_effort_default_needs_high_on_offer():
    from core.inference.llama_cpp import detect_reasoning_flags

    tpl = EFFORT_TEMPLATE.replace("'xhigh', 'high', 'low'", "'xhigh', 'medium', 'low'").replace(
        "else 'high'", "else 'medium'"
    )
    flags = detect_reasoning_flags(tpl, "org/qwen4-test-gguf")
    assert "high" not in flags["reasoning_effort_levels"]
    assert flags["reasoning_effort_default"] is None
