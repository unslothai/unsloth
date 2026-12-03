# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 thinking-mode sampling lives in inference_defaults.json, so repo:variant, snapshot and .gguf paths all match."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


# Qwen's recommended thinking-mode sampling.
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
    # repetition_penalty is not seeded per model (manual-only), so only the JSON carries it.
    for key, want in EXPECTED.items():
        if key == "repetition_penalty":
            continue
        assert config[key] == want, f"{model_id}: {key} was {config[key]}, expected {want}"


def test_family_entry_is_registered_in_patterns():
    """get_family_inference_params iterates patterns, so a families-only entry never resolves."""
    path = _backend_root / "assets" / "configs" / "inference_defaults.json"
    data = json.loads(path.read_text(encoding = "utf-8"))
    assert data["families"]["qwen4"] == EXPECTED
    patterns = data["patterns"]
    assert "qwen4" in patterns
    # Substring matching: no earlier pattern may capture a qwen4 name, and qwen4 must not
    # be a substring of any later pattern it would shadow.
    idx = patterns.index("qwen4")
    assert not any(p in "qwen4" for p in patterns[:idx])
    assert not any("qwen4" in p for p in patterns if p != "qwen4")


def test_family_lookup_is_case_insensitive_and_org_stripped():
    from utils.inference.inference_config import get_family_inference_params

    params = get_family_inference_params("ORG/QWEN4_MOE")
    assert params.get("temperature") == 1.0
    assert params.get("top_p") == 0.95


def test_unrelated_families_are_untouched():
    """Substring matching lets a new pattern shadow an existing one, so check its neighbours."""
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
