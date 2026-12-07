# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from utils.models.model_config import load_model_defaults
from utils.models.training_defaults import non_text_fallback_defaults


def _training(name: str) -> dict:
    return load_model_defaults(name)["training"]


def test_default_recipe_is_muon_at_its_muon_rate():
    training = _training("default")
    assert training["optim"] == "muon"
    assert float(training["learning_rate"]) == pytest.approx(1e-3)


@pytest.mark.parametrize(
    "model, optim, learning_rate",
    [
        ("unsloth/gemma-4-E2B-it", "muon", 1e-3),
        ("unsloth/Qwen3-0.6B", "muon", 2.5e-4),
        ("unsloth/embeddinggemma-300m", "muon", 1e-4),
        # Muon lost to AdamW 8-bit on Whisper and on image training.
        ("unsloth/whisper-large-v3", "adamw_8bit", 1e-4),
        ("unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit", "adamw_8bit", 2e-4),
    ],
)
def test_measured_recipes(model, optim, learning_rate):
    training = _training(model)
    assert training["optim"] == optim
    assert float(training["learning_rate"]) == pytest.approx(learning_rate)


def test_a_text_model_without_a_recipe_keeps_the_muon_default():
    config = load_model_defaults("default")
    flags = {"is_vision": False, "is_audio": False, "is_embedding": False}
    assert non_text_fallback_defaults(config, **flags) is config


@pytest.mark.parametrize(
    "flags",
    [
        {"is_vision": True, "is_audio": False, "is_embedding": False},
        {"is_vision": False, "is_audio": True, "is_embedding": False},
        {"is_vision": False, "is_audio": False, "is_embedding": True},
    ],
)
def test_a_non_text_model_without_a_recipe_gets_adamw_8bit(flags):
    config = load_model_defaults("default")
    training = non_text_fallback_defaults(config, **flags)["training"]
    assert training["optim"] == "adamw_8bit"
    assert float(training["learning_rate"]) == pytest.approx(2e-4)
    assert training["max_steps"] == config["training"]["max_steps"]
