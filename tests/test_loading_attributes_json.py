# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A model loaded in 8-bit or 4-bit writes its quantization settings to config.json, so they must hold plain values."""

import copy
import json

import pytest
import unsloth  # noqa: F401
from transformers import BitsAndBytesConfig, LlamaConfig
from unsloth.models import vision


@pytest.mark.parametrize("bits", ["load_in_8bit", "load_in_4bit"])
def test_quantization_settings_stay_json(bits, tmp_path, monkeypatch):
    # Set first, so the method the helper adds is removed again after the test.
    monkeypatch.setattr(BitsAndBytesConfig, "get_loading_attributes", None, raising = False)
    monkeypatch.delattr(BitsAndBytesConfig, "get_loading_attributes")
    settings = BitsAndBytesConfig(**{bits: True}, llm_int8_skip_modules = ["lm_head"])
    plain = settings.to_dict()
    vision._give_loading_attributes(type(settings))
    assert settings.get_loading_attributes() == {}
    assert copy.deepcopy(settings).get_loading_attributes() == {}
    assert settings.to_dict() == plain and not any(callable(v) for v in vars(settings).values())
    config = LlamaConfig(num_hidden_layers = 1)
    config.quantization_config = settings
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())["quantization_config"]
    assert saved[bits] is True and "get_loading_attributes" not in saved


def test_a_config_with_its_own_method_keeps_it():
    class Settings:
        def get_loading_attributes(self):
            return {"backend": "auto"}

    vision._give_loading_attributes(Settings)
    assert Settings().get_loading_attributes() == {"backend": "auto"}
