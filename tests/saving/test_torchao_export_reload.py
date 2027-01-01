# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""How a torchao export loads its 16-bit copy: the class of a text model, and no layer on the disk without a card."""

from types import SimpleNamespace

import pytest
import torch
import transformers

from unsloth import save

PICTURES = (transformers.AutoModelForImageTextToText, transformers.AutoProcessor)
TEXT = (transformers.AutoModelForCausalLM, transformers.AutoTokenizer)


@pytest.mark.parametrize(
    "config, classes",
    [
        (transformers.LlamaConfig(), TEXT),
        (transformers.Qwen2_5_VLConfig(), PICTURES),
        (SimpleNamespace(), PICTURES),
    ],
    ids = ["text_model", "vision_model", "unknown_to_both"],
)
def test_only_a_class_that_knows_the_config_loads_it(config, classes):
    model = SimpleNamespace(config = config)
    assert save._reload_classes(model, None, *PICTURES) == classes
    assert save._reload_classes(model, None, *TEXT) == TEXT


@pytest.mark.parametrize("card, device_map", [(True, "auto"), (False, "cpu")])
def test_without_a_card_the_whole_copy_stays_in_ram(monkeypatch, card, device_map):
    monkeypatch.setattr(getattr(torch, "accelerator", torch.cuda), "is_available", lambda: card)
    assert save._torchao_reload_device_map() == device_map


def test_deepseek_v41_is_loaded_as_a_text_model():
    from unsloth.models.deepseek_v41 import register_deepseek_v41
    from unsloth.models.deepseek_v41.configuration import DeepseekV41Config

    register_deepseek_v41()
    model = SimpleNamespace(config = DeepseekV41Config())
    assert save._is_vlm(model)
    assert save._reload_classes(model, None, *PICTURES) == TEXT
