# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""How a torchao export loads its 16-bit copy: the class of a text model, and one place for all layers without a card."""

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


class _Processor(transformers.ProcessorMixin):
    def __init__(self):
        pass


def test_a_vision_model_of_the_text_class_keeps_its_processor():
    model = SimpleNamespace(
        config = transformers.Phi4MultimodalConfig.__new__(transformers.Phi4MultimodalConfig)
    )
    assert save._reload_classes(model, _Processor(), *PICTURES) == (TEXT[0], PICTURES[1])


@pytest.mark.parametrize("card", [None, "cuda", "mps", "xpu", "accelerator"])
def test_without_a_card_the_copy_is_not_split(monkeypatch, card):
    backends = {"cuda": torch.cuda, "mps": torch.backends.mps, "xpu": torch.xpu}
    if hasattr(torch, "accelerator"):
        backends["accelerator"] = torch.accelerator
    for name, backend in backends.items():
        monkeypatch.setattr(backend, "is_available", lambda name = name: name == card)
    if card not in (None, *backends):
        pytest.skip("this torch has no torch.accelerator")
    assert save._torchao_reload_device_map() == ("auto" if card else "cpu")


def test_torch_accelerator_is_not_asked_beside_a_cuda_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "accelerator", None, raising = False)
    assert save._torchao_reload_device_map() == "auto"


def test_deepseek_v41_is_loaded_as_a_text_model():
    from unsloth.models.deepseek_v41 import register_deepseek_v41
    from unsloth.models.deepseek_v41.configuration import DeepseekV41Config

    register_deepseek_v41()
    model = SimpleNamespace(config = DeepseekV41Config())
    assert save._is_vlm(model)
    assert save._reload_classes(model, None, *PICTURES) == TEXT
