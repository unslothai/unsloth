# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""With the vision tower in RAM, text keeps decode graphs and LoRA folding, and later runs still work. The "meta" device
stands in for RAM and the CPU for the GPU, so any read or move of a tower weight raises."""

import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_generic_decode_graphs as T  # noqa: E402
import unsloth.models._generic_decode_graphs as GG
import unsloth.models._lora_fold_generate as fold
import unsloth.models.media_towers as MT
from test_generic_decode_graphs import host  # noqa: E402, F401  (fixture)

from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTuner
from transformers import AutoModelForImageTextToText, Trainer


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(MT, "_MIN_BYTES", 0)
    monkeypatch.setattr(MT, "_movable", lambda param: type(param) is torch.nn.Parameter)
    # Keeping the towers in RAM wraps these for the whole process: put them back for other test files.
    for owner, names in {
        Trainer: ["_move_model_to_device"],
        Accelerator: ["prepare_model"],
        BaseTuner: ["_unload_and_optionally_merge", "merge_adapter"],
    }.items():
        for name in names:
            monkeypatch.setattr(owner, name, getattr(owner, name))


def _model(lora = True, dtype = torch.float32):
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_pretrained(T.QWEN3_VL, dtype = dtype).eval()
    if lora:
        model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj", "qkv"]))
    return model


def _to_ram(model, device = "meta"):
    lora = hasattr(model, "peft_config")
    assert MT.keep_media_towers_in_ram(model, at_load = not lora) > 0
    towers = MT.towers_in_ram(model)
    assert towers
    for module in [module for tower in towers for module in tower.modules()]:
        for name, param in module._parameters.items():
            if param is not None and not (lora and param.requires_grad):
                module._parameters[name] = torch.nn.Parameter(param.detach().to(device), False)
    return towers


@pytest.mark.parametrize("lora", [False, True])
def test_text_decodes_with_graphs(host, small, lora):  # noqa: F811
    model = _model(lora)
    base = model.get_base_model() if lora else model
    before = GG._fingerprint(base)
    assert before is not None
    _to_ram(model)
    assert GG._param_devices(base) == {torch.device("cpu")}
    assert GG._fingerprint(base) not in (None, before)
    if not lora:
        stats = T._both(model, *T._ids(model, 2, pad = 1))
        assert stats["captures"] == 1 and stats["replays"] > 0, stats


def test_another_weight_in_ram_still_refuses_graphs(host, small):  # noqa: F811
    model = _model(lora = False)
    _to_ram(model)
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().to("meta"))
    assert GG._fingerprint(model) is None


def test_every_text_layer_still_folds(small, monkeypatch):
    api = types.SimpleNamespace(exact_merge_available = lambda device, dtype: True)
    monkeypatch.setattr(fold, "_exact_api", lambda: api)
    monkeypatch.setenv("UNSLOTH_LORA_FOLD_GENERATE", "1")
    model = _model(dtype = torch.bfloat16)
    reason, targets = fold.fold_refusal(model)
    assert reason is None
    text = {
        id(module)
        for name, module in model.named_modules()
        if "language_model" in name and hasattr(module, "lora_A")
    }
    assert text and len(targets) > len(text)
    _to_ram(model)
    reason, targets = fold.fold_refusal(model)
    assert reason is None and {id(module) for module, _, _ in targets} == text


@pytest.mark.parametrize("name", ["merge_and_unload", "merge_adapter"])
def test_a_merge_brings_the_tower_back_first(small, name):
    model = _model()
    towers = _to_ram(model, "cpu")
    keeper = model.get_base_model().__dict__[MT._ATTR]
    seen = []
    keeper.has_lora_on_gpu = lambda: True
    real = keeper.move_back
    keeper.move_back = lambda why: seen.append(why) or real(why)
    getattr(model, name)()
    assert seen == ["Merging the LoRA"]
    assert not any(tower._unsloth_media_tower_in_ram for tower in towers)
    assert MT.towers_in_ram(model) == []
