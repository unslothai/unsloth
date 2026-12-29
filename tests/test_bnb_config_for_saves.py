# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The 4-bit settings a loaded model keeps for later saves must be those of its packed weights."""

import types

import pytest
import torch

pytest.importorskip("unsloth")
from unsloth.models import loader

FIELDS = ("bnb_4bit_quant_type", "bnb_4bit_use_double_quant", "bnb_4bit_quant_storage")


def _saved(quantization_config):
    config = types.SimpleNamespace(dtype = torch.bfloat16, torch_dtype = torch.bfloat16)
    if quantization_config is not None:
        config.quantization_config = quantization_config
    return loader._bnb_config_for_saves(config)


def _bnb(**fields):
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit = True, **fields)


@pytest.mark.parametrize(
    "loaded, want",
    [
        (None, ("nf4", True, "uint8")),
        ({"quant_method": "bitsandbytes", "load_in_4bit": True}, ("fp4", False, "uint8")),
        (
            {
                "quant_method": "bitsandbytes",
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
            },
            ("nf4", True, "uint8"),
        ),
    ],
)
def test_raw_config(loaded, want):
    saved = _saved(loaded)
    assert tuple(saved[k] for k in FIELDS) == want
    assert saved["load_in_4bit"] and saved["quant_method"] == "bitsandbytes"


@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
@pytest.mark.parametrize("double", [True, False])
@pytest.mark.parametrize("storage", [torch.uint8, torch.bfloat16])
def test_config_object_keeps_its_settings(quant_type, double, storage):
    from transformers import BitsAndBytesConfig

    loaded = _bnb(
        bnb_4bit_quant_type = quant_type,
        bnb_4bit_use_double_quant = double,
        bnb_4bit_quant_storage = storage,
        llm_int8_skip_modules = ["lm_head"],
    )
    saved = _saved(loaded)
    assert tuple(saved[k] for k in FIELDS) == (quant_type, double, str(storage).split(".")[-1])
    assert saved["llm_int8_skip_modules"] == ["lm_head"]
    again = BitsAndBytesConfig.from_dict({k: v for k, v in saved.items() if k != "quant_method"})
    assert again.bnb_4bit_quant_storage == storage


def test_an_8bit_checkpoint_is_not_called_4bit():
    from transformers import BitsAndBytesConfig

    saved = _saved(BitsAndBytesConfig(load_in_8bit = True))
    assert saved["load_in_8bit"] and not saved["load_in_4bit"]
    assert saved["quant_method"] == "bitsandbytes"


def test_fsdp2_saves_are_described_as_the_uint8_they_are_written_in(monkeypatch):
    monkeypatch.setattr(loader, "fsdp2_requested", lambda: True)
    assert _saved(_bnb(bnb_4bit_quant_storage = torch.bfloat16))["bnb_4bit_quant_storage"] == "uint8"


def _asked(loaded, **fields):
    config = types.SimpleNamespace(dtype = torch.bfloat16, torch_dtype = torch.bfloat16)
    config.quantization_config = loaded
    return loader._asked_config_for_saves(config, _bnb(**fields).to_dict())


def test_a_config_passed_for_a_4bit_checkpoint_does_not_relabel_its_weights():
    saved = _asked(
        _bnb(llm_int8_skip_modules = ["lm_head"]),
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_use_double_quant = True,
        bnb_4bit_compute_dtype = torch.float16,
    )
    assert tuple(saved[k] for k in FIELDS) == ("fp4", False, "uint8")
    assert saved["llm_int8_skip_modules"] == ["lm_head"]
    assert saved["bnb_4bit_compute_dtype"] == "float16"


def test_a_4bit_config_passed_for_an_8bit_checkpoint_does_not_relabel_it():
    from transformers import BitsAndBytesConfig

    saved = _asked(BitsAndBytesConfig(load_in_8bit = True), bnb_4bit_quant_type = "nf4")
    assert saved["load_in_8bit"] and not saved["load_in_4bit"]
    assert not saved.get("_load_in_4bit")


@pytest.mark.parametrize("storage", [torch.uint8, torch.bfloat16])
def test_a_config_that_quantized_the_model_is_saved_as_passed(storage):
    fields = dict(bnb_4bit_quant_type = "nf4", bnb_4bit_quant_storage = storage)
    assert _asked(_bnb(**fields), **fields) == _bnb(**fields).to_dict()


@pytest.mark.parametrize("loaded", [None, {"quant_method": "fp8"}, {"quant_method": "gptq"}])
def test_a_config_passed_for_other_weights_is_left_alone(loaded):
    assert _asked(loaded, bnb_4bit_quant_type = "nf4") == _bnb(bnb_4bit_quant_type = "nf4").to_dict()
