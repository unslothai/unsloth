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
