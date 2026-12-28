# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
import unsloth  # noqa: F401
from peft import LoraConfig, get_peft_model

from unsloth.kernels import multi_lora as ml
from unsloth.models import float8_training as f8t


def _model(proj: nn.Module) -> nn.Module:
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.proj = proj
    model.layer.dense = nn.Linear(16, 12, bias = False)
    return model


def _assert_refused_untouched(model: nn.Module, proj: nn.Module) -> None:
    with pytest.raises(NotImplementedError, match = r"layer\.proj.*4-bit or in 16-bit"):
        ml.inject_multi_lora(model, ["proj", "dense"], num_adapters = 2, r = 2)
    assert model.layer.proj is proj
    assert isinstance(model.layer.dense, nn.Linear)
    assert model.layer.dense.weight.requires_grad


def test_bitsandbytes_linear8bit_base_is_refused():
    bnb = pytest.importorskip("bitsandbytes")
    proj = bnb.nn.Linear8bitLt(16, 12, bias = False, has_fp16_weights = False)
    _assert_refused_untouched(_model(proj), proj)
    with pytest.raises(NotImplementedError, match = "Linear8bitLt"):
        ml.MultiLoraLinear(proj, 2, r = 2)


def test_a_weight_carrying_int8_scales_is_refused():
    proj = nn.Linear(16, 12, bias = False)
    proj.weight.SCB = torch.ones(12)
    _assert_refused_untouched(_model(proj), proj)


def test_a_dense_base_is_still_wrapped():
    model = _model(nn.Linear(16, 12, bias = False))
    assert ml.inject_multi_lora(model, ["proj", "dense"], num_adapters = 2, r = 2) == [
        "layer.proj",
        "layer.dense",
    ]
    assert isinstance(model.layer.proj, ml.MultiLoraLinear)


@pytest.mark.parametrize("wrapped", [False, True], ids = ["linear", "peft layer"])
def test_a_weight_already_parked_in_host_ram_is_refused(wrapped):
    parked = nn.Linear(16, 12, bias = False)
    parked.__dict__["_unsloth_fp8_lora"] = SimpleNamespace(offloaded = True)
    model = _model(parked)
    if wrapped:
        get_peft_model(model, LoraConfig(r = 2, target_modules = ["proj"]))
        model.layer.dense.requires_grad_(True)
    proj = model.layer.proj
    model._unsloth_fp8_lora_recipe = "int8_lora_rotated"
    with pytest.raises(NotImplementedError, match = r"layer\.proj.*Load the base model again"):
        ml.inject_multi_lora(model, ["proj", "dense"], num_adapters = 2, r = 2)
    assert model.layer.proj is proj
    assert model.layer.dense.weight.requires_grad
    assert model._unsloth_fp8_lora_recipe == "int8_lora_rotated"


@pytest.mark.parametrize("bits", [4, 16])
def test_the_base_stays_as_loaded_however_often_it_is_prepared(bits, capsys):
    if bits == 4:
        bnb = pytest.importorskip("bitsandbytes")

        def linear():
            layer = bnb.nn.Linear4bit(
                256, 256, bias = False, compute_dtype = torch.bfloat16, quant_type = "nf4"
            )
            return layer.to("cpu")

    else:

        def linear():
            return nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)

    model = nn.Sequential(linear(), linear())
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    model._unsloth_int8_lora_auto = True
    if bits == 4:
        model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    weights = [layer.weight for layer in model]
    before = [(w.dtype, w.shape, w.clone()) for w in weights]
    x = torch.randn(2, 3, 256, dtype = torch.bfloat16)
    for target in ("0", "1"):
        ml.inject_multi_lora(model, target, 2, r = 2)
        for _ in range(2):
            assert f8t.enable_fp8_lora(model, allow_cpu = True) == []
        assert f8t.settle_int8_lora_auto(model, {"input_ids": torch.zeros(2, 4096)}) is None
        ml.set_multi_lora_batch(model, torch.tensor([0, 1]), seq_len = 3)
        model(x).float().sum().backward()
    for layer, weight, (dtype, shape, value) in zip(model, weights, before):
        assert layer.base_layer.weight is weight
        assert (weight.dtype, weight.shape) == (dtype, shape) and torch.equal(weight, value)
        assert "_unsloth_fp8_lora" not in layer.base_layer.__dict__
    assert capsys.readouterr().out.count("keep the base model as it was loaded") == 1
