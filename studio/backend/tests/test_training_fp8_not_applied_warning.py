# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FP8 base precision on a checkpoint Core keeps in its own format must reach the run's warnings, not only the log."""

from __future__ import annotations

import types

import pytest

from core.training.low_precision import fp8_not_applied_warning

from ._stub_unsloth import stubbed_unsloth


class _Quant:
    def __init__(self, **fields):
        self._fields = fields

    def to_dict(self):
        return dict(self._fields)


def _model(
    quant = None,
    text_quant = None,
    name = "org/model",
):
    text_config = types.SimpleNamespace(quantization_config = text_quant)
    config = types.SimpleNamespace(
        _name_or_path = name, quantization_config = quant, text_config = text_config
    )
    return types.SimpleNamespace(config = config)


@pytest.mark.parametrize(
    "quant, described",
    [
        ({"quant_method": "bitsandbytes", "load_in_4bit": True}, "bitsandbytes"),
        (_Quant(quant_method = "mxfp4"), "mxfp4"),
        ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, "modelopt (NVFP4)"),
        ({"quant_method": "gptq", "bits": 4}, "gptq"),
    ],
)
@pytest.mark.parametrize("precision", ["fp8", "fp8_block", "fp8_block_experts"])
def test_prequantized_checkpoint_warns(precision, quant, described):
    counts = {"Mxfp4GptOssExperts": 24} if described == "mxfp4" else {}
    message = fp8_not_applied_warning(precision, _model(quant), counts)
    assert message is not None
    assert "FP8 base precision was not applied" in message
    assert f"already quantized as {described}" in message
    assert "org/model" in message


def test_quant_config_under_text_config_warns():
    model = _model(text_quant = {"quant_method": "bitsandbytes"})
    assert "already quantized as bitsandbytes" in fp8_not_applied_warning("fp8", model, {})


@pytest.mark.parametrize(
    "counts",
    [
        {"FP8Linear": 196},
        {"FbgemmFp8Linear": 196},
        {"Linear[float8_e4m3fn]": 7},
        {"Float8Linear": 3},
    ],
)
def test_converted_fp8_layers_do_not_warn(counts):
    # Core's FP8 load carries an fp8 quantization_config; the counted FP8 layers are what matter.
    model = _model({"quant_method": "fp8"})
    assert fp8_not_applied_warning("fp8", model, counts) is None
    assert fp8_not_applied_warning("fp8_block", model, counts) is None


def test_sixteen_bit_checkpoint_with_no_fp8_layer_warns():
    message = fp8_not_applied_warning("fp8", _model(), {})
    assert (
        message
        == "FP8 base precision was not applied: Unsloth converted no layer of org/model to FP8."
    )


@pytest.mark.parametrize("precision", ["default", None, "fp8_lora", "nvfp4", "mxfp4"])
def test_other_precisions_never_warn(precision):
    assert fp8_not_applied_warning(precision, _model({"quant_method": "bitsandbytes"}), {}) is None


def test_no_model_never_warns():
    assert fp8_not_applied_warning("fp8", None, {}) is None


def _trainer(precision, model):
    with stubbed_unsloth():
        from core.training import trainer as trainer_module

    trainer = trainer_module.UnslothTrainer.__new__(trainer_module.UnslothTrainer)
    trainer.lora_base_precision = precision
    trainer.qat_scheme = None
    trainer.full_finetuning_precision = "default"
    trainer.model = model
    recorded = []
    trainer._record_warning = recorded.append
    return trainer, recorded, trainer_module


def test_report_low_precision_records_the_warning(monkeypatch):
    trainer, recorded, module = _trainer(
        "fp8", _model({"quant_method": "bitsandbytes"}, name = "org/model-bnb-4bit")
    )
    monkeypatch.setattr(module, "low_precision_module_counts", lambda model: {})
    trainer._report_low_precision()
    assert len(recorded) == 1
    assert "org/model-bnb-4bit is already quantized as bitsandbytes" in recorded[0]


def test_report_low_precision_quiet_when_fp8_applied(monkeypatch):
    trainer, recorded, module = _trainer("fp8", _model({"quant_method": "fp8"}))
    monkeypatch.setattr(module, "low_precision_module_counts", lambda model: {"FP8Linear": 4})
    trainer._report_low_precision()
    assert recorded == []


def test_fp8_base_on_int8_kernels_does_not_warn(monkeypatch):
    """After get_peft_model an FP8 base on RTX 40 / 50 shows no FP8 layer, though the load converted them all."""
    trainer, recorded, module = _trainer("fp8", _model({"quant_method": "fp8"}))
    trainer._applied_base_precision = module.applied_base_precision(
        "fp8", {"Linear[Float8Tensor]": 196}
    )
    monkeypatch.setattr(
        module, "low_precision_module_counts", lambda model: {"Linear[fp8_lora]": 195}
    )
    trainer._report_low_precision()
    assert recorded == []


def test_report_low_precision_default_precision_untouched(monkeypatch):
    trainer, recorded, module = _trainer("default", _model({"quant_method": "bitsandbytes"}))
    calls = []
    monkeypatch.setattr(module, "low_precision_module_counts", lambda model: calls.append(1) or {})
    trainer._report_low_precision()
    assert recorded == [] and calls == []
