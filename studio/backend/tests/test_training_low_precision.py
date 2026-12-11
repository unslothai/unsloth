# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import inspect
import os
import types
import typing

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from core.training.low_precision import (
    LORA_BASE_PRECISION_ENV,
    LORA_BASE_PRECISION_LOAD_KWARGS,
    low_precision_module_counts,
)
from core.training.training import _build_training_worker_config
from models.training import TrainingStartRequest

PRECISIONS = ["fp8", "fp8_block", "fp8_block_experts", "fp8_lora", "nvfp4", "mxfp4"]
SCHEMES = ["int4", "int8", "int8-int4", "fp8-int4", "fp8-fp8", "nvfp4", "mxfp8", "cactus"]


def _request(**kwargs) -> TrainingStartRequest:
    kwargs.setdefault("training_type", "LoRA/QLoRA")
    return TrainingStartRequest(model_name = "unsloth/Qwen3-0.6B", format_type = "alpaca", **kwargs)


def test_defaults_keep_todays_behaviour():
    request = _request()
    assert request.lora_base_precision == "default"
    assert request.qat_scheme is None
    assert request.load_in_4bit is True


def test_every_precision_has_load_arguments():
    literal = TrainingStartRequest.model_fields["lora_base_precision"].annotation
    assert set(typing.get_args(literal)) == {"default", *LORA_BASE_PRECISION_LOAD_KWARGS}
    assert LORA_BASE_PRECISION_LOAD_KWARGS["fp8"] == {"load_in_4bit": False, "load_in_fp8": True}
    assert LORA_BASE_PRECISION_LOAD_KWARGS["fp8_block"] == {
        "load_in_4bit": False,
        "load_in_fp8": "block",
    }
    assert LORA_BASE_PRECISION_LOAD_KWARGS["fp8_block_experts"] == {
        "load_in_4bit": False,
        "load_in_fp8": "block",
    }
    assert LORA_BASE_PRECISION_LOAD_KWARGS["fp8_lora"] == {
        "load_in_4bit": False,
        "float8_training": "fp8_lora",
    }
    assert LORA_BASE_PRECISION_LOAD_KWARGS["nvfp4"] == {"load_in_4bit": "nvfp4"}
    assert LORA_BASE_PRECISION_LOAD_KWARGS["mxfp4"] == {"load_in_4bit": "mxfp4"}


@pytest.mark.parametrize("precision", PRECISIONS)
def test_precision_replaces_the_4bit_load(precision):
    request = _request(lora_base_precision = precision)
    assert request.load_in_4bit is False
    assert _request(lora_base_precision = precision, load_in_4bit = False).load_in_4bit is False


@pytest.mark.parametrize("scheme", SCHEMES)
def test_qat_loads_16bit(scheme):
    assert _request(qat_scheme = scheme).load_in_4bit is False
    assert _request(qat_scheme = scheme, training_type = "Full Finetuning").qat_scheme == scheme
    assert _request(qat_scheme = scheme, training_type = "Continued Pretraining").qat_scheme == scheme


@pytest.mark.parametrize("field, value", [("lora_base_precision", "fp8"), ("qat_scheme", "int4")])
def test_refuses_explicit_qlora(field, value):
    with pytest.raises(ValidationError, match = "load_in_4bit"):
        _request(**{field: value, "load_in_4bit": True})


@pytest.mark.parametrize("precision", PRECISIONS)
def test_refuses_full_finetuning(precision):
    with pytest.raises(ValidationError, match = "Full Finetuning"):
        _request(lora_base_precision = precision, training_type = "Full Finetuning")


def test_refuses_precision_with_qat():
    with pytest.raises(ValidationError, match = "cannot be combined"):
        _request(lora_base_precision = "fp8_lora", qat_scheme = "int4")


@pytest.mark.parametrize("flag", ["is_embedding", "is_decision", "is_dataset_audio"])
def test_refuses_models_without_the_option(flag):
    with pytest.raises(ValidationError, match = "not available"):
        _request(lora_base_precision = "nvfp4", **{flag: True})
    with pytest.raises(ValidationError, match = "not available"):
        _request(qat_scheme = "int4", **{flag: True})


@pytest.mark.parametrize(
    "field, value",
    [
        ("lora_base_precision", "fp4"),
        ("lora_base_precision", True),
        ("qat_scheme", "int2"),
        ("qat_scheme", "phone-deployment"),
    ],
)
def test_refuses_unknown_values(field, value):
    with pytest.raises(ValidationError):
        _request(**{field: value})


def test_reaches_the_worker_config():
    config = _build_training_worker_config(_request(lora_base_precision = "mxfp4").model_dump())
    assert config["lora_base_precision"] == "mxfp4" and config["qat_scheme"] is None
    assert config["load_in_4bit"] is False
    config = _build_training_worker_config(_request(qat_scheme = "fp8-int4").model_dump())
    assert config["lora_base_precision"] == "default" and config["qat_scheme"] == "fp8-int4"


def test_worker_config_default_for_older_payloads():
    values = _request().model_dump()
    values.pop("lora_base_precision")
    values.pop("qat_scheme")
    config = _build_training_worker_config(values)
    assert config["lora_base_precision"] == "default" and config["qat_scheme"] is None


def test_start_route_forwards_them():
    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = {
        key.value: ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value in ("lora_base_precision", "qat_scheme")
    }
    assert found == {
        "lora_base_precision": "request.lora_base_precision",
        "qat_scheme": "request.qat_scheme",
    }
    source = inspect.getsource(training_routes._admit_training_request)
    assert source.index("_plan_parallel_training(") < source.index(
        "_validate_low_precision_platform("
    )


def test_worker_hands_them_to_the_trainer():
    from core.training import worker

    source = inspect.getsource(worker.run_training_process) + inspect.getsource(worker)
    assert 'trainer.lora_base_precision = config.get("lora_base_precision")' in source
    assert 'trainer.qat_scheme = config.get("qat_scheme")' in source


@pytest.fixture
def platform(monkeypatch):
    from utils.hardware import hardware
    def use(device):
        monkeypatch.setattr(hardware, "DEVICE", device)
        return hardware

    return use


@pytest.mark.parametrize("field, value", [("lora_base_precision", "fp8"), ("qat_scheme", "int4")])
def test_platform_refusals(platform, field, value):
    from routes.training import _validate_low_precision_platform

    from utils.hardware import hardware as hw

    request = _request(**{field: value})
    for device in (hw.DeviceType.MLX, hw.DeviceType.CPU):
        platform(device)
        with pytest.raises(HTTPException) as err:
            _validate_low_precision_platform(request, {})
        assert err.value.status_code == 400 and "NVIDIA" in err.value.detail
    platform(hw.DeviceType.CUDA)
    _validate_low_precision_platform(request, {})
    _validate_low_precision_platform(request, {"parallel": {"launcher": "single_process"}})
    with pytest.raises(HTTPException, match = "GGUF"):
        _validate_low_precision_platform(request, {"gguf_file": "model-Q4_K_M.gguf"})
    with pytest.raises(HTTPException, match = "one process"):
        _validate_low_precision_platform(request, {"parallel": {"launcher": "multi_process"}})


def test_platform_check_skips_default_requests(platform):
    from routes.training import _validate_low_precision_platform
    from utils.hardware import hardware as hw

    platform(hw.DeviceType.MLX)
    _validate_low_precision_platform(
        _request(), {"gguf_file": "x.gguf", "parallel": {"launcher": "multi_process"}}
    )


def _trainer(precision = "default", qat = None):
    from core.training.trainer import UnslothTrainer

    t = UnslothTrainer.__new__(UnslothTrainer)
    t.lora_base_precision = precision
    t.qat_scheme = qat
    return t


def _zoo_formats(monkeypatch, formats):
    from core.training import low_precision
    monkeypatch.setattr(low_precision, "_zoo_expert_formats", lambda: formats)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_trainer_load_arguments(precision, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    _zoo_formats(monkeypatch, ("nvfp4", "mxfp4", "nf4", "fp8_block"))
    kwargs = _trainer(precision)._precision_load_kwargs(True, False)
    assert kwargs == LORA_BASE_PRECISION_LOAD_KWARGS[precision]
    with pytest.raises(ValueError, match = "Full Finetuning"):
        _trainer(precision)._precision_load_kwargs(False, True)


@pytest.mark.parametrize("precision", ["default", *PRECISIONS])
def test_block_fp8_experts_only_when_chosen(precision, monkeypatch):
    # load_in_fp8 keeps a 16-bit MoE's routed experts in 16 bit unless Core reads this variable at load time.
    monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    _zoo_formats(monkeypatch, ("nvfp4", "mxfp4", "nf4", "fp8_block"))
    _trainer(precision)._precision_load_kwargs(False, False)
    expected = "fp8_block" if precision == "fp8_block_experts" else None
    assert os.environ.get("UNSLOTH_MOE_EXPERTS_QUANTIZE") == expected
    assert set(LORA_BASE_PRECISION_ENV) == {"fp8_block_experts"}


def test_block_fp8_experts_refused_on_an_older_zoo(monkeypatch):
    # An older unsloth_zoo raises on an unknown UNSLOTH_MOE_EXPERTS_QUANTIZE mid-load; refuse before it.
    monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    _zoo_formats(monkeypatch, ("nvfp4", "mxfp4", "nf4"))
    with pytest.raises(RuntimeError, match = "newer unsloth_zoo"):
        _trainer("fp8_block_experts")._precision_load_kwargs(False, False)
    assert "UNSLOTH_MOE_EXPERTS_QUANTIZE" not in os.environ


def test_server_env_choice_survives_other_precisions(monkeypatch):
    # A Studio launched with UNSLOTH_MOE_EXPERTS_QUANTIZE=nvfp4 keeps it for every other choice.
    monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", "nvfp4")
    _trainer("fp8")._precision_load_kwargs(False, False)
    assert os.environ["UNSLOTH_MOE_EXPERTS_QUANTIZE"] == "nvfp4"


def test_trainer_load_arguments_default_and_qat():
    assert _trainer()._precision_load_kwargs(True, False) == {"load_in_4bit": True}
    assert _trainer()._precision_load_kwargs(False, True) == {"load_in_4bit": False}
    assert _trainer(qat = "int4")._precision_load_kwargs(False, False) == {"load_in_4bit": False}
    assert _trainer(qat = "int4")._precision_load_kwargs(False, True) == {
        "load_in_4bit": False,
        "qat_scheme": "int4",
    }
    assert _trainer(qat = "int4")._qat_peft_kwargs() == {"qat_scheme": "int4"}
    assert _trainer()._qat_peft_kwargs() == {}


def test_trainer_refuses_loaders_without_the_option():
    _trainer()._refuse_low_precision("audio models")
    for t in (_trainer("nvfp4"), _trainer(qat = "int8")):
        with pytest.raises(ValueError, match = "only available for text and vision"):
            t._refuse_low_precision("audio models")


def test_text_and_vision_loaders_pass_them():
    from core.training.trainer import UnslothTrainer

    load = inspect.getsource(UnslothTrainer.load_model)
    for loader in ("FastVisionModel.from_pretrained(", "FastLanguageModel.from_pretrained(\n"):
        call = load[(load.index if loader.startswith("FastVision") else load.rindex)(loader) :]
        call = call[: call.index("\n                )")]
        assert "**self._precision_load_kwargs(load_in_4bit, full_finetuning)" in call, loader
        assert "load_in_4bit = load_in_4bit" not in call, loader
    prepare = inspect.getsource(UnslothTrainer.prepare_model_for_training)
    for peft in (
        "FastVisionModel.get_peft_model(",
        "FastLanguageModel.get_peft_model(\n                    self.model,\n                    r = lora_r,",
    ):
        start = (
            prepare.rindex(peft) if peft.startswith("FastLanguageModel") else prepare.index(peft)
        )
        call = prepare[start : prepare.index("\n                )", start)]
        assert "**self._qat_peft_kwargs()" in call, peft


def test_module_counts():
    torch = pytest.importorskip("torch")

    class FakeQuantizedLinear(torch.nn.Linear):
        pass

    class Float8Tensor:
        dtype = torch.bfloat16

    plain = torch.nn.Linear(4, 4)
    fp8 = torch.nn.Linear(4, 4)
    fp8.weight = torch.nn.Parameter(torch.zeros(4, 4).to(torch.float8_e4m3fn), requires_grad = False)
    subclass = types.SimpleNamespace(weight = Float8Tensor())
    model = torch.nn.Sequential(plain, FakeQuantizedLinear(4, 4), fp8)
    counts = low_precision_module_counts(model)
    assert counts == {"FakeQuantizedLinear": 1, "Linear[float8_e4m3fn]": 1}
    assert low_precision_module_counts(torch.nn.Sequential(plain)) == {}
    fp8_lora = torch.nn.Linear(4, 4)
    fp8_lora.__dict__["_unsloth_fp8_lora"] = object()
    assert low_precision_module_counts(torch.nn.Sequential(plain, fp8_lora)) == {
        "Linear[fp8_lora]": 1
    }
    holder = types.SimpleNamespace(modules = lambda: [subclass])
    assert low_precision_module_counts(holder) == {"SimpleNamespace[Float8Tensor]": 1}
