# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth import precision as P
from unsloth.models import float8_training as f8t

GIB = 1 << 30
_REAL_SINGLE_CUDA_DEVICE = f8t._single_cuda_device


def _model(
    dtype = torch.bfloat16,
    quantized = False,
    hidden = 4096,
):
    model = torch.nn.Sequential(torch.nn.Linear(256, 256, bias = False, dtype = dtype))
    if quantized:
        model[0].weight.quant_state = object()
    model.config = types.SimpleNamespace(hidden_size = hidden)
    return model


@pytest.fixture
def geforce(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    state = {"name": "NVIDIA GeForce RTX 5090", "cap": (12, 0), "free": 64 * GIB, "offload": True}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: state["name"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: False)
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu = "current": None)
    monkeypatch.setattr(
        f8t,
        "_load_fp8_lora_kernels",
        lambda: types.SimpleNamespace(offload_supported = lambda: state["offload"]),
    )
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: types.SimpleNamespace(available = state["free"])
    )
    return state


def test_geforce_rtx50_16bit_lora_picks_int8(geforce, capsys):
    assert f8t.int8_lora_auto_reason(_model()) is None
    assert f8t.int8_lora_from_env(_model()) == "int8_lora_rotated"
    out = capsys.readouterr().out
    assert "GeForce RTX 5090" in out and "UNSLOTH_LORA_BASE_INT8=0" in out


@pytest.mark.parametrize(
    "change, said",
    [
        (dict(name = "NVIDIA RTX PRO 6000 Blackwell Server Edition"), "GeForce"),
        (dict(name = "NVIDIA GeForce RTX 4090", cap = (8, 9)), "sm89"),
        (dict(name = "NVIDIA GeForce RTX 3090", cap = (8, 6)), "sm80"),
        (dict(name = "NVIDIA B200", cap = (10, 0)), "sm100"),
        (dict(name = "NVIDIA GeForce RTX 5090", cap = (12, 1)), "sm_121"),
        (dict(free = 2 * GIB), "host RAM"),
        (dict(offload = False), "host RAM"),
    ],
)
def test_other_cards_and_setups_stay_16bit(geforce, capsys, change, said):
    geforce.update(change)
    assert said in f8t.int8_lora_auto_reason(_model())
    assert f8t.int8_lora_from_env(_model()) is None
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "kwargs, model, said",
    [
        (dict(full_finetuning = True), _model(), "full finetuning"),
        (dict(qat_scheme = "int8-int4"), _model(), "QAT"),
        (dict(fast_inference = True), _model(), "vLLM"),
        ({}, _model(quantized = True), "16-bit"),
        ({}, _model(torch.float32), "16-bit"),
        ({}, _model(hidden = 1024), "hidden size"),
    ],
)
def test_auto_skips_what_it_was_not_measured_on(geforce, kwargs, model, said):
    assert said in f8t.int8_lora_auto_reason(model, **kwargs)
    assert f8t.int8_lora_from_env(model, **kwargs) is None


def test_loaded_adapter_keeps_its_precision(geforce):
    model = _model()
    model.peft_config = {"default": object()}
    assert "adapter" in f8t.int8_lora_auto_reason(model)


def test_multi_gpu_stays_16bit(geforce, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert "multi-GPU" in f8t.int8_lora_auto_reason(_model())
    monkeypatch.delenv("WORLD_SIZE")
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: None)
    assert "one CUDA device" in f8t.int8_lora_auto_reason(_model())


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_kill_switch(geforce, value, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", value)
    assert f8t.int8_lora_auto_reason(_model()) == "UNSLOTH_LORA_BASE_INT8=0"
    assert f8t.int8_lora_from_env(_model()) is None


def test_auto_class_is_measured_in_the_registry():
    for gpu in f8t.INT8_LORA_AUTO_CLASSES:
        gate = P.get_recipe("int8_lora_rotated").gate(gpu)
        assert gate.status == "explicit" and "RTX 5090" in gate.evidence


def test_cpu_model_never_auto(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    assert f8t.int8_lora_auto_reason(torch.nn.Linear(8, 8)) is not None


def test_master_bytes_excludes_the_head():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(64, 32, bias = False, dtype = torch.bfloat16)
            self.head = torch.nn.Linear(32, 1000, bias = False, dtype = torch.bfloat16)

        def get_output_embeddings(self):
            return self.head

    assert f8t._linear_master_bytes(M()) == 64 * 32 * 2


def test_failing_probe_keeps_16bit(geforce, monkeypatch):
    def boom(model):
        raise RuntimeError("driver hiccup")

    monkeypatch.setattr(f8t, "_single_cuda_device", boom)
    assert f8t.int8_lora_from_env(_model()) is None


def test_packed_base_is_rejected_without_decoding(geforce, monkeypatch):
    monkeypatch.setattr(f8t, "_single_cuda_device", _REAL_SINGLE_CUDA_DEVICE)

    class Packed(torch.nn.Linear):
        _unsloth_mxfp4_packed_linear = True

        def __getattribute__(self, name):
            if name == "weight" and object.__getattribute__(self, "__dict__").get("armed"):
                raise AssertionError("decoded a packed weight")
            return super().__getattribute__(name)

    model = _model()
    model.add_module("packed", Packed(16, 16, bias = False))
    model.packed.armed = True
    assert "16-bit" in f8t.int8_lora_auto_reason(model)


def _lora(dora):
    from peft import LoraConfig, get_peft_model
    from transformers import PretrainedConfig

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(hidden_size = 2048)
            self.q_proj = torch.nn.Linear(2048, 2048, bias = False, dtype = torch.bfloat16)

        def forward(self, x):
            return self.q_proj(x)

    return get_peft_model(
        Tiny().requires_grad_(False),
        LoraConfig(r = 4, target_modules = ["q_proj"], use_dora = dora),
    )


@pytest.mark.parametrize(
    "auto, dora, offload, converts",
    [
        (True, False, True, True),
        (
            True,
            True,
            True,
            False,
        ),  # DoRA reads the master on the GPU: int8 codes would only add memory
        (True, False, False, False),
        (False, True, True, True),  # UNSLOTH_LORA_BASE_INT8=1 still converts it
    ],
)
def test_auto_keeps_layers_whose_master_stays_on_gpu(monkeypatch, auto, dora, offload, converts):
    from unsloth.kernels import fp8_lora as FL

    monkeypatch.setattr(FL, "offload_supported", lambda: offload)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda m: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda m: None)
    model = _lora(dora)
    if auto:
        model.base_model.model._unsloth_int8_lora_auto = True
    converted = f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True)
    assert bool(converted) is converts


def test_auto_pick_marks_the_model(geforce):
    model = _model()
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE
    assert model._unsloth_int8_lora_auto is True
