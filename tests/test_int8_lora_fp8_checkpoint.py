# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.models import float8_training as f8t
from unsloth.models import loader_utils

GIB = 1 << 30


class _FP8Linear(torch.nn.Linear):
    def __init__(
        self,
        out_features,
        in_features,
        block = 128,
    ):
        super().__init__(in_features, out_features, bias = False)
        weight = torch.randn(out_features, in_features) * 0.05
        rows, cols = -(-out_features // block), -(-in_features // block)
        scale = torch.rand(rows, cols) + 0.5
        expanded = scale.repeat_interleave(block, 0)[:out_features].repeat_interleave(block, 1)[
            :, :in_features
        ]
        self.weight = torch.nn.Parameter(
            (weight / expanded).to(torch.float8_e4m3fn), requires_grad = False
        )
        self.weight_scale_inv = torch.nn.Parameter(scale, requires_grad = False)
        self.activation_scale = None
        self.block_size = (block, block)


def _fp8_model(dtype = torch.bfloat16, extra = None):
    model = torch.nn.Sequential(_FP8Linear(256, 256), _FP8Linear(512, 256))
    if extra is not None:
        model.append(extra)
    model.config = types.SimpleNamespace(
        hidden_size = 4096, dtype = dtype, quantization_config = {"quant_method": "fp8"}
    )
    return model


@pytest.fixture
def geforce(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    state = {"name": "NVIDIA GeForce RTX 5090", "cap": (12, 0)}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: state["name"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: False)
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu = "current", device = None: None)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: 24 * GIB, raising = False)
    monkeypatch.setattr(
        f8t,
        "_load_fp8_lora_kernels",
        lambda: types.SimpleNamespace(offload_supported = lambda: True),
    )
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available = 64 * GIB))
    return state


def test_block_fp8_base_is_convertible():
    assert f8t._fp8_base_convertible(_fp8_model())
    assert not f8t._fp8_base_convertible(_fp8_model(dtype = torch.float16))
    plain = torch.nn.Sequential(torch.nn.Linear(256, 256, dtype = torch.bfloat16))
    plain.config = types.SimpleNamespace(dtype = torch.bfloat16)
    assert not f8t._fp8_base_convertible(plain)


def test_other_quantized_layers_keep_the_fp8_base():
    bnb = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
    bnb.weight.quant_state = object()
    assert not f8t._fp8_base_convertible(_fp8_model(extra = bnb))
    per_tensor = _FP8Linear(256, 256)
    per_tensor.weight_scale_inv = torch.nn.Parameter(torch.ones(1, 1), requires_grad = False)
    assert not f8t._fp8_base_convertible(_fp8_model(extra = per_tensor))


def test_auto_reason_takes_a_block_fp8_base(geforce):
    assert f8t.int8_lora_auto_reason(_fp8_model()) is None
    assert f8t.int8_lora_auto_reason(_fp8_model(dtype = torch.float16)) == (
        "the base is not a 16-bit model"
    )
    geforce.update(name = "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert "GeForce" in f8t.int8_lora_auto_reason(_fp8_model())


def test_fp8_sizes_count_the_16bit_master_and_the_transient_copy():
    model = _fp8_model()
    assert f8t._linear_master_bytes(model) == 0
    assert f8t._linear_master_bytes(model, from_fp8 = True) == 2 * (256 * 256 + 512 * 256)
    N, K = 512, 256
    assert f8t._int8_attach_peak_bytes(model, from_fp8 = True) == 3 * N * K + 16 * N * K


def test_layer_conversion_dequantizes_in_place():
    layer = _FP8Linear(256, 384)
    expected = (
        layer.weight.float()
        * layer.weight_scale_inv.repeat_interleave(128, 0)[:256].repeat_interleave(128, 1)[:, :384]
    ).to(torch.bfloat16)
    f8t._fp8_linear_to_16bit(layer, torch.bfloat16)
    assert type(layer) is torch.nn.Linear
    assert layer.weight.dtype == torch.bfloat16 and not layer.weight.requires_grad
    assert "weight_scale_inv" not in dict(layer.named_parameters())
    assert getattr(layer, "weight_scale_inv", None) is None
    torch.testing.assert_close(layer.weight.data, expected)


def test_layer_conversion_uses_the_layer_block_size():
    # A 64x64 checkpoint read on the default 128x128 grid would pair most blocks with the wrong scale.
    layer = _FP8Linear(256, 384, block = 64)
    expected = (
        layer.weight.float()
        * layer.weight_scale_inv.repeat_interleave(64, 0).repeat_interleave(64, 1)
    ).to(torch.bfloat16)
    f8t._fp8_linear_to_16bit(layer, torch.bfloat16)
    torch.testing.assert_close(layer.weight.data, expected)


def test_quantization_config_is_dropped_after_conversion():
    from transformers import PretrainedConfig, PreTrainedModel

    class Tiny(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.proj = torch.nn.Linear(4, 4)

    config = PretrainedConfig()
    config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    model = Tiny(config)
    model.is_quantized = True
    f8t._drop_fp8_quantization_config(model)
    assert getattr(model.config, "quantization_config", None) is None
    assert model.is_quantized is False


def test_load_expectation_follows_the_auto_gates(geforce, monkeypatch):
    assert f8t.int8_lora_auto_expected()
    assert not f8t.int8_lora_auto_expected(full_finetuning = True)
    assert not f8t.int8_lora_auto_expected(qat_scheme = "fp8-int4")
    assert not f8t.int8_lora_auto_expected(fast_inference = True)
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "0")
    assert not f8t.int8_lora_auto_expected()
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8")
    geforce.update(name = "NVIDIA L4", cap = (8, 9))
    assert not f8t.int8_lora_auto_expected()
    # An explicit request runs on any card the int8 kernels support.
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    assert f8t.int8_lora_auto_expected()


@pytest.fixture
def fp8_repo(monkeypatch):
    state = {
        "expected": True,
        "cap": (12, 0),
        "quant": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(f8t, "int8_lora_auto_expected", lambda **kwargs: state["expected"])
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **k: types.SimpleNamespace(quantization_config = state["quant"]),
    )
    return state


def test_mapper_swap_to_16bit_is_undone_only_for_the_int8_base(fp8_repo):
    keep = loader_utils._keep_fp8_checkpoint_for_int8
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    assert keep("unsloth/Qwen3-4B-FP8", "unsloth/Qwen3-4B")
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B-FP8")
    assert not keep("unsloth/Qwen3-8B", "unsloth/Qwen3-8B-unsloth-bnb-4bit")
    fp8_repo["expected"] = False
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    fp8_repo["expected"] = True
    # An explicit FP8 LoRA recipe takes no FP8Linear base; the int8 recipe converts them.
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", fp8_lora = f8t.FP8_LORA_RECIPE)
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", fp8_lora = f8t.INT8_LORA_RECIPE)
    fp8_repo["cap"] = (8, 6)
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    fp8_repo["cap"] = (8, 9)
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    fp8_repo["quant"] = {"quant_method": "fp8"}
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    fp8_repo["quant"] = {"quant_method": "compressed-tensors"}
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")


def test_mapper_still_swaps_the_fp8_repo_name():
    from unsloth.models.mapper import MAP_TO_UNSLOTH_16bit
    assert MAP_TO_UNSLOTH_16bit["unsloth/qwen3-8b-fp8"] == "unsloth/Qwen3-8B"
