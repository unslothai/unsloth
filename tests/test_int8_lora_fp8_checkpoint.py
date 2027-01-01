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
    geforce.update(name = "NVIDIA RTX PRO 5000 Blackwell")
    assert "GeForce" in f8t.int8_lora_auto_reason(_fp8_model())
    geforce.update(name = "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert "FP8 checkpoint" in f8t.int8_lora_auto_reason(_fp8_model())
    # Data-center cards were measured on 16-bit bases, so a loaded FP8 checkpoint stays FP8.
    geforce.update(name = "NVIDIA L4", cap = (8, 9))
    assert "FP8 checkpoint" in f8t.int8_lora_auto_reason(_fp8_model())


def test_layers_offloaded_one_by_one_are_said_to_stay_fp8(geforce, monkeypatch, capsys):
    model = _fp8_model()
    model.__dict__["_unsloth_block_swap_per_block"] = True
    assert f8t.int8_lora_from_env(model) is None
    assert "stays in FP8. UNSLOTH_LORA_BASE_INT8=1 turns it on" in capsys.readouterr().out
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu = "current", device = None: None)
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE


def test_an_fp8_checkpoint_the_loader_dequantizes_is_said_to_train_in_16bit(geforce, capsys):
    model = _fp8_model()
    model.__dict__["_unsloth_block_swap_per_block"] = True
    recipe = f8t.int8_lora_from_env(model, fp8_to_16bit = True)
    f8t.fp8_checkpoint_kept_for_int8(model, recipe)
    out = capsys.readouterr().out
    assert recipe is None and all(m.weight.dtype == torch.bfloat16 for m in model)
    assert "training stays in 16 bit" in out and "dequantized to 16 bit" in out
    assert "stays in FP8" not in out


def test_both_loaders_tell_the_line_about_a_kept_fp8_checkpoint():
    import ast
    from pathlib import Path

    source = Path(f8t.__file__).with_name("loader.py").read_text(encoding = "utf-8")
    calls = [
        {k.arg: ast.unparse(k.value) for k in node.keywords}
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "int8_lora_from_env"
    ]
    assert len(calls) == 2
    assert all(c.get("fp8_to_16bit") == "fp8_kept_for_int8" for c in calls)


def test_the_notice_names_the_fp8_checkpoint_and_its_host_ram(geforce, monkeypatch, capsys):
    """It called an FP8 checkpoint "LoRA's frozen 16-bit base" and never named the copy in host RAM."""
    monkeypatch.setattr(f8t, "int8_lora_auto_reason", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        f8t, "_linear_master_bytes", lambda model, from_fp8 = False: 3 * GIB * from_fp8
    )
    assert f8t.int8_lora_from_env(_fp8_model()) == f8t.INT8_LORA_RECIPE
    out = capsys.readouterr().out
    assert "FP8 checkpoint does not stay FP8" in out and "about 3.0 GB" in out
    assert "UNSLOTH_LORA_BASE_INT8=0 with use_exact_model_name = True keeps FP8" in out

    plain = torch.nn.Sequential(torch.nn.Linear(256, 256, dtype = torch.bfloat16))
    plain.config = types.SimpleNamespace(hidden_size = 4096, dtype = torch.bfloat16)
    assert f8t.int8_lora_from_env(plain) == f8t.INT8_LORA_RECIPE
    out = capsys.readouterr().out
    assert "frozen 16-bit base runs in int8" in out and "FP8" not in out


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
    # A 64x64 checkpoint read on the default 128x128 grid would mispair block scales.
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
    assert f8t.int8_lora_auto_expected()
    geforce.update(name = "NVIDIA L40S", cap = (8, 9))
    assert not f8t.int8_lora_auto_expected()
    geforce.update(name = "NVIDIA RTX A6000", cap = (8, 6))
    assert not f8t.int8_lora_auto_expected()
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    assert f8t.int8_lora_auto_expected()


@pytest.fixture
def fp8_repo(monkeypatch):
    state = {
        "expected": True,
        "cap": (12, 0),
        "quant": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "hidden": 4096,
        "config_dtype": "bfloat16",
        "probes": [],
    }
    monkeypatch.delenv("UNSLOTH_USE_MODELSCOPE", raising = False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NVIDIA GeForce RTX 5090")
    monkeypatch.setattr(f8t, "int8_lora_auto_expected", lambda **kwargs: state["expected"])
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **k: (
            state["probes"].append(k),
            types.SimpleNamespace(
                quantization_config = state["quant"],
                hidden_size = state["hidden"],
                torch_dtype = state["config_dtype"],
            ),
        )[1],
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


def test_grouped_fp8_linear_keeps_the_fp8_base():
    # transformers' FP8GroupedLinear subclasses FP8Linear but runs block-diagonal matmuls.
    grouped = _FP8Linear(512, 256)
    grouped.n_groups = 2
    assert not f8t._fp8_block_linear(grouped)
    assert not f8t._fp8_base_convertible(_fp8_model(extra = grouped))


def test_fp8_experts_and_embeddings_keep_the_fp8_base():
    experts = torch.nn.Module()
    experts.gate_up_proj = torch.nn.Parameter(
        torch.zeros(4, 512, 256, dtype = torch.float8_e4m3fn), requires_grad = False
    )
    experts.gate_up_proj_scale_inv = torch.nn.Parameter(torch.ones(4, 4, 2), requires_grad = False)
    assert not f8t._fp8_base_convertible(_fp8_model(extra = experts))
    embedding = torch.nn.Embedding(16, 256)
    embedding.weight = torch.nn.Parameter(
        embedding.weight.data.to(torch.float8_e4m3fn), requires_grad = False
    )
    assert not f8t._fp8_base_convertible(_fp8_model(extra = embedding))
    assert f8t._fp8_base_convertible(_fp8_model(extra = torch.nn.Embedding(16, 256)))


def test_mapper_swap_follows_the_post_load_gates(fp8_repo, monkeypatch):
    keep = loader_utils._keep_fp8_checkpoint_for_int8
    fp8_repo["hidden"] = 1024
    assert not keep("unsloth/Qwen3-0.6B-FP8", "unsloth/Qwen3-0.6B")
    # ROCM_MIN_HIDDEN is wider, so a 2048-wide model keeps its 16-bit copy on AMD.
    from unsloth.kernels import int8_lora as i8

    fp8_repo["hidden"] = 2048
    monkeypatch.setattr(i8, "MIN_HIDDEN", 2048)
    monkeypatch.setattr(i8, "ROCM_MIN_HIDDEN", 2560)
    monkeypatch.setattr(i8, "is_rocm_torch", lambda _torch = None: True)
    assert not keep("unsloth/Qwen3-1.7B-FP8", "unsloth/Qwen3-1.7B")
    monkeypatch.setattr(i8, "is_rocm_torch", lambda _torch = None: False)
    assert keep("unsloth/Qwen3-1.7B-FP8", "unsloth/Qwen3-1.7B")
    fp8_repo["hidden"] = 4096
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", dtype = torch.bfloat16)
    assert keep(
        "unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", cache_dir = "/models", local_files_only = True
    )
    assert fp8_repo["probes"][-1]["cache_dir"] == "/models"
    assert fp8_repo["probes"][-1]["local_files_only"] is True
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", dtype = torch.float16)
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", dtype = "float32")
    fp8_repo["config_dtype"] = "float16"
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    fp8_repo["config_dtype"] = "bfloat16"
    for device_map in ("cpu", "balanced", "unsloth_balanced", {"a": 0, "b": 1}, {"": "cpu"}):
        assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = device_map)
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = {"": 0})
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = "sequential")
    # FastLanguageModel's untouched default becomes "unsloth" before this check.
    assert keep(
        "unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = loader_utils.UNSLOTH_DEVICE_MAP
    )
    # The capability is read on the GPU the model loads to (cuda:0 is current here).
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda index = None: (12, 0) if index in (0, None) else (8, 6),
    )
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = {"": 0})
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = {"": 1})
    # transformers would refuse the FP8 checkpoint on an sm_80 current GPU.
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda index = None: (9, 0) if index == 1 else (8, 0)
    )
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = {"": 1})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda index = None: (12, 0) if index in (0, None) else (8, 6),
    )
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = "cuda:1")
    # Without a host master the FP8 base is not converted.
    from unsloth.kernels import fp8_lora

    monkeypatch.setattr(fp8_lora, "offload_supported", lambda: False)
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", device_map = {"": 0})
    monkeypatch.setattr(fp8_lora, "offload_supported", lambda: True)
    monkeypatch.setenv("UNSLOTH_USE_MODELSCOPE", "1")
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")


def test_load_expectation_reads_the_target_gpu(geforce, monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda index = None: (12, 0) if index == 0 else (8, 0)
    )
    assert f8t.int8_lora_auto_expected(device = 0)
    assert not f8t.int8_lora_auto_expected(device = 1)
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: True)
    assert not f8t.int8_lora_auto_expected()


def _kept_model():
    from transformers import PretrainedConfig, PreTrainedModel

    class Tiny(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.a = _FP8Linear(256, 256)
            self.b = _FP8Linear(512, 256)

    config = PretrainedConfig()
    config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    config.torch_dtype = torch.bfloat16
    model = Tiny(config)
    model.is_quantized = True
    return model


def test_kept_checkpoint_goes_16bit_when_the_int8_base_stays_off():
    model = f8t.fp8_checkpoint_kept_for_int8(_kept_model(), None)
    assert type(model.a) is torch.nn.Linear and type(model.b) is torch.nn.Linear
    assert model.a.weight.dtype == torch.bfloat16 and model.b.weight.dtype == torch.bfloat16
    assert getattr(model.config, "quantization_config", None) is None
    assert model.is_quantized is False
    # A checkpoint the user loaded as FP8 is left alone.
    model = f8t.fp8_checkpoint_kept_for_int8(_kept_model(), f8t.INT8_LORA_RECIPE)
    assert f8t._fp8_block_linear(model.a)
    assert f8t._fp8_checkpoint_to_16bit(model) == 2
    other = _kept_model()
    assert f8t._fp8_checkpoint_to_16bit(other) == 0 and f8t._fp8_block_linear(other.a)
    # FP8 outside block Linears cannot go 16 bit here, so the checkpoint stays whole.
    moe = _kept_model()
    moe.experts = torch.nn.Module()
    moe.experts.down_proj = torch.nn.Parameter(
        torch.zeros(4, 256, 512, dtype = torch.float8_e4m3fn), requires_grad = False
    )
    model = f8t.fp8_checkpoint_kept_for_int8(moe, None)
    assert f8t._fp8_block_linear(model.a) and model.config.quantization_config is not None


def test_adapters_the_int8_base_refuses_get_the_16bit_base_before_peft():
    from peft import LoraConfig

    for config, qat in (
        (LoraConfig(use_dora = True), None),
        (LoraConfig(init_lora_weights = "pissa"), None),
        (LoraConfig(init_lora_weights = "olora"), None),
        (LoraConfig(), "int4"),
    ):
        model = f8t.fp8_checkpoint_kept_for_int8(_kept_model(), f8t.INT8_LORA_RECIPE)
        assert f8t.fp8_checkpoint_before_peft(model, config, qat) == 2
        assert type(model.a) is torch.nn.Linear
    model = f8t.fp8_checkpoint_kept_for_int8(_kept_model(), f8t.INT8_LORA_RECIPE)
    assert f8t.fp8_checkpoint_before_peft(model, LoraConfig(), None) == 0
    assert f8t._fp8_block_linear(model.a)


def test_partial_int8_conversion_of_a_kept_checkpoint_goes_16bit(monkeypatch):
    from peft import LoraConfig, inject_adapter_in_model

    model = _kept_model()
    model._unsloth_fp8_kept_for_int8 = True
    loader_utils._patch_peft_for_native_fp8(model)
    inject_adapter_in_model(LoraConfig(r = 8, target_modules = ["a"]), model)
    monkeypatch.setattr(f8t, "_int8_fp8_bases", lambda *a, **k: None)
    f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True)
    assert not f8t._fp8_block_linear(model.b) and model.b.weight.dtype == torch.bfloat16
    assert getattr(model.config, "quantization_config", None) is None


def test_the_layer_left_out_of_int8_goes_16bit(monkeypatch):
    from peft import LoraConfig, inject_adapter_in_model

    model = _kept_model()
    model._unsloth_fp8_kept_for_int8 = True
    loader_utils._patch_peft_for_native_fp8(model)
    inject_adapter_in_model(LoraConfig(r = 8, target_modules = ["a", "b"]), model)
    a, b = model.a.base_layer, model.b.base_layer
    monkeypatch.setattr(
        f8t, "_int8_fp8_bases", lambda *x, **k: {id(m): torch.bfloat16 for m in (a, b)}
    )
    monkeypatch.setattr(f8t, "int8_exact_linears", lambda model: frozenset({id(a)}))
    assert f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True) == ["b"]
    assert not f8t._fp8_block_linear(a) and a.weight.dtype == torch.bfloat16
    assert "_unsloth_fp8_lora" not in a.__dict__ and "_unsloth_fp8_lora" in b.__dict__


def test_lora_init_is_not_rounded_through_the_fp8_base():
    from peft import LoraConfig, inject_adapter_in_model

    model = _kept_model()
    loader_utils._patch_peft_for_native_fp8(model)
    torch.manual_seed(0)
    inject_adapter_in_model(LoraConfig(r = 8, target_modules = ["a"]), model)
    lora_a = model.a.lora_A["default"].weight
    assert lora_a.dtype == torch.float32
    assert lora_a.unique().numel() > 1000


def test_mapper_swap_follows_the_datacenter_cutoffs(fp8_repo, monkeypatch):
    keep = loader_utils._keep_fp8_checkpoint_for_int8
    state = {"name": "NVIDIA L4"}
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: state["name"])
    fp8_repo["cap"] = (8, 9)
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    # Off GeForce, only UNSLOTH_LORA_BASE_INT8=1 keeps the FP8 checkpoint.
    assert not keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B", fp8_lora = f8t.INT8_LORA_RECIPE)
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8")
    state["name"] = "NVIDIA GeForce RTX 4090"
    assert keep("unsloth/Qwen3-8B-FP8", "unsloth/Qwen3-8B")


@pytest.fixture
def fp8_hardware(monkeypatch):
    hardware = pytest.importorskip("torchao.float8.inference", exc_type = ImportError)
    for check in ("is_sm_at_least_89", "is_MI300"):  # quantizing itself runs on the CPU
        monkeypatch.setattr(hardware, check, lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    quant_api = pytest.importorskip("torchao.quantization.quant_api", exc_type = ImportError)
    for name in ("is_sm_at_least_89", "is_MI300", "is_MI350"):
        if hasattr(quant_api, name):
            monkeypatch.setattr(quant_api, name, lambda: True)


def _converted_model(mode, dtype = torch.bfloat16):
    """What load_in_fp8 makes of a 16-bit model: torchao Float8Tensor weights whose dtype reads as bfloat16."""
    pytest.importorskip("torchao.quantization", exc_type = ImportError)
    from torchao.quantization import quantize_

    model = torch.nn.Sequential(
        torch.nn.Linear(256, 256, bias = False, dtype = dtype),
        torch.nn.Linear(256, 512, bias = False, dtype = dtype),
    )
    quantize_(model, loader_utils._get_torchao_fp8_config(mode))
    if type(model[0].weight).__name__ != "Float8Tensor":
        pytest.skip("this torchao has no Float8Tensor")
    loader_utils._enable_float8_tensor_backward(model)
    model.config = types.SimpleNamespace(hidden_size = 4096, dtype = dtype)
    return model


@pytest.mark.parametrize("mode", ["row", "block"])
def test_a_model_load_in_fp8_converted_takes_the_int8_base(fp8_hardware, geforce, mode):
    model = _converted_model(mode)
    assert model[0].weight.dtype == torch.bfloat16
    assert f8t._loaded_base_kind(model) == "quantized"
    assert f8t._fp8_base_convertible(model)
    assert f8t.int8_lora_auto_reason(model) is None
    assert f8t._linear_master_bytes(model, from_fp8 = True) >= 2 * (256 * 256 + 512 * 256)
    geforce.update(name = "NVIDIA L4", cap = (8, 9))
    assert "FP8 checkpoint" in f8t.int8_lora_auto_reason(model)


@pytest.mark.parametrize("mode", ["row", "block"])
def test_a_converted_layer_becomes_a_plain_16bit_linear(fp8_hardware, mode):
    from unsloth.kernels import int8_lora

    layer = _converted_model(mode)[1]
    x = torch.randn(4, 256, dtype = torch.bfloat16)
    expected = layer.weight.dequantize().to(torch.bfloat16)
    assert "Float8Tensor" in int8_lora._fp8.eligible_base(layer)
    f8t._fp8_linear_to_16bit(layer, torch.bfloat16)
    assert type(layer.weight) is torch.nn.Parameter and not layer.weight.requires_grad
    assert "forward" not in layer.__dict__
    assert int8_lora._fp8.eligible_base(layer) is None
    torch.testing.assert_close(layer.weight.data, expected, rtol = 0, atol = 0)
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, expected))


def test_a_float8_tensor_outside_a_linear_keeps_the_fp8_base(fp8_hardware):
    model = _converted_model("row")
    holder = torch.nn.Module()
    holder.experts = torch.nn.Parameter(model[0].weight, requires_grad = False)
    model.append(holder)
    assert f8t._owns_fp8_tensor(holder)
    assert not f8t._fp8_base_convertible(model)
