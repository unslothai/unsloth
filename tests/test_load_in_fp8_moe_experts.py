# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""load_in_fp8 block-quantizes MoE experts only when the torchao float8 conversion ran."""

import types

import pytest

import unsloth.models.packed_expert_loader as loader

_TORCHAO_FP8 = {
    "quant_method": "torchao",
    "quant_type": {"default": {"_type": "Float8DynamicActivationFloat8WeightConfig"}},
}
_TORCHAO_INT4 = {
    "quant_method": "torchao",
    "quant_type": {"default": {"_type": "Int4WeightOnlyConfig"}},
}
_NVFP4 = {"quant_method": "modelopt", "quant_algo": "NVFP4"}


def _model(quant = None, on_text_config = False):
    config = types.SimpleNamespace(quantization_config = None)
    if on_text_config:
        config.text_config = types.SimpleNamespace(quantization_config = quant)
    else:
        config.quantization_config = quant
    return types.SimpleNamespace(config = config)


def _run(
    monkeypatch,
    model,
    env = None,
    reason = None,
    **kwargs,
):
    calls = []

    def quantize(
        model,
        fmt,
        summary = None,
    ):
        calls.append(fmt)
        return 2

    def env_format():
        value = (env or "").strip().lower()
        return None if value in ("", "0") else value

    zoo = types.SimpleNamespace(
        EXPERTS_QUANTIZE_FORMATS = ("nvfp4", "mxfp4", "nf4", "fp8_block"),
        experts_quantize_format = env_format,
        quantize_moe_expert_stacks = quantize,
    )
    monkeypatch.setattr(loader, "_zoo", lambda: zoo)
    monkeypatch.setattr(loader, "_expert_preloads", lambda model: [])
    monkeypatch.setattr(loader, "_restore_expert_preloads", lambda preloaded: None)
    monkeypatch.setattr(loader, "_fp8_experts_keep_16bit_reason", lambda pe, model: reason)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    if env is None:
        monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", env)
    count = loader.quantize_moe_experts_if_requested(model, **kwargs)
    return count, calls


@pytest.mark.parametrize("load_in_fp8", [True, "block"])
@pytest.mark.parametrize("on_text_config", [False, True])
def test_fp8_conversion_quantizes_experts_to_block_fp8(
    monkeypatch, capsys, load_in_fp8, on_text_config
):
    count, calls = _run(monkeypatch, _model(_TORCHAO_FP8, on_text_config), load_in_fp8 = load_in_fp8)
    assert (count, calls) == (2, ["fp8_block"])
    assert "FP8_BLOCK" in capsys.readouterr().out


@pytest.mark.parametrize("load_in_fp8", [False, None])
def test_without_load_in_fp8_nothing_changes(monkeypatch, load_in_fp8):
    assert _run(monkeypatch, _model(_TORCHAO_FP8), load_in_fp8 = load_in_fp8) == (0, [])
    assert _run(monkeypatch, _model(_TORCHAO_FP8)) == (0, [])


@pytest.mark.parametrize("quant", [None, _NVFP4, _TORCHAO_INT4])
def test_fp8_not_applied_leaves_experts_alone(monkeypatch, quant):
    assert _run(monkeypatch, _model(quant), load_in_fp8 = True) == (0, [])


@pytest.mark.parametrize(
    "env, want", [("0", []), ("nvfp4", ["nvfp4"]), ("fp8_block", ["fp8_block"])]
)
def test_env_variable_wins(monkeypatch, env, want):
    _, calls = _run(monkeypatch, _model(_TORCHAO_FP8), env = env, load_in_fp8 = True)
    assert calls == want


def test_full_finetuning_keeps_experts_16bit_quietly(monkeypatch, capsys):
    assert _run(monkeypatch, _model(_TORCHAO_FP8), load_in_fp8 = True, full_finetuning = True) == (
        0,
        [],
    )
    assert capsys.readouterr().out == ""


def _moe(quant = _TORCHAO_FP8, name = "gate_up_proj"):
    """2 MiB of fused experts beside a Linear layer."""
    import torch

    model = torch.nn.Module()
    model.config = _model(quant).config
    model.linear = torch.nn.Linear(4, 4)
    model.experts = torch.nn.Module()
    stack = torch.nn.Parameter(torch.zeros(4, 512, 512, dtype = torch.bfloat16))
    model.experts.register_parameter(name, stack)
    return model


@pytest.mark.parametrize("packs", [True, False])
def test_unmeasured_gpu_keeps_16bit_with_one_line(monkeypatch, capsys, packs):
    monkeypatch.setattr(loader, "_packed_by_4bit", lambda module: packs)
    count, calls = _run(monkeypatch, _moe(), reason = "not measured on sm90", load_in_fp8 = True)
    assert (count, calls) == (0, [])
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "keeps the routed experts in 16 bit" in out and "sm90" in out
    assert ("load_in_4bit = True" in out) is packs
    assert f"{'Or set' if packs else 'Set'} UNSLOTH_MOE_EXPERTS_QUANTIZE=fp8_block" in out
    _, calls = _run(
        monkeypatch, _model(_TORCHAO_FP8), env = "fp8_block", reason = "x", load_in_fp8 = True
    )
    assert calls == ["fp8_block"]


def test_experts_the_fp8_quantizer_does_not_know_are_named_too(monkeypatch, capsys):
    zoo = types.SimpleNamespace(
        EXPERTS_QUANTIZE_FORMATS = ("fp8_block",),
        experts_quantize_format = lambda: None,
        quantize_moe_expert_stacks = lambda model, fmt, summary = None: 0,
    )
    monkeypatch.setattr(loader, "_zoo", lambda: zoo)
    monkeypatch.setattr(loader, "_fp8_experts_keep_16bit_reason", lambda pe, model: None)
    monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    model = _moe(name = "up_proj")
    assert loader.quantize_moe_experts_if_requested(model, load_in_fp8 = True) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "in 16 bit" in out and "load_in_4bit" not in out
    # Without experts there is nothing to say.
    model.experts = None
    assert loader.quantize_moe_experts_if_requested(model, load_in_fp8 = True) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "family, name, packs",
    [
        ("gpt_oss", "GptOssExperts", True),
        ("llama4", "Llama4TextExperts", True),
        ("qwen3_moe", "Qwen3MoeExperts", True),
        ("jetmoe", "JetMoeParallelExperts", False),
        ("nemotron_h", "NemotronHExperts", False),
    ],
)
def test_the_4bit_hint_only_shows_where_4bit_packs_the_experts(family, name, packs):
    import importlib

    import torch
    from transformers import AutoConfig

    try:
        modeling = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        experts_class = getattr(modeling, name)
    except (ImportError, AttributeError):
        pytest.skip(f"this transformers has no {name}")
    with torch.device("meta"):
        args = (
            (4, 8, 8) if family == "jetmoe" else (AutoConfig.for_model(family).get_text_config(),)
        )
        model = torch.nn.Module()
        model.experts = experts_class(*args)
    note = loader.experts_in_16bit_note(model, "load_in_8bit = True")
    assert "in 16 bit" in note and ("load_in_4bit" in note) is packs


def _stacks_on(device):
    experts = types.SimpleNamespace(gate_up_proj = types.SimpleNamespace(device = device))
    return types.SimpleNamespace(
        iter_dense_expert_stacks = lambda model: iter([("layers.0.experts", experts)])
    )


def test_keep_16bit_reason_by_device(monkeypatch):
    torch = pytest.importorskip("torch")
    zoo_mod = pytest.importorskip("unsloth_zoo.temporary_patches.moe_fp8_grouped")
    empty = types.SimpleNamespace(iter_dense_expert_stacks = lambda model: iter(()))
    assert loader._fp8_experts_keep_16bit_reason(empty, None) is None
    assert "CUDA only" in loader._fp8_experts_keep_16bit_reason(
        _stacks_on(torch.device("cpu")), None
    )
    cuda = types.SimpleNamespace(type = "cuda")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(zoo_mod, "fp8_fused_enabled", lambda device: True)
    for capability, want in (
        ((8, 0), "sm80"),
        ((8, 9), "sm89"),
        ((9, 0), "sm90"),
        ((10, 0), "sm100"),
        ((12, 0), "sm120"),
    ):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device = None, c = capability: c
        )
        assert want in loader._fp8_experts_keep_16bit_reason(_stacks_on(cuda), None)
    assert loader._FP8_EXPERTS_MEASURED == ()  # FP8 experts are opt-in on every GPU for now.
    monkeypatch.setattr(loader, "_FP8_EXPERTS_MEASURED", ((12, 0),))
    for capability in loader._FP8_EXPERTS_MEASURED:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device = None, c = capability: c
        )
        assert loader._fp8_experts_keep_16bit_reason(_stacks_on(cuda), None) is None
        monkeypatch.setattr(zoo_mod, "fp8_fused_enabled", lambda device: False)
        assert "unavailable" in loader._fp8_experts_keep_16bit_reason(_stacks_on(cuda), None)
        monkeypatch.setattr(zoo_mod, "fp8_fused_enabled", lambda device: True)


def test_old_zoo_without_fp8_block_keeps_16bit(monkeypatch):
    zoo = types.SimpleNamespace(
        EXPERTS_QUANTIZE_FORMATS = ("nvfp4", "mxfp4", "nf4"),
        experts_quantize_format = lambda: None,
        quantize_moe_expert_stacks = lambda *a, **k: pytest.fail("must not quantize"),
    )
    monkeypatch.setattr(loader, "_zoo", lambda: zoo)
    monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    assert loader.quantize_moe_experts_if_requested(_model(_TORCHAO_FP8), load_in_fp8 = True) == 0


def test_end_to_end_with_zoo_quantizer(monkeypatch):
    torch = pytest.importorskip("torch")
    pe = pytest.importorskip("unsloth_zoo.packed_experts")
    if not hasattr(pe, "quantize_experts_fp8_block") or not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("unsloth_zoo without block-FP8 expert quantization")
    nn = torch.nn

    class Qwen3MoeExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts, self.hidden_dim, self.intermediate_dim = 4, 128, 64
            self.gate_up_proj = nn.Parameter(
                torch.randn(4, 128, 128).bfloat16() * 0.05, requires_grad = False
            )
            self.down_proj = nn.Parameter(
                torch.randn(4, 128, 64).bfloat16() * 0.05, requires_grad = False
            )

    model = nn.Module()
    model.experts = Qwen3MoeExperts()
    model.config = types.SimpleNamespace(quantization_config = _TORCHAO_FP8)
    monkeypatch.delenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", raising = False)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    monkeypatch.setattr(
        loader, "_fp8_experts_keep_16bit_reason", lambda pe, model: None
    )  # CPU stand-in
    dense = model.experts.gate_up_proj.detach().float().clone()
    assert loader.quantize_moe_experts_if_requested(model, load_in_fp8 = True) == 2
    param = model.experts.gate_up_proj
    assert type(param) is pe.Fp8BlockExpertParam and tuple(param.packed_block) == (128, 128)
    assert (param.dequantize(torch.float32) - dense).abs().max() <= dense.abs().max() * 2**-4
