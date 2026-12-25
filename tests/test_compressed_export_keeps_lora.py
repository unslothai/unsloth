# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FP8 / FP4 / INT8 exports of a model that was trained in that very format keep a LoRA smaller than half a step."""

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")
safetensors = pytest.importorskip("safetensors.torch")

_ROOT = Path(__file__).resolve().parents[1] / "unsloth"


def _load(*parts):
    # By file path: importing the unsloth package needs an accelerator.
    spec = importlib.util.spec_from_file_location("_u_" + parts[-1][:-3], _ROOT.joinpath(*parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rounding = _load("models", "lora_rounding.py")
survival = _load("utils", "lora_quant_survival.py")


def _factors(
    base,
    size,
    name,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(8, base.shape[1], generator = g)
    B = torch.randn(base.shape[0], 8, generator = g)
    B *= size * base.norm() / (B @ A).norm()
    return {f"{name}.lora_A": A, f"{name}.lora_B": B}, B @ A


def _share(new, base, delta):
    return float(((new - base) * delta).sum() / delta.square().sum())


def _weight(rows = 64, cols = 512):
    return torch.randn(rows, cols, generator = torch.Generator().manual_seed(1)) * 0.02


def _torchao_linear(weight, kind):
    config = pytest.importorskip("torchao.quantization")
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias = False, dtype = torch.bfloat16)
    layer.weight.data = weight.to(torch.bfloat16)
    model = nn.Sequential(layer)
    try:
        config.quantize_(
            model,
            config.Float8WeightOnlyConfig()
            if kind == "fp8"
            else config.Int8WeightOnlyConfig(version = 2),
        )
    except Exception as error:
        pytest.skip(f"torchao {kind} is unavailable here: {error!r}")
    if not hasattr(model[0].weight, "qdata"):
        pytest.skip("this torchao keeps the codes elsewhere")
    return model


@pytest.mark.parametrize("on_grid", [True, False])
@pytest.mark.parametrize("kind", ["fp8", "int8"])
def test_torchao_export(tmp_path, kind, on_grid):
    base = _weight()
    if on_grid:
        base = _torchao_linear(base, kind)[0].weight.dequantize().float()
    factors, delta = _factors(base, 0.003, "0")
    safetensors.save_file(factors, tmp_path / "lora.safetensors")
    merged = (base + delta).to(torch.bfloat16)
    safetensors.save_file({"0.weight": merged}, tmp_path / "model.safetensors")
    model = _torchao_linear(merged, kind)
    today = model[0].weight.dequantize().float()
    done = rounding.keep_lora_in_torchao(model, str(tmp_path), str(tmp_path / "lora.safetensors"))
    new = model[0].weight.dequantize().float()
    if not on_grid:
        assert done == 0 and torch.equal(new, today)
        return
    if kind == "int8" and done == 0:
        pytest.skip("bfloat16 is too coarse for this int8 grid")
    assert done == 1
    assert _share(today, base, delta) < 0.6
    assert 0.9 < _share(new, base, delta) < 1.1


@pytest.mark.parametrize("noise", [0.0, 0.004])
def test_a_lora_that_scales_the_base_is_not_counted_twice(noise):
    base = torch.full((64, 512), 0.5)
    base[:, 0] = 1.0
    delta = base / 128 + _factors(base, noise, "a")[1]
    merged = base + delta
    scale = merged.abs().amax(1, keepdim = True) / 448
    new = rounding.round_merged_on_grid(
        merged, lambda i, j: delta[i:j], scale, rounding.FP8_GRID, "a"
    )
    if noise == 0:
        assert new is None
    else:
        assert 0.9 < _share(new, base, delta) < 1.1


def test_checkpoint_keys_with_older_prefixes():
    key = rounding._checkpoint_key
    layer = "layers.0.self_attn.q_proj"
    gemma3 = [
        f"language_model.model.{layer}.weight",
        f"vision_tower.vision_model.encoder.{layer}.weight",
    ]
    assert key(f"model.language_model.{layer}", gemma3) == gemma3[0]
    assert key(f"model.vision_tower.vision_model.encoder.{layer}", gemma3) == gemma3[1]
    assert (
        key(f"model.language_model.{layer}", [f"model.{layer}.weight"]) == f"model.{layer}.weight"
    )
    assert key(f"model.{layer}", [f"model.{layer}.weight", gemma3[0]]) == f"model.{layer}.weight"
    assert key(f"model.{layer}", [f"a.{layer}.weight", f"b.{layer}.weight"]) is None
    assert key("lm_head", ["other.lm_head.weight"]) is None


@pytest.mark.parametrize("offloaded", [False, True])
@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "MXFP4", "NVFP4"])
def test_compressed_tensors_export(tmp_path, scheme, offloaded, monkeypatch):
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.quantization import QuantizationScheme, preset_name_to_scheme
    from compressed_tensors.quantization.lifecycle.forward import fake_quantize

    child = _load("_compressed_quantize.py")
    if "FP4" in scheme:
        from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA
        monkeypatch.setattr(FP4_E2M1_DATA, "cast_to_fp4", staticmethod(child._cast_to_fp4))
    layout = preset_name_to_scheme(scheme, ["Linear"])
    args = layout.weights

    def quantizer(weight):
        amax, extra = weight.abs(), {}
        if scheme == "FP8_DYNAMIC":
            return amax.amax(1, keepdim = True) / 448, extra
        if scheme == "MXFP4":
            blocks = amax.reshape(len(weight), -1, 32).amax(-1)
            return torch.exp2(torch.floor(torch.log2(blocks)) - 2), extra
        extra["global_scale"] = 448 * 6 / amax.max().reshape(1)
        blocks = amax.reshape(len(weight), -1, 16).amax(-1) / 6 * extra["global_scale"]
        return blocks.to(torch.float8_e4m3fn).float(), extra

    def fake(weight, scale, extra):
        return fake_quantize(weight, scale, torch.zeros_like(scale), args, **extra)

    base = _weight()
    base = fake(base, *quantizer(base))
    factors, delta = _factors(base, 0.003, "proj")
    safetensors.save_file(factors, tmp_path / "lora.safetensors")
    model = nn.Module()
    model.proj = nn.Linear(base.shape[1], base.shape[0], bias = False, dtype = torch.bfloat16)
    model.proj.weight.data = (base + delta).to(torch.bfloat16)
    scale, extra = quantizer(model.proj.weight.data.float())
    model.proj.weight_scale = nn.Parameter(scale, requires_grad = False)
    if extra:
        model.proj.weight_global_scale = nn.Parameter(extra["global_scale"], requires_grad = False)
    model.proj.quantization_scheme = QuantizationScheme(targets = ["Linear"], weights = args)
    if offloaded:
        offload = pytest.importorskip("compressed_tensors.offload")
        offload.offload_module(model.proj, "cpu", "disk", offload_dir = str(tmp_path))

    today = fake(model.proj.weight.data.float(), scale, extra)
    assert child._keep_lora(model, str(tmp_path / "lora.safetensors")) == 1
    new = fake(model.proj.weight.data.float(), scale, extra)
    assert _share(today, base, delta) < 0.5
    assert 0.85 < _share(new, base, delta) < 1.1
    if offloaded:
        return
    # Weights that were never in this format keep round to nearest.
    model.proj.weight.data = (_weight() + delta).to(torch.bfloat16)
    before = model.proj.weight.data.clone()
    model.proj.weight_scale.data = quantizer(before.float())[0]
    assert child._keep_lora(model, str(tmp_path / "lora.safetensors")) == 0
    assert torch.equal(model.proj.weight.data, before)


def test_factors_are_written_under_the_merged_names(tmp_path):
    net = nn.ModuleDict({"q_proj": nn.Linear(16, 32, bias = False), "k_proj": nn.Linear(16, 32)})
    net = peft.get_peft_model(
        net, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], init_lora_weights = False)
    )
    assert survival.write_lora_factors(net, str(tmp_path / "lora.safetensors")) == 1
    saved = safetensors.load_file(tmp_path / "lora.safetensors")
    assert sorted(saved) == ["q_proj.lora_A", "q_proj.lora_B"]
    layer = net.base_model.model["q_proj"]
    torch.testing.assert_close(
        saved["q_proj.lora_B"] @ saved["q_proj.lora_A"], layer.get_delta_weight("default")
    )


@pytest.mark.parametrize("on_grid", [True, False])
def test_the_report_leaves_out_layers_that_are_kept(on_grid):
    net = nn.Sequential(nn.Linear(256, 64, bias = False, dtype = torch.bfloat16))
    weight = _weight(64, 256)
    if on_grid:
        weight = survival._quantize(weight, "fp8_channel", None)
    net[0].weight.data = weight.to(torch.bfloat16)
    net = peft.get_peft_model(
        net, peft.LoraConfig(r = 4, target_modules = ["0"], init_lora_weights = False)
    )
    layer = net.base_model.model[0]
    with torch.no_grad():
        layer.lora_B["default"].weight *= (
            0.003 * weight.norm() / layer.get_delta_weight("default").norm()
        )
    assert len(survival.lora_quant_survival(net, "FP8_DYNAMIC")) == 1
    kept = survival.lora_quant_survival(net, "FP8_DYNAMIC", keeps_on_grid = True)
    assert (kept is None) == on_grid


def _int4_layer(weight, size = 128):
    """A model with `weight` and the scales the quantizer gives it, and a function for the weights it then writes."""
    quantization = pytest.importorskip("compressed_tensors.quantization")
    from compressed_tensors.quantization.lifecycle.forward import fake_quantize
    from compressed_tensors.quantization.utils import calculate_qparams

    args = quantization.QuantizationArgs(
        num_bits = 4, type = "int", symmetric = True, strategy = "group", group_size = size
    )
    groups = weight.reshape(len(weight), -1, size)
    scale = calculate_qparams(groups.amin(-1), groups.amax(-1), args)[0].to(torch.bfloat16)
    model = nn.Module()
    model.proj = nn.Linear(weight.shape[1], len(weight), bias = False, dtype = torch.bfloat16)
    model.proj.weight.data = weight.to(torch.bfloat16)
    model.proj.weight_scale = nn.Parameter(scale, requires_grad = False)
    model.proj.quantization_scheme = quantization.QuantizationScheme(
        targets = ["Linear"], weights = args
    )

    def written():
        weight, scale = model.proj.weight.data.float(), model.proj.weight_scale.data.float()
        return fake_quantize(weight, scale, torch.zeros_like(scale), args)

    return model, written


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("size", [32, 128])
@pytest.mark.parametrize("lora", [0.0, 0.003])
def test_an_int4_export_keeps_the_scales_of_its_base(tmp_path, lora, size, dtype):
    child = _load("_compressed_quantize.py")
    weight = _weight()
    weight[48:] = 0
    first, written = _int4_layer(weight, size)
    base, scale = written(), first.proj.weight_scale.data
    factors, delta = _factors(base, lora, "proj")
    safetensors.save_file(factors, tmp_path / "lora.safetensors")
    merged = base.to(dtype)
    if lora:
        # A merge rounds a light LoRA by chance.
        merged = rounding.round_16bit(base + delta, rounding.sample_rows(base), dtype, "proj")
    model, written = _int4_layer(merged.float(), size)
    assert not torch.equal(model.proj.weight_scale.data, scale)
    child._keep_lora(model, str(tmp_path / "lora.safetensors") if lora else "")
    kept = (model.proj.weight_scale.data == scale)[:48].float().mean()
    if lora:
        assert kept > 0.9 and 0.85 < _share(written(), base, delta) < 1.15
    else:
        assert kept == 1 and torch.equal(written(), base)


def test_int4_scales_that_do_not_fit_stay_new():
    first, written = _int4_layer(_weight())
    base, scale = written(), first.proj.weight_scale.data
    delta = torch.zeros_like(base)
    delta[3, 5] = 20 * scale[3, 0].float()
    new = _int4_layer(base + delta)[0].proj.weight_scale.data
    merged = (base + delta).to(torch.bfloat16)
    kept = rounding.keep_int4_scales(merged, lambda i, j: delta[i:j], new)
    assert kept[3, 0] == new[3, 0] != scale[3, 0]
    assert (kept == scale).sum() == scale.numel() - 1
    # Weights that were never INT4, and an update without its factors (DoRA, full finetuning), which must not be rounded away.
    assert rounding.keep_int4_scales(_weight().to(torch.bfloat16), None, new) is None
    trained = (base + _factors(base, 0.003, "proj")[1]).to(torch.bfloat16)
    assert rounding.keep_int4_scales(trained, None, new) is None


@pytest.mark.parametrize("size", [32, 128, None])
def test_an_int4_export_keeps_the_groups_of_its_base(tmp_path, size, monkeypatch):
    child = _load("_compressed_quantize.py")
    model, written = _int4_layer(_weight(), size or 128)
    if size is not None:
        model.proj.weight.data = written().to(torch.bfloat16)
    seen = {}
    fake = types.ModuleType("llmcompressor.modifiers.quantization")
    fake.QuantizationModifier = lambda **recipe: seen.update(recipe)
    fake.oneshot = lambda **_: None
    for name in ("llmcompressor", "llmcompressor.modifiers", fake.__name__):
        monkeypatch.setitem(sys.modules, name, fake)
    monkeypatch.setattr(child, "_use_the_cpu_without_a_card", lambda: False)
    monkeypatch.setattr(child, "_from_pretrained", lambda *_: model)
    monkeypatch.setattr(child, "_keep_lora", lambda model, path: seen.update(path = path) or 0)
    model.save_pretrained = lambda out, **_: Path(out, "config.json").write_text(
        '{"quantization_config": {}}'
    )

    def export(scheme):
        seen.clear()
        names = "is_vlm trust_remote_code trust_remote_code_tokenizer needs_calibration or_cpu"
        args = dict.fromkeys(names.split(), False) | dict(lora = "", variant = "", scheme = scheme)
        child._export(argparse.Namespace(model = str(tmp_path), out = str(tmp_path / "out"), **args))
        assert seen["path"] == ""
        return seen

    groups = export("W4A16").get("config_groups")
    assert (groups and groups["group_0"].weights.group_size) == (32 if size == 32 else None)
    assert export("W8A16")["scheme"] == "W8A16"
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    assert export("W4A16")["scheme"] == "W4A16"
