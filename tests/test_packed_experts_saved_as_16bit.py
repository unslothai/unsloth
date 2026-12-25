# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""save_pretrained of a model with packed experts, after merge_and_unload or without a LoRA: a plain 16-bit checkpoint
with one weight per expert. vLLM refuses other names (NVFP4) or answers wrongly without an error (MXFP8)."""

import json
import os
import sys

import pytest
import torch

import unsloth  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
packed = pytest.importorskip("test_packed_expert_loader")
peft = pytest.importorskip("peft")

IDS = torch.arange(12)[None]


def _merged(path, parameters):
    from unsloth.models.lora_merge import patch_peft_lora_merge
    from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4

    assert packed.pel.install_packed_expert_loading()
    patch_peft_lora_merge()
    model, info = packed._load(path)
    assert not info, info
    if not parameters:
        return model
    patch_peft_param_wrapper_mxfp4()
    model(IDS)  # compressed-tensors decodes the linear layers on the first call
    torch.manual_seed(3)
    config = peft.LoraConfig(
        r = 4,
        target_modules = ["q_proj"],
        target_parameters = parameters,
        init_lora_weights = False,
    )
    return peft.get_peft_model(model, config).merge_and_unload()


def _pack_attention(path):
    """The attention layers in NVFP4 too, as most released checkpoints have them."""
    from safetensors.torch import load_file, save_file

    file = os.path.join(path, "model.safetensors")
    state = load_file(file)
    for key in [k for k in state if "self_attn" in k and k.endswith("proj.weight")]:
        parts = packed._quantize(state.pop(key), "nvfp4")
        base = key.removesuffix("weight")
        state.update({base + k: v.contiguous().clone() for k, v in parts.items()})
    save_file(state, file, metadata = {"format": "pt"})
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    group = config["quantization_config"]["config_groups"]["group_0"]
    group["targets"] = [r"re:.*\.(gate|up|down|q|k|v|o)_proj$"]
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)


BOTH = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


@pytest.mark.parametrize("parameters", [BOTH, BOTH[1:], []], ids = ["both", "one", "no_lora"])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "mixed", "nvfp4_attention"])
def test_the_saved_model_is_plain_16bit(tmp_path, fmt, parameters):
    from safetensors.torch import load_file

    source, out = str(tmp_path), str(tmp_path / "out")
    if fmt == "mixed":
        packed._write_mixed_checkpoint(source)
    else:
        packed._write_checkpoint(source, fmt.removesuffix("_attention"))
    if fmt == "nvfp4_attention":
        _pack_attention(source)
    model = _merged(source, parameters)
    before = {k: type(p) for k, p in model.named_parameters()}
    quantized = model.config.quantization_config
    want = {
        k: p.dequantize(torch.bfloat16) if packed.pe.is_packed_expert_param(p) else p.detach()
        for k, p in model.named_parameters()
        if "experts" in k
    }
    model.save_pretrained(out)

    with open(os.path.join(out, "config.json")) as f:
        assert "quantization_config" not in json.load(f)
    state = load_file(os.path.join(out, "model.safetensors"))
    plain = packed.transformers.Qwen3MoeForCausalLM(packed._config()).to(torch.bfloat16)
    plain.save_pretrained(str(tmp_path / "plain"))
    names = load_file(str(tmp_path / "plain" / "model.safetensors"))
    assert state.keys() == names.keys()
    assert {v.dtype for v in state.values()} == {torch.bfloat16}

    again, info = packed._load(out)
    assert not info, info
    got = dict(again.named_parameters())
    for key, value in want.items():
        assert torch.equal(got[key], value), key

    # The model in memory is as it was.
    assert model.config.quantization_config is quantized
    assert {k: type(p) for k, p in model.named_parameters()} == before
    if parameters == BOTH:  # a stack that is still packed runs another kernel
        assert torch.equal(again(IDS).logits, model(IDS).logits)


def test_layers_that_cannot_be_decoded_stay_quantized(tmp_path, monkeypatch, capsys):
    from unsloth.models import quantized_base_export as export

    packed._write_checkpoint(str(tmp_path), "mxfp8")
    model = _merged(str(tmp_path), BOTH)

    def refuse(*args, **kwargs):
        raise RuntimeError("`x` is still quantized as torch.int8")

    monkeypatch.setattr(export, "dense_state_dict", refuse)
    model.save_pretrained(str(tmp_path / "out"))
    assert "vLLM may not read this" in capsys.readouterr().out
    with open(tmp_path / "out" / "config.json") as f:
        assert json.load(f)["quantization_config"]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_gguf_converter_gets_a_16bit_checkpoint(tmp_path, fmt):
    """llama.cpp's converter refuses both formats, so the loaded folder must not be handed to it as it is."""
    from unsloth.save import _gguf_reused_checkpoint_dir

    packed._write_checkpoint(str(tmp_path), fmt)
    assert _gguf_reused_checkpoint_dir(_merged(str(tmp_path), [])) is None


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_a_lora_checkpoint_is_the_adapter_alone(tmp_path, fmt):
    packed._write_checkpoint(str(tmp_path), fmt)
    model = _merged(str(tmp_path), [])
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], target_parameters = BOTH)
    peft.get_peft_model(model, config).save_pretrained(str(tmp_path / "out"))
    files = set(os.listdir(tmp_path / "out")) - {"README.md"}
    assert files == {"adapter_config.json", "adapter_model.safetensors"}
