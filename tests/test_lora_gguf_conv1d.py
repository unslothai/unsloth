# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A GPT-2 (Conv1D) LoRA exported as GGUF must add PEFT's update, run on save.py's helper without `import unsloth`."""

import ast
import contextlib
import json
import os
import pathlib
import sys
import types

import pytest
import torch

pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
from transformers.pytorch_utils import Conv1D

_SAVE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "save.py"
# llama.cpp's GPT2Model.modify_tensors transposes these (in, out) weights, and convert_lora_to_gguf.py's
# LoraTorchTensor turns that transpose of the pair (A, B) into (B.T, A.T).
_GPT2_TRANSPOSED = ("c_attn", "c_proj", "c_fc")


def _converter_input(monkeypatch):
    tree = ast.parse(_SAVE.read_text(encoding = "utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_lora_gguf_converter_input"
    )
    utils = types.ModuleType("unsloth.models._utils")
    utils._residual_lora_rows = lambda model, adapters: ()
    monkeypatch.setitem(sys.modules, "unsloth.models._utils", utils)
    namespace = {
        "__package__": "unsloth",
        "os": os,
        "RESIDUAL_INIT_LORA_WEIGHTS": (),
        "lora_saved_relative_to_original_base": lambda model: contextlib.nullcontext(False),
        "save_lora_to_custom_dir": None,
    }
    exec(compile(ast.Module([node], []), str(_SAVE), "exec"), namespace)
    return namespace["_lora_gguf_converter_input"]


def _trained(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    return model.eval()


def _gpt2(quantized):
    torch.manual_seed(0)
    config = GPT2Config(n_embd = 32, n_layer = 1, n_head = 2, n_positions = 16, vocab_size = 64)
    model = GPT2LMHeadModel(config)
    if quantized:
        # As bitsandbytes loads GPT-2: each Conv1D becomes an (out, in) Linear that keeps it as source_cls.
        for name, module in list(model.named_modules()):
            if isinstance(module, Conv1D):
                linear = torch.nn.Linear(*module.weight.shape)
                linear.weight.data = module.weight.data.T.clone()
                linear.source_cls = Conv1D
                model.set_submodule(name, linear)
    lora = LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = list(_GPT2_TRANSPOSED),
        fan_in_fan_out = not quantized,
    )
    return _trained(get_peft_model(model, lora))


def _export(model, tmp_path, monkeypatch):
    lora_dir, scratch_dir = tmp_path / "lora", tmp_path / "scratch"
    model.save_pretrained(str(lora_dir))
    scratch_dir.mkdir()
    return _converter_input(monkeypatch)(model, None, str(lora_dir), str(scratch_dir))


def _peft_deltas(model):
    # PEFT's update in the (out, in) frame of the base GGUF; a Conv1D (fan_in_fan_out) layer's delta is (in, out).
    deltas = {}
    with torch.no_grad():
        for name, module in model.named_modules():
            if "default" in getattr(module, "lora_A", {}):
                delta = module.get_delta_weight("default")
                deltas[name] = delta.T if module.fan_in_fan_out else delta
    return deltas


def _gguf_deltas(folder, transposed):
    # What llama.cpp adds: alpha / r * b @ a, after the converter's transpose of the listed layers.
    weights = load_file(os.path.join(folder, "adapter_model.safetensors"))
    with open(os.path.join(folder, "adapter_config.json"), encoding = "utf-8") as f:
        alpha = json.load(f)["lora_alpha"]
    deltas = {}
    for key, a in weights.items():
        if key.endswith(".lora_A.weight"):
            name = key[: -len(".lora_A.weight")]
            b = weights[name + ".lora_B.weight"]
            if name.rsplit(".", 1)[-1] in transposed:
                a, b = b.T, a.T
            deltas[name] = alpha / a.shape[0] * (b @ a)
    return deltas


def _assert_same(got, want):
    assert got.keys() == want.keys() and len(want) == 4
    for name in want:
        torch.testing.assert_close(
            got[name], want[name], atol = 1e-5, rtol = 1e-4, msg = lambda m: f"{name}: {m}"
        )


@pytest.mark.parametrize("quantized", (False, True), ids = ("conv1d", "bnb_conv1d"))
def test_conv1d_lora_lands_in_the_base_gguf_orientation(tmp_path, monkeypatch, quantized):
    # c_attn / c_fc / mlp.c_proj came out (in, out) and broke llama.cpp; the square attn.c_proj added W^T's update.
    model = _gpt2(quantized)
    folder = _export(model, tmp_path, monkeypatch)
    _assert_same(_gguf_deltas(folder, _GPT2_TRANSPOSED), _peft_deltas(model))


def test_linear_lora_is_handed_over_as_saved(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
    )
    lora = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["v_proj", "o_proj", "up_proj", "down_proj"]
    )
    model = _trained(get_peft_model(LlamaForCausalLM(config), lora))
    folder = _export(model, tmp_path, monkeypatch)
    assert folder == str(tmp_path / "lora")
    _assert_same(_gguf_deltas(folder, ()), _peft_deltas(model))
