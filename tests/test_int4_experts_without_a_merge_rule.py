# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Packed int4 checkpoints with one tensor per expert, for a model whose experts transformers cannot join (Gemma 4
26B-A4B AWQ): the experts found no place and started at random numbers, with a warning only."""

import json
import os

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("unsloth_zoo.packed_experts")

import transformers
from safetensors.torch import save_file

import unsloth  # noqa: F401
from unsloth.models import packed_expert_loader as loader
from unsloth.models.compressed_tensors_bnb import _transformers_supports_weight_converters
from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

if not _transformers_supports_weight_converters():
    pytest.skip("needs transformers' weight converters", allow_module_level = True)

E, H, I = 4, 64, 32
SIZES = dict(
    vocab_size = 96,
    hidden_size = H,
    intermediate_size = 64,
    moe_intermediate_size = I,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    head_dim = 32,
    tie_word_embeddings = False,
)
PROJS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}


def _gemma4():
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("this transformers has no Gemma 4")
    config = transformers.Gemma4TextConfig(
        **SIZES,
        num_experts = E,
        top_k_experts = 2,
        enable_moe_block = True,
        vocab_size_per_layer_input = 96,
        hidden_size_per_layer_input = 0,
    )
    return transformers.Gemma4ForCausalLM(config)


def _qwen3():
    config = transformers.Qwen3MoeConfig(**SIZES, num_experts = E, num_experts_per_tok = 2)
    return transformers.Qwen3MoeForCausalLM(config)


def _pack(codes):
    """8 codes in -8..7 per int32, the first in the lowest bits."""
    fields = (codes.reshape(codes.shape[0], -1, 8).long() + 8) << (4 * torch.arange(8))
    words = fields.sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def _write(model, path):
    """Every expert projection as int4 with one float16 scale per 32 columns; returns the values they stand for."""
    torch.manual_seed(0)
    model = model.to(torch.bfloat16)
    state, want = {}, {}
    for name, value in model.state_dict().items():
        head, _, stack = name.rpartition(".experts.")
        if stack not in PROJS:
            state[name] = value.contiguous()
            continue
        want[name] = torch.empty_like(value)
        for e in range(E):
            values = []
            for proj, w in zip(PROJS[stack], value[e].chunk(len(PROJS[stack]))):
                codes = torch.randint(-8, 8, w.shape)
                scale = (torch.rand(w.shape[0], w.shape[1] // 32) * 0.01 + 0.001).half()
                key = f"{head}.experts.{e}.{proj}"
                state[f"{key}.weight_packed"] = _pack(codes)
                state[f"{key}.weight_scale"] = scale
                state[f"{key}.weight_shape"] = torch.tensor(w.shape)
                values.append(codes.float() * scale.float().repeat_interleave(32, 1))
            want[name][e] = torch.cat(values).to(value.dtype)
    assert want
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config["architectures"] = [type(model).__name__]
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "targets": ["re:.*experts\\.\\d+\\..*_proj$"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": False,
                },
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            }
        },
        "format": "pack-quantized",
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return want


def _load(model_class, path, load_in_4bit):
    loader.install_packed_expert_loading()
    config = transformers.AutoConfig.from_pretrained(path)
    four, _, _ = check_and_disable_bitsandbytes_loading(
        config, load_in_4bit = load_in_4bit, model_name = path, verbose = False
    )
    assert four == load_in_4bit
    kwargs = {}
    if four:
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit = True,
            bnb_4bit_quant_type = "nf4",
            bnb_4bit_compute_dtype = torch.bfloat16,
        )
    return model_class.from_pretrained(
        path,
        config = config,
        dtype = torch.bfloat16,
        device_map = {"": "cpu"},
        output_loading_info = True,
        **kwargs,
    )


@pytest.mark.parametrize("make", [_gemma4, _qwen3])
def test_int4_experts_are_the_checkpoints(tmp_path, make):
    source = make()
    want = _write(source, str(tmp_path))
    model, info = _load(type(source), str(tmp_path), load_in_4bit = False)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        # The decoder multiplies in float16, the precision of the file's scales.
        assert torch.allclose(stacks[name].float(), values.float(), rtol = 1e-2, atol = 1e-6), name
        if make is _gemma4:
            assert stacks[name].dtype == torch.bfloat16, name
    assert torch.isfinite(model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits).all()


def test_int4_experts_are_requantized_to_4bit(tmp_path):
    F = pytest.importorskip("bitsandbytes.functional")
    pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_bnb4bit")

    source = _gemma4()
    want = _write(source, str(tmp_path))
    model, info = _load(type(source), str(tmp_path), load_in_4bit = True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        assert type(got).__name__ == "Params4bit", name
        got = F.dequantize_4bit(got.data, got.quant_state).reshape(values.shape).float()
        assert (got - values.float()).norm() < 0.2 * values.float().norm(), name


def test_a_saved_model_keeps_its_stacks(tmp_path):
    source = _gemma4()
    _write(source, str(tmp_path))
    model, _ = _load(type(source), str(tmp_path), load_in_4bit = False)
    left = [
        conv
        for conv in getattr(model, "_weight_conversions", None) or []
        if any("experts" in str(t) for t in getattr(conv, "_original_target_patterns", ()))
    ]
    assert not left


def test_other_checkpoints_get_no_rule():
    model = _gemma4()
    keys = [name for name, _ in model.named_parameters()]
    assert loader.expert_join_rules(model, [], keys) == []
