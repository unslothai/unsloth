# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""FP8 checkpoints with one tensor per expert, for a model whose experts transformers cannot join (Gemma 4 26B-A4B)."""

import json
import os
import sys

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("unsloth_zoo.packed_experts")
if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("needs FP8 tensors", allow_module_level = True)

import transformers
from safetensors.torch import save_file

from unsloth.models import packed_expert_loader as loader

if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("fused expert stacks are transformers 5", allow_module_level = True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import _FP8_ACT, _FP8_W, fp8_channel_tensors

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


def _write(model, path):
    model = model.to(torch.bfloat16)
    state, want = {}, {}
    for name, value in model.state_dict().items():
        head, _, stack = name.rpartition(".experts.")
        if stack not in ("gate_up_proj", "down_proj"):
            state[name] = value.contiguous()
            continue
        want[name] = torch.empty_like(value)
        projs = ("gate_proj", "up_proj") if stack == "gate_up_proj" else ("down_proj",)
        for e in range(E):
            values = []
            for proj, w in zip(projs, value[e].chunk(len(projs))):
                codes, scale = fp8_channel_tensors(w)
                key = f"{head}.experts.{e}.{proj}"
                state[f"{key}.weight"], state[f"{key}.weight_scale"] = codes, scale
                values.append((codes.float() * scale.float()).to(value.dtype))
            want[name][e] = torch.cat(values)
    assert want
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config["architectures"] = [type(model).__name__]
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "targets": ["re:.*experts\\.\\d+\\..*_proj$"],
                "weights": _FP8_W,
                "input_activations": _FP8_ACT,
                "format": "float-quantized",
            }
        },
        "format": "float-quantized",
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return want


def _load(model_class, path, **kwargs):
    loader.install_packed_expert_loading()
    return model_class.from_pretrained(
        path, dtype = torch.bfloat16, output_loading_info = True, **kwargs
    )


@pytest.mark.parametrize("packed", ["1", "0"])
def test_gemma4_fp8_experts_are_the_checkpoints(tmp_path, monkeypatch, packed):
    monkeypatch.setenv(loader.PACKED_EXPERTS_ENV, packed)
    source = _gemma4()
    want = _write(source, str(tmp_path))
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        if packed == "1":
            assert got.dtype == torch.uint8, name
            got = got.dequantize(torch.bfloat16)
        assert torch.equal(got, values), name
    logits = model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(logits).all()


def test_experts_transformers_can_join_have_their_scales(tmp_path, monkeypatch):
    source = _qwen3()
    want = _write(source, str(tmp_path))
    if loader._transformers_scales_experts():
        monkeypatch.setattr(
            loader, "_fill", lambda *args: pytest.fail("transformers joins these experts")
        )
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"], info["missing_keys"]
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        if got.dtype == torch.uint8:
            got = got.dequantize(torch.bfloat16)
        assert torch.allclose(got.float(), values.float(), rtol = 1e-2, atol = 1e-6), name
    logits = model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(logits).all()


def test_offloaded_experts_are_refused_instead_of_random(tmp_path):
    source = _gemma4()
    _write(source, str(tmp_path))
    device_map = {"model.layers.1": "disk", "": "cpu"}
    with pytest.raises(RuntimeError, match = "would be random"):
        _load(type(source), str(tmp_path), device_map = device_map, offload_folder = str(tmp_path))
