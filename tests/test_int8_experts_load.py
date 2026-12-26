# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""An INT8 checkpoint with one matrix per expert (`save_method = "int8"`) loads: transformers dropped the experts and stopped."""

import json

import pytest
import torch

pytest.importorskip("compressed_tensors")
transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("joined expert stacks are transformers 5", allow_module_level = True)

from safetensors.torch import load_file, save_file

import unsloth  # noqa: F401

WEIGHTS = dict(num_bits = 8, type = "int", symmetric = True, strategy = "channel", dynamic = False)
INPUTS = dict(num_bits = 8, type = "int", symmetric = True, strategy = "token", dynamic = True)


def _int8(name, weight):
    scale = weight.float().abs().amax(1, keepdim = True) / 127
    codes = (weight.float() / scale).round().clamp(-128, 127).to(torch.int8)
    return {name: codes, f"{name}_scale": scale.to(torch.bfloat16)}


@pytest.mark.parametrize("scheme_format", [None, "int-quantized"])
def test_int8_experts_are_joined(tmp_path, scheme_format):
    shared = dict(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2)
    config = transformers.Qwen3MoeConfig(
        **shared,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        moe_intermediate_size = 16,
        num_experts = 3,
        num_experts_per_tok = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(config).to(torch.bfloat16).eval()
    model.save_pretrained(tmp_path)
    tensors = {}
    for name, weight in load_file(tmp_path / "model.safetensors").items():
        packed = name.endswith("_proj.weight")
        tensors.update(_int8(name, weight) if packed else {name: weight})
    assert "model.layers.1.mlp.experts.2.down_proj.weight_scale" in tensors
    save_file(tensors, tmp_path / "model.safetensors", metadata = {"format": "pt"})
    group = dict(targets = ["Linear"], weights = WEIGHTS, input_activations = INPUTS)
    group |= {"format": scheme_format} if scheme_format else {}
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["quantization_config"] = dict(
        quant_method = "compressed-tensors",
        format = "int-quantized",
        quantization_status = "compressed",
        config_groups = {"group_0": group},
        ignore = ["lm_head", "model.layers.0.mlp.gate", "model.layers.1.mlp.gate"],
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))

    got, info = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    params, want = dict(got.named_parameters()), dict(model.named_parameters())
    for name in ("gate_up_proj", "down_proj"):
        name = f"model.layers.1.mlp.experts.{name}"
        assert params[name].dtype == torch.bfloat16
        torch.testing.assert_close(params[name], want[name], rtol = 0, atol = 2e-3)
    ids = torch.arange(1, 17)[None]
    with torch.no_grad():
        a, b = (x.eval()(input_ids = ids).logits.float().flatten() for x in (model, got))
    assert torch.nn.functional.cosine_similarity(a, b, dim = 0) > 0.99
