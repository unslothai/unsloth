# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Muse-Glimmer-1.5-30B-NVFP4: ModelOpt NVFP4 Linears beside MXFP8 Linears (one power of two per 32 weights) and an
NVFP4 embedding table, with every `weight_scale_2` stored as a list of one."""

import json
import os

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("unsloth_zoo.packed_experts")
if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("needs FP8 tensors", allow_module_level = True)

import transformers
from safetensors.torch import load_file, save_file

from unsloth.models import modelopt_nvfp4 as mo
from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

from .test_modelopt_nvfp4_mixed_precision import _nvfp4

TABLE = "model.embed_tokens"
MXFP8 = ("self_attn.o_proj", "mlp.down_proj")


def _mxfp8(weight):
    """Stored codes, E8M0 scales, and the values they stand for (from the format's definition, in float64)."""
    rows, cols = weight.shape
    blocks = weight.double().reshape(rows, -1, 32)
    exponent = torch.floor(torch.log2(blocks.abs().amax(-1) / 448)) + 1
    codes = (blocks / torch.exp2(exponent)[..., None]).float().to(torch.float8_e4m3fn)
    values = codes.double() * torch.exp2(exponent)[..., None]
    return (
        {"weight": codes.reshape(rows, cols), "weight_scale_inv": (exponent + 127).to(torch.uint8)},
        values.reshape(rows, cols).to(torch.bfloat16),
    )


@pytest.fixture
def checkpoint(tmp_path):
    config = transformers.LlamaConfig(
        vocab_size = 96,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    state, want, layers = {}, {}, {}
    for name, value in model.state_dict().items():
        module = name[: -len(".weight")]
        if value.dim() != 2:
            state[name] = value.contiguous()
            continue
        if module.endswith(MXFP8):
            tensors, want[name] = _mxfp8(value)
            layers[module] = {"quant_algo": "MXFP8", "group_size": 32}
        else:
            tensors, values = _nvfp4(value)
            want[name] = values.to(torch.bfloat16)
            tensors.pop("input_scale", None)
            tensors["weight_scale_2"] = tensors["weight_scale_2"].reshape(1)
            layers[module] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        state |= {f"{module}.{suffix}": t.contiguous() for suffix, t in tensors.items()}
    path = str(tmp_path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config.update(
        architectures = ["LlamaForCausalLM"],
        quantization_config = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": layers,
        },
    )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return path, want


def _load(path, **kwargs):
    config = transformers.AutoConfig.from_pretrained(path)
    flags = check_and_disable_bitsandbytes_loading(config, load_in_4bit = True, model_name = path)
    assert flags == (False, False, "compressed-tensors")
    return transformers.LlamaForCausalLM.from_pretrained(
        path, config = config, dtype = torch.bfloat16, output_loading_info = True, **kwargs
    )


def test_every_weight_is_the_checkpoints(checkpoint):
    path, want = checkpoint
    model, info = _load(path)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    packed = 0
    for name, value in want.items():
        module = model.get_submodule(name[: -len(".weight")])
        if "weight_packed" in module._parameters:
            from unsloth.kernels.nvfp4 import nvfp4_dequantize
            got = nvfp4_dequantize(
                module.weight_packed, module.weight_scale, module.weight_global_scale
            )
            packed += 1
        else:
            assert set(module._parameters) <= {"weight", "bias"}, name
            got = module.weight
            assert got.dtype == torch.bfloat16, name
        # The stored scale is inverted once for NVFP4: at most the last bit of the 16-bit value.
        off = (got.float() - value.float()).abs()
        exact = name.endswith(tuple(f"{m}.weight" for m in MXFP8))
        assert (off <= value.float().abs() * (0 if exact else 2**-7)).all(), name
    assert packed == len(want) - 1 - 2 * len(MXFP8)
    ids = torch.arange(8)[None]
    plain = transformers.LlamaForCausalLM(model.config).to(torch.bfloat16)
    plain.load_state_dict(want, strict = False)
    plain.model.norm.load_state_dict(model.model.norm.state_dict())
    for a, b in zip(plain.model.layers, model.model.layers):
        a.input_layernorm.load_state_dict(b.input_layernorm.state_dict())
        a.post_attention_layernorm.load_state_dict(b.post_attention_layernorm.state_dict())
    with torch.no_grad():
        assert torch.allclose(model(ids).logits.float(), plain(ids).logits.float(), atol = 2e-2)


def test_wrong_block_scales_stop(checkpoint):
    path, _ = checkpoint
    file = os.path.join(path, "model.safetensors")
    state = load_file(file)
    name = "model.layers.1.mlp.down_proj.weight_scale_inv"
    state[name] = state[name][:, :1].contiguous()
    save_file(state, file, metadata = {"format": "pt"})
    with pytest.raises(RuntimeError, match = "in MXFP8 with scales of shape"):
        _load(path)


def test_a_table_shared_with_the_output_layer_stops(checkpoint):
    path, _ = checkpoint
    file = os.path.join(path, "config.json")
    with open(file) as f:
        config = json.load(f)
    config["tie_word_embeddings"] = True
    with open(file, "w") as f:
        json.dump(config, f)
    with pytest.raises(RuntimeError, match = "embedding table .* in NVFP4"):
        _load(path)


def test_only_group_32_counts_as_mxfp8():
    layers = {"a": {"quant_algo": "NVFP4", "group_size": 16}}
    for size, known in ((32, True), (None, True), (16, False), (64, False)):
        layers["b"] = {"quant_algo": "MXFP8", "group_size": size}
        assert (mo._mixed_layers({"quantized_layers": layers}) is not None) == known
