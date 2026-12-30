# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Compressed-tensors layers that do not fit on the GPU must answer as if they did."""

import json
import os
import sys

import pytest
import torch

compressors = pytest.importorskip("compressed_tensors.compressors")
if not hasattr(compressors, "decompress_module"):
    pytest.skip("needs compressed-tensors 0.15", allow_module_level = True)
transformers = pytest.importorskip("transformers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import (  # noqa: E402
    _FP4,
    _FP8_ACT,
    _FP8_W,
    fp8_channel_tensors,
    nvfp4_tensors,
)

import unsloth  # noqa: E402, F401
from unsloth.models.loader_utils import _prepare_compressed_tensors_model  # noqa: E402

ONE_LAYER = dict.fromkeys(
    ("model.embed_tokens", "model.layers.0", "model.norm", "model.rotary_emb", "lm_head"), "cpu"
)
ONE_LAYER["model.layers.1"] = "disk"
FORMATS = {
    "fp8": "float-quantized",
    "nvfp4": "nvfp4-pack-quantized",
    "int8": "int-quantized",
    "int4": "pack-quantized",
}
INT = {
    kind: {
        "num_bits": bits,
        "type": "int",
        "strategy": strategy,
        "group_size": size,
        "symmetric": True,
        "dynamic": False,
    }
    for kind, bits, strategy, size in (("int8", 8, "channel", None), ("int4", 4, "group", 32))
}


def _int_tensors(weight, kind):
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    args = INT[kind]
    groups = weight.reshape(weight.shape[0], -1, args["group_size"] or weight.shape[1])
    scale = groups.abs().amax(-1) / (2 ** (args["num_bits"] - 1) - 1)
    scheme = QuantizationScheme(targets = ["Linear"], weights = QuantizationArgs(**args))
    compressor = BaseCompressor.get_value_from_registry(FORMATS[kind])
    return compressor.compress({"weight": weight, "weight_scale": scale}, scheme)


def _checkpoint(folder, kind):
    from safetensors.torch import save_file

    config = transformers.Qwen2Config(
        vocab_size = 96,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    tensors = {}
    for name, value in transformers.Qwen2ForCausalLM(config).state_dict().items():
        stem = name.removesuffix("weight")
        if not name.endswith("_proj.weight"):
            tensors[name] = value.contiguous().clone()
        elif kind == "fp8":
            tensors[name], tensors[f"{stem}weight_scale"] = fp8_channel_tensors(value)
        elif kind in INT:
            tensors.update({stem + k: v.contiguous() for k, v in _int_tensors(value, kind).items()})
        else:
            keys = ("weight_packed", "weight_scale", "weight_global_scale")
            tensors.update({stem + k: v.contiguous() for k, v in zip(keys, nvfp4_tensors(value))})
            tensors[f"{stem}input_global_scale"] = torch.ones(1)
    save_file(tensors, str(folder / "model.safetensors"), metadata = {"format": "pt"})
    form = FORMATS[kind]
    group = {"targets": ["Linear"], "format": form}
    if kind == "fp8":
        group.update(weights = _FP8_W, input_activations = _FP8_ACT)
    elif kind in INT:
        group.update(weights = INT[kind])
    else:
        group.update(
            weights = dict(_FP4, observer = "memoryless_minmax"),
            input_activations = dict(_FP4, dynamic = "local", observer = "static_minmax"),
        )
    saved = config.to_dict()
    saved["architectures"] = ["Qwen2ForCausalLM"]
    saved["quantization_config"] = {
        "config_groups": {"group_0": group},
        "format": form,
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    (folder / "config.json").write_text(json.dumps(saved))
    return str(folder)


def _load(path, dtype, **kwargs):
    return transformers.AutoModelForCausalLM.from_pretrained(path, dtype = dtype, **kwargs)


def _logits(model):
    _prepare_compressed_tensors_model(model)
    with torch.no_grad():
        return model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits.float()


def _is_an_ordinary_offloaded_layer(layer, dtype):
    module = layer.self_attn.q_proj
    weight = module._parameters["weight"]
    assert type(module._parameters) is dict and weight.device.type == "meta"
    assert weight.dtype == dtype and module._hf_hook.weights_map["weight"].dtype == dtype
    assert "weight_packed" not in module._parameters


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("kind", ["fp8", "nvfp4", "int4"])
def test_a_layer_on_disk_answers_like_one_in_memory(tmp_path, kind, dtype):
    if kind != "fp8" and int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("transformers 4 cannot load a packed layer to disk")
    if kind == "nvfp4" and dtype == torch.float16:
        pytest.skip("plain transformers unpacks NVFP4 to bf16 only")
    path = _checkpoint(tmp_path, kind)
    want = _logits(_load(path, dtype))
    model = _load(path, dtype, device_map = ONE_LAYER, offload_folder = str(tmp_path / "offload"))
    assert torch.equal(_logits(model), want)
    _is_an_ordinary_offloaded_layer(model.model.layers[1], dtype)
    assert model.hf_device_map["model.layers.1"] == "disk"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("kind", ["fp8", "nvfp4", "int4", "int8"])
def test_a_layer_in_host_memory_answers_like_one_on_the_card(tmp_path, kind, dtype):
    from accelerate import cpu_offload

    if kind == "nvfp4" and dtype == torch.float16:
        pytest.skip("plain transformers unpacks NVFP4 to bf16 only")
    path = _checkpoint(tmp_path, kind)
    want = _logits(_load(path, dtype))
    model = _load(path, dtype)
    cpu_offload(model.model.layers[1], execution_device = "cpu")
    assert torch.equal(_logits(model), want)
    _is_an_ordinary_offloaded_layer(model.model.layers[1], dtype)
