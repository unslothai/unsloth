# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FP8 / NVFP4 layers that do not fit on the GPU must answer as if they did (compressed-tensors 0.15 to 0.18 did not)."""

import json
import os
import sys

import pytest
import torch

pytest.importorskip("compressed_tensors")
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
        else:
            keys = ("weight_packed", "weight_scale", "weight_global_scale")
            tensors.update({stem + k: v.contiguous() for k, v in zip(keys, nvfp4_tensors(value))})
            tensors[f"{stem}input_global_scale"] = torch.ones(1)
    save_file(tensors, str(folder / "model.safetensors"), metadata = {"format": "pt"})
    form = "float-quantized" if kind == "fp8" else "nvfp4-pack-quantized"
    group = {"targets": ["Linear"], "format": form}
    if kind == "fp8":
        group.update(weights = _FP8_W, input_activations = _FP8_ACT)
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


def _logits(path, **kwargs):
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16, **kwargs)
    _prepare_compressed_tensors_model(model)
    with torch.no_grad():
        return model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits.float()


@pytest.mark.parametrize("kind", ["fp8", "nvfp4"])
def test_a_layer_on_disk_answers_like_one_in_memory(tmp_path, kind):
    if kind == "nvfp4" and int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("transformers 4 cannot load a packed layer to disk")
    path = _checkpoint(tmp_path, kind)
    want = _logits(path)
    got = _logits(path, device_map = ONE_LAYER, offload_folder = str(tmp_path / "offload"))
    assert torch.equal(got, want)
