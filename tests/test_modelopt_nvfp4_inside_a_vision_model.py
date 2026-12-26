# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Nemotron-3.5-Super-VL NVFP4: a mixed ModelOpt export that spells its method "modelopt_mixed" and names the text
model's layers `language_model.backbone.*`, which transformers renames inside that part only."""

import json
import os

import pytest
import torch
import transformers
from safetensors.torch import save_file

pytest.importorskip("unsloth_zoo")

from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

E, H, I = 4, 64, 32


def _model():
    text = dict(
        model_type = "nemotron_h",
        vocab_size = 96,
        hidden_size = H,
        layers_block_type = ["attention", "moe"],
        num_hidden_layers = 2,
        intermediate_size = 64,
        moe_intermediate_size = I,
        moe_shared_expert_intermediate_size = I,
        n_routed_experts = E,
        num_experts_per_tok = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 32,
        tie_word_embeddings = False,
    )
    vision = dict(
        model_type = "radio",
        hidden_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        patch_size = 16,
        image_size = 32,
        max_img_size = 32,
        video_temporal_patch_size = 2,
    )
    config = transformers.NemotronH_Omni_Reasoning_V3_Config(
        text_config = text,
        vision_config = vision,
        projector_hidden_size = 32,
        vision_hidden_size = 32,
        architectures = ["NemotronH_Omni_Reasoning_V3"],
    )
    torch.manual_seed(0)
    return transformers.NemotronH_Omni_Reasoning_V3(config).to(torch.bfloat16)


@pytest.fixture
def checkpoint(tmp_path):
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("unsloth_zoo.packed_experts")
    if not hasattr(transformers, "NemotronH_Omni_Reasoning_V3"):
        pytest.skip(reason = "this transformers has no Nemotron-H Omni")
    from .test_modelopt_nvfp4_mixed_precision import _fp8_table, _nvfp4

    model = _model()
    state, want, layers = {}, {}, {}
    for name, value in model.state_dict().items():
        stored = name.replace("language_model.model.", "language_model.backbone.")
        head, _, last = name.rpartition(".")
        if ".mixer.experts." in name:
            stack = []
            for e in range(E):
                key = f"{stored.rpartition('.')[0]}.{e}.{last}"
                tensors, values = _nvfp4(value[e])
                state |= {f"{key}.{suffix}": t for suffix, t in tensors.items()}
                layers[key] = {"quant_algo": "NVFP4", "group_size": 16}
                stack.append(values)
            want[name] = torch.stack(stack)
        elif name.startswith("language_model.") and ".shared_experts." in name:
            key = stored.rpartition(".")[0]
            tensors, want[name] = _nvfp4(value)
            state |= {f"{key}.{suffix}": t for suffix, t in tensors.items()}
            layers[key] = {"quant_algo": "NVFP4", "group_size": 16}
        elif name.startswith("language_model.") and name.endswith(
            ("_proj.weight", "lm_head.weight")
        ):
            key = stored.rpartition(".")[0]
            state[stored], scale, want[name] = _fp8_table(value)
            state[f"{key}.weight_scale"] = scale.reshape(())
            layers[key] = {"quant_algo": "FP8"}
        else:
            state[stored] = value.contiguous()
    assert any("experts.up_proj" in n for n in want) and "language_model.lm_head.weight" in want
    path = str(tmp_path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config["quantization_config"] = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
        "ignore": ["language_model.backbone.embeddings"],
        "producer": {"name": "modelopt", "version": "0.37.0"},
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return path, want


def test_the_text_model_gets_the_checkpoints_weights(checkpoint):
    from unsloth_zoo.packed_experts import is_new_packed_expert_param

    path, want = checkpoint
    config = transformers.AutoConfig.from_pretrained(path)
    flags = check_and_disable_bitsandbytes_loading(config, load_in_4bit = True, model_name = path)
    assert flags == (False, False, "compressed-tensors")
    model, info = transformers.NemotronH_Omni_Reasoning_V3.from_pretrained(
        path, config = config, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"], info["missing_keys"]
    params = dict(model.named_parameters())
    packed = 0
    for name, values in want.items():
        if name in params:
            # Experts without a gate stay packed where unsloth_zoo runs them so.
            is_packed = is_new_packed_expert_param(params[name])
            got = params[name].dequantize(torch.bfloat16) if is_packed else params[name].data
            assert torch.equal(got, values.to(torch.bfloat16)), name
            continue
        packed += 1
        head = name[: -len(".weight")]
        assert head + ".weight_packed" in params, name
    assert packed
    logits = model(input_ids = torch.tensor([[1, 2, 3, 4]]), use_cache = False).logits
    assert torch.isfinite(logits).all()


def test_both_spellings_give_one_name():
    from unsloth.models.modelopt_nvfp4 import use_one_modelopt_name

    config = transformers.LlamaConfig()
    config.quantization_config = {"quant_method": "modelopt_mixed", "quant_algo": "MIXED_PRECISION"}
    assert use_one_modelopt_name(config) == "modelopt"
    assert config.quantization_config["quant_method"] == "modelopt"
