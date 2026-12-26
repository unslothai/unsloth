# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Muse-Spark NVFP4: a layer's experts are one packed tensor (`experts.gate_up_proj` with `_weight_scale`,
`_weight_scale_2`), the first layer's are 16-bit, and `modules_to_not_convert` names the Linears left in 16 bit."""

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

if not hasattr(transformers, "MuseSparkForConditionalGeneration"):
    pytest.skip("this transformers has no Muse-Spark", allow_module_level = True)

from unsloth_zoo.packed_experts import Nvfp4ExpertParam

from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

from .test_modelopt_nvfp4_mixed_precision import _nvfp4

E, H, I = 4, 64, 32


def _pack_stack(value, parts):
    """The stored tensors of a whole stack and its values; one `weight_scale_2` per expert and projection."""
    stored, values = {"": [], "_weight_scale": [], "_weight_scale_2": []}, []
    for expert in value:
        pieces = [_nvfp4(part) for part in expert.chunk(parts)]
        for name, out in stored.items():
            key = name[1:] or "weight"
            join = torch.stack if key == "weight_scale_2" else torch.cat
            out.append(join([tensors[key] for tensors, _ in pieces]))
        values.append(torch.cat([v for _, v in pieces]))
    stored = {name: torch.stack(out) for name, out in stored.items()}
    if parts == 1:
        stored["_weight_scale_2"] = stored["_weight_scale_2"].reshape(E)
    stored["_input_scale"] = torch.ones_like(stored["_weight_scale_2"])
    return stored, torch.stack(values)


@pytest.fixture
def checkpoint(tmp_path):
    text = dict(
        vocab_size = 96,
        hidden_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 32,
        moe_hidden_size = H,
        moe_intermediate_size = I,
        num_local_experts = E,
        num_experts_per_tok = 2,
        sliding_window = 32,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
    )
    vision = dict(hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1)
    vision |= dict(num_attention_heads = 2, layer_types = ["full_attention"])
    audio = dict(hidden_sizes = (8, 8, 8, 8), depths = (1, 1, 1, 1), out_hidden_size = 64)
    config = transformers.MuseSparkConfig(
        text_config = text,
        vision_config = vision,
        audio_config = audio,
        out_hidden_size = 128,
        projector_hidden_size = 32,
    )
    torch.manual_seed(0)
    model = transformers.MuseSparkForConditionalGeneration(config).to(torch.bfloat16)
    state, want = {}, {}
    for name, value in model.state_dict().items():
        if ".layers.1.mlp.experts." in name and name.endswith(("gate_up_proj", "down_proj")):
            stored, want[name] = _pack_stack(value, 2 if name.endswith("gate_up_proj") else 1)
            state |= {name + suffix: t.contiguous() for suffix, t in stored.items()}
        else:
            state[name] = want[name] = value.contiguous()
    assert len(state) == len(want) + 2 * 3
    path = str(tmp_path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    linears = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    config = model.config.to_dict()
    config.update(
        architectures = ["MuseSparkForConditionalGeneration"],
        quantization_config = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": ["layers.0.", "self_attn", "lm_head"],
            "modules_to_not_convert": linears + ["model.language_model.layers.0.mlp.experts"],
        },
    )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return path, want


def _load(path):
    config = transformers.AutoConfig.from_pretrained(path)
    check_and_disable_bitsandbytes_loading(config, load_in_4bit = True, model_name = path)
    return transformers.MuseSparkForConditionalGeneration.from_pretrained(
        path, config = config, dtype = torch.bfloat16, output_loading_info = True
    )


@pytest.mark.parametrize("packed", ["1", "0"])
def test_every_weight_is_the_checkpoints(checkpoint, monkeypatch, packed):
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS", packed)
    path, want = checkpoint
    model, info = _load(path)
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    kept = 0
    for name, value in want.items():
        got = model.get_parameter(name) if name in dict(model.named_parameters()) else None
        got = model.get_buffer(name) if got is None else got
        if isinstance(got, Nvfp4ExpertParam):
            got = got.dequantize(torch.float32)
            kept += 1
        off = (got.float() - value.float()).abs()
        assert (off <= value.float().abs() * 2**-7).all(), name
    assert kept == (2 if packed == "1" else 0)

    plain = transformers.MuseSparkForConditionalGeneration(model.config).to(torch.bfloat16)
    plain.load_state_dict(want)
    ids = torch.arange(8)[None]
    with torch.no_grad():
        got, right = model(ids).logits.float(), plain(ids).logits.float()
    assert torch.allclose(got, right, atol = 2e-2)


def test_a_saved_copy_holds_the_same_weights_in_16_bit(checkpoint, tmp_path):
    path, want = checkpoint
    model, _ = _load(path)
    saved = str(tmp_path / "saved")
    model.save_pretrained(saved)
    again, info = transformers.MuseSparkForConditionalGeneration.from_pretrained(
        saved, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    assert getattr(again.config, "quantization_config", None) is None
    got = again.state_dict()
    for name, value in want.items():
        off = (got[name].float() - value.float()).abs()
        assert (off <= value.float().abs() * 2**-7).all(), name


def test_scales_of_another_shape_are_not_guessed(checkpoint):
    path, _ = checkpoint
    file = os.path.join(path, "model.safetensors")
    state = load_file(file)
    name = "model.language_model.layers.1.mlp.experts.down_proj_weight_scale"
    state[name] = state[name][:, :1].contiguous()
    save_file(state, file, metadata = {"format": "pt"})
    with pytest.raises(RuntimeError):
        _load(path)
