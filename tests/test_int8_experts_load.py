# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""INT8 and block FP8 checkpoints with one matrix per expert (`save_method = "int8"`, `"fp8_block"`) load: transformers stopped."""

import json

import pytest
import torch

pytest.importorskip("compressed_tensors")
transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("joined expert stacks are transformers 5", allow_module_level = True)

from safetensors.torch import load_file, save_file

import unsloth  # noqa: F401
from unsloth.models import packed_expert_loader as loader

WEIGHTS = dict(num_bits = 8, type = "int", symmetric = True, strategy = "channel", dynamic = False)
INPUTS = dict(num_bits = 8, type = "int", symmetric = True, strategy = "token", dynamic = True)


def _int8(name, weight):
    scale = weight.float().abs().amax(1, keepdim = True) / 127
    codes = (weight.float() / scale).round().clamp(-128, 127).to(torch.int8)
    return {name: codes, f"{name}_scale": scale.to(torch.bfloat16)}


BLOCK = dict(num_bits = 8, type = "float", symmetric = True, strategy = "block", block_structure = [8, 8])
GROUPS = dict(
    num_bits = 8, type = "float", symmetric = True, strategy = "group", group_size = 8, dynamic = True
)


def _fp8_block(name, weight):
    blocks = weight.float().unflatten(1, (-1, 8)).unflatten(0, (-1, 8))
    scale = blocks.abs().amax((1, 3), keepdim = True) / 448
    codes = (blocks / scale).flatten(2).flatten(0, 1).to(torch.float8_e4m3fn)
    return {name: codes, f"{name}_scale": scale[:, 0, :, 0].to(torch.bfloat16)}


def _pack(
    tmp_path,
    weights,
    scheme_format,
    codes = _int8,
):
    tensors = {}
    for name, weight in weights.items():
        packed = name.endswith("_proj.weight")
        tensors.update(codes(name, weight) if packed else {name: weight})
    assert any(name.endswith("experts.2.down_proj.weight_scale") for name in tensors)
    save_file(tensors, tmp_path / "model.safetensors", metadata = {"format": "pt"})
    block = codes is _fp8_block
    group = dict(targets = ["Linear"], weights = WEIGHTS, input_activations = INPUTS)
    group |= dict(weights = BLOCK, input_activations = GROUPS) if block else {}
    group |= {"format": scheme_format} if scheme_format else {}
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["quantization_config"] = dict(
        quant_method = "compressed-tensors",
        format = "float-quantized" if block else "int-quantized",
        quantization_status = "compressed",
        config_groups = {"group_0": group},
        ignore = ["lm_head", "re:.*mlp.gate$", "re:.*visual.*"],
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))


def _load(auto_class, tmp_path):
    loader.install_packed_expert_loading()
    if loader._transformers_release() < (5, 13):
        with pytest.raises(loader._ExpertsWouldBeRandom, match = "drops the scales"):
            auto_class.from_pretrained(tmp_path, dtype = torch.bfloat16)
        return None
    model, info = auto_class.from_pretrained(
        tmp_path, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    return model


@pytest.mark.parametrize(
    "codes, scheme_format",
    [(_int8, None), (_int8, "int-quantized"), (_fp8_block, None), (_fp8_block, "float-quantized")],
)
def test_experts_are_joined(tmp_path, codes, scheme_format):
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
    _pack(tmp_path, load_file(tmp_path / "model.safetensors"), scheme_format, codes)
    got = _load(transformers.AutoModelForCausalLM, tmp_path)
    if got is None:
        return
    params, want = dict(got.named_parameters()), dict(model.named_parameters())
    for name in ("gate_up_proj", "down_proj"):
        name = f"model.layers.1.mlp.experts.{name}"
        assert params[name].dtype == torch.bfloat16
        torch.testing.assert_close(
            params[name], want[name], rtol = 0, atol = 2e-3 if codes is _int8 else 4e-3
        )
    ids = torch.arange(1, 17)[None]
    with torch.no_grad():
        a, b = (x.eval()(input_ids = ids).logits.float().flatten() for x in (model, got))
    assert torch.nn.functional.cosine_similarity(a, b, dim = 0) > 0.99


@pytest.mark.parametrize("codes", [_int8, _fp8_block])
def test_experts_are_joined_into_turned_stacks(tmp_path, codes):
    """unsloth_zoo keeps the stacks of Qwen3-VL-MoE turned, and transformers has no rule that joins them."""
    text = dict(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2)
    text |= dict(num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16)
    text |= dict(moe_intermediate_size = 24, num_experts = 3, num_experts_per_tok = 2)
    vision = dict(depth = 1, hidden_size = 32, intermediate_size = 32, num_heads = 2)
    vision |= dict(out_hidden_size = 32, deepstack_visual_indexes = [0])
    config = transformers.Qwen3VLMoeConfig(text_config = text, vision_config = vision)
    torch.manual_seed(0)
    model = transformers.Qwen3VLMoeForConditionalGeneration(config).to(torch.bfloat16)
    experts = [(n, m) for n, m in model.named_modules() if n.endswith("mlp.experts")]
    if any(loader._orientation(module) is None for _, module in experts):
        pytest.skip("this unsloth_zoo does not know the layout of these stacks")
    model.save_pretrained(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    for prefix, module in experts:
        turn = (lambda x: x.mT) if loader._orientation(module) else (lambda x: x)
        gate, up = turn(module.gate_up_proj.detach()).chunk(2, dim = 1)
        for proj, stack in dict(
            gate_proj = gate, up_proj = up, down_proj = turn(module.down_proj.detach())
        ).items():
            for index, weight in enumerate(stack):
                weights[f"{prefix}.{index}.{proj}.weight"] = weight.contiguous().clone()
        for name in [n for n in weights if n.startswith(prefix) and n.split(".")[-1] != "weight"]:
            del weights[name]
    _pack(tmp_path, weights, None, codes)
    got = _load(transformers.AutoModelForImageTextToText, tmp_path)
    if got is None:
        return
    got = dict(got.named_parameters())
    for prefix, module in experts:
        for name, want in module.named_parameters():
            torch.testing.assert_close(
                got[f"{prefix}.{name}"], want, rtol = 0, atol = 2e-3 if codes is _int8 else 4e-3
            )


@pytest.mark.parametrize(
    "scale, blocks",
    [
        ((2, 4), True),
        ((1, 4), True),
        ((2, 1), True),
        ((16, 4), True),
        ((16, 1), False),
        ((1, 32), False),
        ((1, 1), False),
        ((1,), False),
        ((), False),
    ],
)
def test_only_scales_per_block_are_decoded_here(scale, blocks):
    from unsloth.import_fixes import _scaled_in_blocks

    weight, scale = torch.zeros(16, 32), torch.ones(scale)
    assert _scaled_in_blocks([weight] * 3, [scale] * 3) is blocks
    assert _scaled_in_blocks(weight, scale) is blocks
    assert not _scaled_in_blocks(torch.stack([weight] * 3), torch.stack([scale] * 3))


def test_only_the_scales_of_decoded_experts_are_kept_back():
    from unsloth.import_fixes import _belongs_to_decoded

    keys = [f"experts.*.{p}.weight{s}" for p in ("gate_proj", "up_proj") for s in ("", "_scale")]
    keys.append("experts.*.gate_proj.bias")
    plain = {"experts.*.gate_proj.weight": None}
    kept_back = [key for key in keys if _belongs_to_decoded(key, plain, dict.fromkeys(keys))]
    assert kept_back == ["experts.*.gate_proj.weight_scale"]
