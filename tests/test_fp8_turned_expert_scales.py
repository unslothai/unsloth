# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Qwen3-VL-MoE FP8 repos store fused expert stacks as (experts, in, out). transformers turns the weights while loading,
but not their scales: a load that keeps FP8 stopped, one that decodes gave experts without their scales."""

import json
import os

import pytest
import torch

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("needs FP8 tensors", allow_module_level = True)

import transformers
from safetensors.torch import load_file, save_file

import unsloth  # noqa: F401
from unsloth.models._fp8_turned_experts import install_fp8_turned_experts, turned_expert_sources
from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

try:
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    RULES = [
        turned_expert_sources(c) for c in get_checkpoint_conversion_mapping("qwen3_vl_moe") or []
    ]
except Exception:
    RULES = []
if not any(RULES):
    pytest.skip("this transformers does not turn Qwen3-VL-MoE's experts", allow_module_level = True)

E, H, I, BLOCK = 4, 512, 192, 128  # 192: the last block is not full


def _model():
    config = transformers.Qwen3VLMoeConfig(
        text_config = dict(
            vocab_size = 96,
            hidden_size = H,
            intermediate_size = 128,
            moe_intermediate_size = I,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            head_dim = 128,
            num_experts = E,
            num_experts_per_tok = 2,
            decoder_sparse_step = 1,
            mlp_only_layers = [],
            tie_word_embeddings = False,
            rope_scaling = {"rope_type": "default", "mrope_section": [24, 20, 20]},
        ),
        vision_config = dict(
            depth = 1,
            hidden_size = 32,
            intermediate_size = 32,
            num_heads = 2,
            out_hidden_size = H,
            deepstack_visual_indexes = [0],
        ),
        architectures = ["Qwen3VLMoeForConditionalGeneration"],
    )
    torch.manual_seed(0)
    return transformers.Qwen3VLMoeForConditionalGeneration(config).to(torch.bfloat16)


def _fp8(weight):
    """(codes, scale of every 128 x 128 block, the values they stand for) of one expert."""
    rows, cols = weight.shape
    scale = torch.empty(-(-rows // BLOCK), -(-cols // BLOCK))
    codes = torch.empty(rows, cols, dtype = torch.float8_e4m3fn)
    values = torch.empty(rows, cols)
    for r in range(scale.shape[0]):
        for c in range(scale.shape[1]):
            at = slice(r * BLOCK, (r + 1) * BLOCK), slice(c * BLOCK, (c + 1) * BLOCK)
            scale[r, c] = weight[at].float().abs().amax() / 448
            codes[at] = (weight[at].float() / scale[r, c]).to(torch.float8_e4m3fn)
            values[at] = codes[at].float() * scale[r, c]
    return codes, scale, values


@pytest.fixture
def checkpoint(tmp_path):
    """Experts in FP8 and in the repos' layout, everything else in 16 bit; and the experts' values."""
    model = _model()
    state, want, skip = {}, {}, set()
    for name, value in model.state_dict().items():
        if ".experts." not in name:
            state[name] = value.contiguous()
            if value.dim() == 2 and name.endswith(".weight"):
                skip.add(name[: -len(".weight")])
            continue
        # The repos' layout, whatever layout the model in memory has: (experts, in, out).
        inputs = H if name.endswith("gate_up_proj") else I
        stored = value if value.shape[1] == inputs else value.transpose(1, 2)
        assert stored.shape[1] == inputs
        parts = [_fp8(expert) for expert in stored]
        codes, scale, values = (torch.stack(p) for p in zip(*parts))
        state[name] = codes
        state[name + "_scale_inv"] = scale
        want[name] = values
    assert len(want) == 2
    path = str(tmp_path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [BLOCK, BLOCK],
        "ignored_layers": sorted(skip),
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return path, want


def _load(path, monkeypatch, decode, **kwargs):
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

    def no_gpu_check(self, *args, **kwargs):
        self.quantization_config.dequantize = decode

    monkeypatch.setattr(FineGrainedFP8HfQuantizer, "validate_environment", no_gpu_check)
    config = transformers.AutoConfig.from_pretrained(path)
    flags = check_and_disable_bitsandbytes_loading(
        config, load_in_4bit = bool(kwargs), model_name = path, verbose = False
    )
    assert flags[0] == bool(kwargs)
    return transformers.Qwen3VLMoeForConditionalGeneration.from_pretrained(
        path,
        config = config,
        dtype = torch.bfloat16,
        device_map = {"": "cpu"},
        output_loading_info = True,
        **kwargs,
    )


def _same_layout(values, shape):
    return values if tuple(values.shape) == tuple(shape) else values.transpose(1, 2)


def test_a_decoded_load_applies_the_scales(checkpoint, monkeypatch, tmp_path):
    path, want = checkpoint
    model, info = _load(path, monkeypatch, decode = True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    params = dict(model.named_parameters())
    for name, values in want.items():
        got = params[name]
        values = _same_layout(values, got.shape)
        assert torch.allclose(got.float(), values, rtol = 4e-3, atol = 1e-6), name
    # A save writes the model's own names, without scales.
    model.save_pretrained(str(tmp_path / "saved"))
    saved = load_file(str(tmp_path / "saved" / "model.safetensors"))
    assert {name for name in saved if ".experts." in name} == set(want)
    for name in want:
        assert torch.equal(saved[name], params[name]), name


@pytest.mark.parametrize("decode", [True, False])
def test_the_model_is_not_copied_with_the_quantizer(checkpoint, monkeypatch, decode):
    def copied(self, memo):
        raise AssertionError("the load deep-copied the model")

    monkeypatch.setattr(
        transformers.Qwen3VLMoeForConditionalGeneration, "__deepcopy__", copied, raising = False
    )
    _load(checkpoint[0], monkeypatch, decode = decode)


def test_a_kept_load_turns_the_scales(checkpoint, monkeypatch):
    path, want = checkpoint
    model, info = _load(path, monkeypatch, decode = False)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    params = dict(model.named_parameters())
    for name, values in want.items():
        codes, scale = params[name], params[name + "_scale_inv"]
        assert codes.dtype == torch.float8_e4m3fn
        assert tuple(scale.shape[1:]) == tuple(-(-n // BLOCK) for n in codes.shape[1:])
        grid = scale.float().repeat_interleave(BLOCK, 1)[:, : codes.shape[1]]
        got = codes.float() * grid.repeat_interleave(BLOCK, 2)[:, :, : codes.shape[2]]
        assert torch.allclose(got, _same_layout(values, got.shape), rtol = 1e-5, atol = 1e-7), name


def test_a_4bit_load_quantizes_the_scaled_values(checkpoint, monkeypatch):
    F = pytest.importorskip("bitsandbytes.functional")
    pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_bnb4bit")
    from unsloth.models.fp8_to_nf4 import fp8_to_nf4_unavailable_reason

    if fp8_to_nf4_unavailable_reason() is not None:
        pytest.skip(reason = f"no FP8 to 4-bit load here: {fp8_to_nf4_unavailable_reason()}")
    path, want = checkpoint
    monkeypatch.setenv("UNSLOTH_FP8_TO_NF4", "1")
    quantization_config = transformers.BitsAndBytesConfig(
        load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = torch.bfloat16
    )
    model, info = _load(path, monkeypatch, decode = False, quantization_config = quantization_config)
    assert not info["missing_keys"], info
    params = dict(model.named_parameters())
    for name, values in want.items():
        got = params[name]
        assert type(got).__name__ == "Params4bit", name
        got = F.dequantize_4bit(got.data, got.quant_state).float()
        best = min(
            ((got.reshape(v.shape) - v).norm() / v.norm()).item()
            for v in (values, values.transpose(1, 2))
        )
        assert best < 0.2, (name, best)


def test_a_square_scale_of_a_long_weight_is_not_guessed():
    from unsloth.models._fp8_turned_experts import _turn_scale_op
    class Model:
        shapes = {"experts.down_proj": (2, 200, 256), "experts.down_proj_scale_inv": (2, 2, 2)}

        def get_parameter(self, name):
            return torch.empty(self.shapes[name], device = "meta")

    with pytest.raises(RuntimeError, match = "cannot be told"):
        _turn_scale_op().convert(
            {"x": torch.ones(2, 2, 2)},
            ["x"],
            full_layer_name = "experts.down_proj_scale_inv",
            model = Model(),
        )


def test_installing_twice_changes_nothing():
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

    assert install_fp8_turned_experts()

    def hooks():
        return (
            FineGrainedFP8HfQuantizer._process_model_before_weight_loading,
            getattr(FineGrainedFP8HfQuantizer, "update_weight_conversions", None),
            transformers.modeling_utils.get_model_conversion_mapping,
        )

    first = hooks()
    assert install_fp8_turned_experts()
    assert hooks() == first
