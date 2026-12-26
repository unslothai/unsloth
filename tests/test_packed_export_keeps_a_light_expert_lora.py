# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A compressed export (NVFP4, MXFP8, ...) quantizes one weight per expert. The LoRA of a fused expert stack has to reach
it under those names, or a LoRA smaller than half a step is rounded away."""

import os

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.utils import lora_quant_survival as survival

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
safetensors = pytest.importorskip("safetensors.torch")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("fused expert stacks are transformers 5", allow_module_level = True)

SIZES = dict(
    vocab_size = 96,
    hidden_size = 64,
    intermediate_size = 128,
    moe_intermediate_size = 32,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 32,
    tie_word_embeddings = False,
)
MODELS = {
    "qwen3_moe": dict(num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1),
    "glm4_moe": dict(n_routed_experts = 4, num_experts_per_tok = 2, first_k_dense_replace = 0),
}


def _model(kind):
    config = transformers.AutoConfig.for_model(kind, **SIZES, **MODELS[kind])
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(config).float()


def _files(model, folder):
    model.save_pretrained(folder)
    return safetensors.load_file(os.path.join(folder, "model.safetensors"))


@pytest.mark.parametrize("stacks", [["gate_up_proj", "down_proj"], ["gate_up_proj"], ["down_proj"]])
@pytest.mark.parametrize("kind", list(MODELS))
def test_the_factors_of_every_expert_have_the_names_of_the_checkpoint(tmp_path, kind, stacks):
    model = _model(kind)
    experts = [m for n, m in model.named_modules() if n.endswith("mlp.experts")]
    if not experts or not all(hasattr(experts[0], stack) for stack in stacks):
        pytest.skip(f"this transformers has other stacks for {kind}")
    before = _files(model, tmp_path / "base")
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 12,
        target_modules = ["q_proj"],
        target_parameters = [f"mlp.experts.{stack}" for stack in stacks],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(model, config)
    path = str(tmp_path / "lora.safetensors")
    count = survival.write_lora_factors(model, path)
    factors = safetensors.load_file(path)
    after = _files(model.merge_and_unload(), tmp_path / "merged")
    assert before.keys() == after.keys()
    changed = {key for key in before if not torch.equal(before[key], after[key])}
    names = {key.removesuffix(".lora_A") for key in factors if key.endswith(".lora_A")}
    assert {f"{name}.weight" for name in names} == changed and len(names) == count
    assert sum(".experts." in name for name in names) == 2 * 4 * (
        2 * ("gate_up_proj" in stacks) + ("down_proj" in stacks)
    )
    for name in names:
        product = factors[f"{name}.lora_B"] @ factors[f"{name}.lora_A"]
        change = after[f"{name}.weight"] - before[f"{name}.weight"]
        torch.testing.assert_close(product, change, rtol = 1e-3, atol = 1e-5)


def test_a_stack_without_a_known_order_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(survival, "_expert_projections", lambda model, stack: None)
    config = peft.LoraConfig(
        r = 4,
        target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.down_proj"],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(_model("qwen3_moe"), config)
    assert survival.write_lora_factors(model, str(tmp_path / "lora.safetensors")) == 2


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_rounding_with_these_factors_keeps_the_lora(tmp_path, fmt):
    from unsloth.models import lora_rounding as rounding

    quantize = lambda w: survival._quantize(w, fmt, w.abs().amax())
    model = _model("qwen3_moe")
    stack = model.model.layers[0].mlp.experts.down_proj
    base = torch.stack([quantize(w) for w in stack.data])
    stack.data.copy_(base)
    config = peft.LoraConfig(
        r = 4,
        target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.down_proj"],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(model, config)
    wrapper = model.base_model.model.model.layers[0].mlp.experts
    ratio = 0.003 * base.norm() / wrapper.get_delta_weight("default").norm()
    wrapper.lora_B["default"].weight.data *= ratio
    delta = wrapper.get_delta_weight("default").detach()
    path = str(tmp_path / "lora.safetensors")
    survival.write_lora_factors(model, path)
    factors = safetensors.load_file(path)
    grid, block = (rounding.FP8_GRID, 32) if fmt == "mxfp8" else (rounding.FP4_GRID, 16)
    kept, nearest, total = 0.0, 0.0, delta.square().sum()
    for e, (weight, change) in enumerate(zip(base, delta)):
        amax = weight.view(len(weight), -1, block).abs().amax(-1, keepdim = True)
        if fmt == "mxfp8":
            scale = survival._pow2_scale(amax, 8)
        else:
            unit = weight.abs().amax() / (448 * 6)
            scale = survival._fp8(amax / 6 / unit) * unit
        scale = scale.expand(-1, -1, block).reshape(weight.shape)
        name = f"model.layers.0.mlp.experts.{e}.down_proj"
        A, B = factors[f"{name}.lora_A"], factors[f"{name}.lora_B"]
        merged = weight + change
        rounded = rounding.round_merged_on_grid(merged, lambda i, j: B[i:j] @ A, scale, grid, name)
        assert rounded is not None
        kept += ((rounded - weight) * change).sum()
        nearest += ((quantize(merged) - weight) * change).sum()
    assert nearest / total < 0.5
    assert 0.8 < kept / total < 1.2
