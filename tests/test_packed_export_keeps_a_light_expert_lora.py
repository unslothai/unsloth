# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


OTHERS = {  # model type: (its config, whether the stacks hold their transposed weights)
    "gemma4_text": (
        dict(
            num_experts = 4,
            num_experts_per_tok = 2,
            enable_moe_block = True,
            hidden_size_per_layer_input = 0,
        ),
        False,
    ),
    "qwen4_moe_text": (dict(num_experts = 4, num_experts_per_tok = 2), False),
    "qwen4_exp_text": (dict(num_experts = 4, num_experts_per_tok = 2), False),
    "mixtral": (dict(num_local_experts = 4, num_experts_per_tok = 2, intermediate_size = 32), False),
    "gpt_oss": (dict(num_local_experts = 4, num_experts_per_tok = 2, intermediate_size = 32), True),
}


@pytest.mark.parametrize("kind", list(OTHERS))
def test_the_factors_fit_the_weights_llm_compressor_splits_a_stack_into(tmp_path, kind):
    """llm-compressor names split halves gate_proj/up_proj for every model and transposes some stacks."""
    options, transposed = OTHERS[kind]
    module = kind.removesuffix("_text")
    modeling = pytest.importorskip(f"transformers.models.{module}.modeling_{module}")
    cls = next(
        value
        for name, value in vars(modeling).items()
        if name.endswith("Experts")
        and isinstance(value, type)
        and value.__module__ == modeling.__name__
    )
    experts = cls(transformers.AutoConfig.for_model(kind, **(SIZES | options)))
    if not hasattr(experts, "gate_up_proj"):
        pytest.skip(f"this transformers has other stacks for {kind}")
    torch.manual_seed(0)
    for param in experts.parameters():
        param.data.normal_(0, 0.02)
    model = torch.nn.Module()
    model.experts, model.q_proj = experts, torch.nn.Linear(8, 8)
    before = {name: param.data.clone() for name, param in experts.named_parameters()}
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 12,
        target_modules = ["q_proj"],
        target_parameters = ["experts.gate_up_proj", "experts.down_proj"],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(model, config)
    path = str(tmp_path / "lora.safetensors")
    survival.write_lora_factors(model, path)
    factors = safetensors.load_file(path)
    merged = model.merge_and_unload().experts
    change = {
        name: getattr(merged, name).data - before[name] for name in ("gate_up_proj", "down_proj")
    }
    for e in range(4):
        both, down = (change[name][e] for name in ("gate_up_proj", "down_proj"))
        if transposed:
            both, down = both.T, down.T
        gate, up = both.chunk(2)
        for name, want in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
            got = factors[f"experts.{e}.{name}.lora_B"] @ factors[f"experts.{e}.{name}.lora_A"]
            torch.testing.assert_close(got, want, rtol = 1e-3, atol = 1e-5)
    assert len(factors) == 2 * (1 + 4 * 3)


def test_a_stack_of_unknown_layout_is_left_out(tmp_path, monkeypatch):
    packed = pytest.importorskip("unsloth_zoo.packed_experts")
    monkeypatch.setattr(packed, "stack_rows_are_transposed", lambda *args: None)
    config = peft.LoraConfig(
        r = 4,
        target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.down_proj"],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(_model("qwen3_moe"), config)
    assert survival.write_lora_factors(model, str(tmp_path / "lora.safetensors")) == 2


@pytest.mark.parametrize("layout", ["rank_major", "grouped_by_expert"])
def test_the_factors_follow_the_layout_the_merge_reads(tmp_path, monkeypatch, layout):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", layout)
    model = _model("qwen3_moe")
    config = peft.LoraConfig(
        r = 4,
        target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.down_proj"],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(model, config)
    model(input_ids = torch.arange(8)[None])
    wrapper = model.base_model.model.model.layers[0].mlp.experts
    delta = wrapper.get_delta_weight("default").detach()
    path = str(tmp_path / "lora.safetensors")
    survival.write_lora_factors(model, path)
    factors = safetensors.load_file(path)
    for e, want in enumerate(delta):
        name = f"model.layers.0.mlp.experts.{e}.down_proj"
        got = factors[f"{name}.lora_B"] @ factors[f"{name}.lora_A"]
        torch.testing.assert_close(got, want, rtol = 1e-3, atol = 1e-5)


DRAWS = 40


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
    path = str(tmp_path / "lora.safetensors")
    grid, block = (rounding.FP8_GRID, 32) if fmt == "mxfp8" else (rounding.FP4_GRID, 16)
    kept, nearest, total = 0.0, 0.0, 0.0
    # One LoRA on these tiny experts says little: rounding by chance keeps 0.6 to 1.3 of it, and all together 0.9.
    for draw in range(DRAWS):
        torch.manual_seed(draw)
        for part in (wrapper.lora_A, wrapper.lora_B):
            torch.nn.init.normal_(part["default"].weight)
        ratio = 0.003 * base.norm() / wrapper.get_delta_weight("default").norm()
        wrapper.lora_B["default"].weight.data *= ratio
        delta = wrapper.get_delta_weight("default").detach()
        survival.write_lora_factors(model, path)
        factors = safetensors.load_file(path)
        total += delta.square().sum()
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
            rounded = rounding.round_merged_on_grid(
                merged, lambda i, j: B[i:j] @ A, scale, grid, name
            )
            assert rounded is not None
            kept += ((rounded - weight) * change).sum()
            nearest += ((quantize(merged) - weight) * change).sum()
    assert nearest / total < 0.5
    assert 0.8 < kept / total < 1.2
