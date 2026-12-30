# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""exclude_modules keeps LoRA off the stacked expert weights that Unsloth finds, as off any other layer."""

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models.llama as llama_module
import unsloth.models.vision as vision_module
from peft import get_peft_model
from unsloth.models.llama import FastLlamaModel
from unsloth.models.vision import FastBaseModel

LOADERS = {"llama": (llama_module, FastLlamaModel), "vision": (vision_module, FastBaseModel)}
SEVEN = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tiny(kind):
    from transformers import GptOssConfig, GptOssForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    common = dict(
        vocab_size = 64,
        hidden_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts_per_tok = 2,
    )
    torch.manual_seed(0)
    if kind == "gpt_oss":
        config = GptOssConfig(**common, intermediate_size = 32, num_local_experts = 4, pad_token_id = 0)
        model = GptOssForCausalLM(config)
    else:
        config = Qwen3MoeConfig(
            **common, intermediate_size = 32, moe_intermediate_size = 8, num_experts = 4
        )
        model = Qwen3MoeForCausalLM(config)
        if not hasattr(model.model.layers[0].mlp.experts, "gate_up_proj") and not hasattr(
            model.model.layers[0].mlp.experts, "down_proj"
        ):
            pytest.skip(reason = "this transformers keeps Qwen3-MoE experts as Linear layers")
    model.max_seq_length = 64
    model._saved_temp_tokenizer = None
    return model


class _Captured(Exception):
    pass


def _trained(monkeypatch, loader, kind, **kwargs):
    """Layer and part of every LoRA weight that gets a gradient."""

    def capture(model, lora_config, *args, **kw):
        raise _Captured(model, lora_config)

    module, cls = LOADERS[loader]
    monkeypatch.setattr(module, "_get_peft_model", capture)
    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    with pytest.raises(_Captured) as info:
        cls.get_peft_model(_tiny(kind), r = 4, use_gradient_checkpointing = False, **kwargs)
    model = get_peft_model(_tiny(kind), info.value.args[1])
    ids = torch.randint(1, 64, (2, 16), generator = torch.Generator().manual_seed(0))
    model(input_ids = ids, labels = ids).loss.backward()
    return {
        (
            int(name.split(".layers.")[1].split(".")[0]),
            "attention" if ".self_attn." in name else "experts",
        )
        for name, p in model.named_parameters()
        if p.grad is not None
    }


@pytest.mark.parametrize("kind", ["gpt_oss", "qwen3_moe"])
@pytest.mark.parametrize("loader", ["llama", "vision"])
@pytest.mark.parametrize(
    "target_modules", [SEVEN, r".*\.(?:" + "|".join(SEVEN) + ")", "all-linear"]
)
def test_an_excluded_layer_has_no_expert_lora(monkeypatch, kind, loader, target_modules):
    both = {(layer, part) for layer in (0, 1, 2) for part in ("experts", "attention")}
    common = dict(target_modules = target_modules)
    whole = _trained(monkeypatch, loader, kind, **common)
    assert {(layer, "attention") for layer in (0, 1, 2)} <= whole <= both
    out = _trained(monkeypatch, loader, kind, **common, exclude_modules = r".*\.layers\.[01]\..*")
    assert out == {(layer, part) for layer, part in whole if layer == 2}


@pytest.mark.parametrize("kind", ["gpt_oss", "qwen3_moe"])
@pytest.mark.parametrize("loader", ["llama", "vision"])
@pytest.mark.parametrize(
    "exclude, layers",
    [
        (["model.layers.0.mlp.experts"], {1, 2}),
        (["layers.0.mlp.experts", "layers.2.mlp.experts"], {1}),
        (["experts"], set()),
        (r".*\.mlp\..*", set()),
        (["router", "lm_head"], {0, 1, 2}),
    ],
)
def test_expert_stacks_left_out_by_name(monkeypatch, kind, loader, exclude, layers):
    out = _trained(monkeypatch, loader, kind, target_modules = SEVEN, exclude_modules = exclude)
    assert {layer for layer, part in out if part == "experts"} == layers
    assert {layer for layer, part in out if part == "attention"} == {0, 1, 2}


def test_weights_the_caller_names_stay_as_they_are():
    from unsloth.models._moe_lora_dropout import drop_blocked_expert_targets

    names = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    drop = lambda exclude, **kw: drop_blocked_expert_targets(
        _tiny("gpt_oss"), SEVEN, names, {"exclude_modules": exclude}, **kw
    )
    assert drop(["experts"]) == (SEVEN, None)
    assert drop(["experts"], user_given = True) == (SEVEN, names)
    # An exclusion that names no expert keeps the short names, which the saved adapter then carries.
    assert drop(["q_proj"]) == (SEVEN, names)
    assert drop(["down_proj"]) == (SEVEN, names[:1])
    # One half of a merged weight cannot be left out alone; both halves leave it out.
    assert drop(["gate_proj", "down_proj"]) == (SEVEN, names[:1])
    for exclude in (
        ["gate_proj", "up_proj", "down_proj"],
        {"w1", "w2", "w3"},
        r".*\.(?:gate|up|down)_proj",
    ):
        assert drop(exclude) == (SEVEN, None)


@pytest.mark.parametrize(
    "target_modules", [SEVEN, r".*\.(?:" + "|".join(SEVEN) + ")", r".*\.self_attn\..*_proj"]
)
def test_the_request_is_kept_when_no_expert_is_left(target_modules):
    from peft import LoraConfig

    config = LoraConfig(r = 4, target_modules = target_modules, exclude_modules = ["experts"])
    given = config.target_modules
    model = get_peft_model(_tiny("qwen3_moe"), config)
    assert model.peft_config["default"].target_modules == given
    assert not config.target_parameters and not config.rank_pattern
    assert not [n for n, _ in model.named_parameters() if ".experts." in n and "lora_" in n]


def test_a_second_equal_request_with_layers_is_accepted():
    from peft import LoraConfig

    match = llama_module._layered_request_matches_adapter
    names = lambda layer: [
        f"model.layers.{layer}.mlp.experts.{x}_proj" for x in ("gate_up", "down")
    ]
    wrapped = get_peft_model(
        _tiny("gpt_oss"),
        LoraConfig(
            r = 4, target_modules = ["model.layers.2.self_attn.q_proj"], target_parameters = names(2)
        ),
    )
    regex = r".*\.(self_attn\.q_proj|mlp\.(?:gate|up|down)_proj)"
    assert match(wrapped, regex, [1, 2], exclude_modules = r".*\.layers\.1\..*")
    assert not match(wrapped, regex, [1, 2])
