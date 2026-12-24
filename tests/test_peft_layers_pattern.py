# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Without layers_pattern PEFT takes the first `<name>.<int>.` as the layer index, so other numbered stacks match too."""

import pytest
import torch

import unsloth  # noqa: F401
import unsloth.models.llama as llama_module
from peft import get_peft_model
from unsloth.models.llama import FastLlamaModel


def _tiny_llama_with_aux_stack():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    model.max_seq_length = 64
    model._saved_temp_tokenizer = None
    # A second numbered stack that owns a q_proj, like a vision tower or a per-expert list.
    model.model.aux = torch.nn.ModuleList(
        [torch.nn.ModuleDict({"q_proj": torch.nn.Linear(16, 16)}) for _ in range(2)]
    )
    return model


class _Captured(Exception):
    pass


def _lora_config(monkeypatch, **kwargs):
    def capture(model, lora_config, *args, **kw):
        raise _Captured(lora_config)

    monkeypatch.setattr(llama_module, "_get_peft_model", capture)
    # An earlier FastModel.from_pretrained in this process can leave either at 1, skipping LoraConfig.
    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    with pytest.raises(_Captured) as info:
        FastLlamaModel.get_peft_model(
            _tiny_llama_with_aux_stack(),
            r = 4,
            target_modules = ["q_proj"],
            use_gradient_checkpointing = False,
            **kwargs,
        )
    return info.value.args[0]


def _lora_modules(lora_config):
    wrapped = get_peft_model(_tiny_llama_with_aux_stack(), lora_config)
    return sorted(
        name.removeprefix("base_model.model.").removesuffix(".lora_A")
        for name, _ in wrapped.named_modules()
        if name.endswith(".lora_A")
    )


def test_layers_pattern_reaches_lora_config(monkeypatch):
    config = _lora_config(monkeypatch, layers_to_transform = [1], layers_pattern = "layers")
    assert config.layers_pattern == "layers"


def test_layers_pattern_keeps_the_aux_stack_out(monkeypatch):
    config = _lora_config(monkeypatch, layers_to_transform = [1], layers_pattern = "layers")
    assert _lora_modules(config) == ["model.layers.1.self_attn.q_proj"]


def test_scalar_layer_zero_with_layers_pattern(monkeypatch):
    config = _lora_config(monkeypatch, layers_to_transform = 0, layers_pattern = "layers")
    assert config.layers_to_transform == [0]
    assert config.layers_pattern == "layers"
    assert _lora_modules(config) == ["model.layers.0.self_attn.q_proj"]


def test_scalar_layer_zero_with_layers_pattern_fast_base_model(monkeypatch):
    import unsloth.models.vision as vision_module
    from unsloth.models.vision import FastBaseModel

    def capture(model, lora_config, *args, **kw):
        raise _Captured(lora_config)

    monkeypatch.setattr(vision_module, "_get_peft_model", capture)
    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    with pytest.raises(_Captured) as info:
        FastBaseModel.get_peft_model(
            _tiny_llama_with_aux_stack(),
            r = 4,
            target_modules = ["q_proj"],
            use_gradient_checkpointing = False,
            layers_to_transform = 0,
            layers_pattern = "layers",
        )
    config = info.value.args[0]
    assert config.layers_to_transform == [0]
    assert _lora_modules(config) == ["model.layers.0.self_attn.q_proj"]


def test_existing_scalar_layer_adapter_matches_the_same_request(monkeypatch):
    from peft import LoraConfig

    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    config = LoraConfig(
        r = 4,
        lora_alpha = 16,
        target_modules = ["q_proj"],
        layers_to_transform = 1,
        layers_pattern = "layers",
        task_type = "CAUSAL_LM",
    )
    wrapped = get_peft_model(_tiny_llama_with_aux_stack(), config)
    assert wrapped.peft_config["default"].to_dict()["layers_to_transform"] == 1
    again = FastLlamaModel.get_peft_model(
        wrapped,
        r = 4,
        target_modules = ["q_proj"],
        use_gradient_checkpointing = False,
        layers_to_transform = 1,
        layers_pattern = "layers",
    )
    assert again is wrapped


def _tiny_llama_with_experts():
    """One module per expert, as transformers 4 builds MoE layers: "model.layers.1.mlp.experts.0.up_proj"."""
    model = _tiny_llama_with_aux_stack()
    del model.model.aux
    for layer in model.model.layers:
        layer.mlp.experts = torch.nn.ModuleList(
            [torch.nn.ModuleDict({"up_proj": torch.nn.Linear(16, 16)}) for _ in range(3)]
        )
    return model


def _expert_layers(layers):
    return {
        f"model.layers.{layer}.{name}"
        for layer in layers
        for name in ["self_attn.q_proj", "mlp.up_proj"]
        + [f"mlp.experts.{i}.up_proj" for i in range(3)]
    }


def _wrapped_names(wrapped):
    return {
        name.removeprefix("base_model.model.").removesuffix(".lora_A")
        for name, _ in wrapped.named_modules()
        if name.endswith(".lora_A")
    }


@pytest.mark.parametrize("path", ["llama", "vision"])
@pytest.mark.parametrize(
    "request_, layers",
    [
        ({"layers_to_transform": [1]}, [1]),
        ({"finetune_last_n_layers": 1}, [1]),
        ({"layers_to_transform": []}, [0, 1]),
    ],
)
def test_layer_filter_is_not_read_as_the_expert_index(monkeypatch, path, request_, layers):
    """PEFT < 0.20 trained expert 1 of every layer instead of layer 1."""
    import unsloth.models.vision as vision_module

    def capture(model, lora_config, *args, **kw):
        raise _Captured(lora_config)

    module, loader = {
        "llama": (llama_module, FastLlamaModel),
        "vision": (vision_module, vision_module.FastBaseModel),
    }[path]
    monkeypatch.setattr(module, "_get_peft_model", capture)
    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    with pytest.raises(_Captured) as info:
        loader.get_peft_model(
            _tiny_llama_with_experts(),
            r = 4,
            target_modules = ["q_proj", "up_proj"],
            use_gradient_checkpointing = False,
            **request_,
        )
    wrapped = get_peft_model(_tiny_llama_with_experts(), info.value.args[0])
    assert _wrapped_names(wrapped) == _expert_layers(layers)


@pytest.mark.parametrize("stored_pattern", [None, ["layers"]])
def test_same_layer_request_matches_the_stored_expert_adapter(monkeypatch, stored_pattern):
    """None: an adapter from before the pattern was added, or made on a newer PEFT."""
    from peft import LoraConfig
    from unsloth.models.vision import _outer_layers_pattern

    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "0")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    model = _tiny_llama_with_experts()
    if stored_pattern and _outer_layers_pattern(model, [1]) != stored_pattern:
        pytest.skip("this PEFT needs no pattern")
    config = LoraConfig(
        r = 4,
        lora_alpha = 16,
        target_modules = ["q_proj", "up_proj"],
        layers_to_transform = [1],
        layers_pattern = stored_pattern,
        task_type = "CAUSAL_LM",
    )
    wrapped = get_peft_model(model, config)
    again = FastLlamaModel.get_peft_model(
        wrapped,
        r = 4,
        target_modules = ["q_proj", "up_proj"],
        use_gradient_checkpointing = False,
        layers_to_transform = [1],
    )
    assert again is wrapped


def test_models_without_nested_stacks_keep_no_pattern(monkeypatch):
    config = _lora_config(monkeypatch, layers_to_transform = [1])
    assert config.layers_pattern is None
