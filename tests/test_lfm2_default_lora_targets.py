# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FastLanguageModel.get_peft_model without target_modules on LFM2 / LFM2-MoE: the Llama default names
o_proj / gate_proj / up_proj / down_proj, which LFM2 does not have, so only q / k / v trained. The default is now
LFM2's own list (the notebook list); LFM2-MoE keeps its routed experts."""

import re

import pytest

import unsloth  # noqa: F401
import unsloth.models.llama as llama_module
import unsloth.models.vision as vision_module
from unsloth.models.llama import FastLlamaModel

transformers = pytest.importorskip("transformers")
if (
    getattr(transformers, "Lfm2Config", None) is None
    or getattr(transformers, "Lfm2MoeConfig", None) is None
):
    pytest.skip("transformers has no LFM2 / LFM2-MoE", allow_module_level = True)

LAYER_TYPES = ["conv", "full_attention", "conv", "full_attention"]


class _Captured(Exception):
    pass


def _common():
    return dict(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        layer_types = LAYER_TYPES,
        max_position_embeddings = 64,
    )


def _lfm2():
    return transformers.Lfm2ForCausalLM(transformers.Lfm2Config(**_common()))


def _lfm2_moe():
    config = transformers.Lfm2MoeConfig(
        **_common(),
        moe_intermediate_size = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        num_dense_layers = 1,
    )
    return transformers.Lfm2MoeForCausalLM(config)


def _tiny_llama():
    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    return transformers.LlamaForCausalLM(config)


def _default_lora_config(model, monkeypatch):
    """LoraConfig FastLanguageModel.get_peft_model builds on the GPU route when target_modules is omitted."""

    def capture(model, lora_config, *args, **kwargs):
        raise _Captured(lora_config)

    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "1")
    monkeypatch.setattr(vision_module, "_get_peft_model", capture)
    model.max_seq_length = 64  # set by the loader
    with pytest.raises(_Captured) as info:
        FastLlamaModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False)
    return info.value.args[0]


def _lora_leaves(model, lora_config):
    targets = lora_config.target_modules
    names = [n for n, m in model.named_modules() if type(m).__name__ == "Linear"]
    if isinstance(targets, str):
        hit = [n for n in names if re.fullmatch(targets, n)]
    else:
        hit = [n for n in names if n.rsplit(".", 1)[-1] in set(targets)]
    return {re.sub(r"^model\.layers\.\d+\.", "", n) for n in hit}


@pytest.mark.parametrize("build", [_lfm2, _lfm2_moe], ids = ["lfm2", "lfm2_moe"])
def test_default_targets_cover_lfm2_projections(build, monkeypatch):
    model = build()
    leaves = _lora_leaves(model, _default_lora_config(model, monkeypatch))
    # main: only self_attn.q_proj / k_proj / v_proj.
    assert {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.out_proj",
    } <= leaves
    assert {"feed_forward.w1", "feed_forward.w2", "feed_forward.w3"} <= leaves
    assert "lm_head" not in leaves
    import unsloth_zoo.peft_utils as zoo_peft_utils

    if hasattr(zoo_peft_utils, "LFM2_MODEL_TYPES"):
        # unsloth_zoo that matches the ShortConv projections: in_proj / out_proj of the conv layers train too.
        assert {"conv.in_proj", "conv.out_proj"} <= leaves


def test_lfm2_moe_default_keeps_routed_experts(monkeypatch):
    model = _lfm2_moe()
    lora_config = _default_lora_config(model, monkeypatch)
    params = set(lora_config.target_parameters or ())
    assert any(p.endswith("experts.gate_up_proj") for p in params)
    assert any(p.endswith("experts.down_proj") for p in params)


def test_resolver_lists():
    assert llama_module._default_lora_target_modules(_lfm2()) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "in_proj",
        "w1",
        "w2",
        "w3",
    ]
    assert llama_module._default_lora_target_modules(_lfm2_moe()) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "in_proj",
        "w1",
        "w2",
        "w3",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def test_resolver_keeps_the_llama_default_object():
    model = _tiny_llama()
    assert llama_module._default_lora_target_modules(model) is llama_module._DEFAULT_TARGET_MODULES


def test_other_architectures_keep_the_llama_default(monkeypatch):
    model = _tiny_llama()
    leaves = _lora_leaves(model, _default_lora_config(model, monkeypatch))
    assert leaves == {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }


def test_explicit_target_modules_untouched(monkeypatch):
    model = _lfm2()

    def capture(model, lora_config, *args, **kwargs):
        raise _Captured(lora_config)

    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", "1")
    monkeypatch.setattr(vision_module, "_get_peft_model", capture)
    model.max_seq_length = 64
    with pytest.raises(_Captured) as info:
        FastLlamaModel.get_peft_model(
            model, r = 4, target_modules = ["q_proj"], use_gradient_checkpointing = False
        )
    assert _lora_leaves(model, info.value.args[0]) == {"self_attn.q_proj"}
