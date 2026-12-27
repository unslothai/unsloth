# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A repeat get_peft_model on a sequence classification model must allow for the modules PEFT adds itself."""

import pytest

import unsloth  # noqa: F401
from unsloth.models.llama import FastLlamaModel, _peft_classifier_modules


def _classifier_with_lora():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForSequenceClassification

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_labels = 2,
    )
    model = LlamaForSequenceClassification(config)
    model.max_seq_length = 64
    model._saved_temp_tokenizer = None
    return get_peft_model(
        model,
        LoraConfig(r = 16, lora_alpha = 16, target_modules = ["q_proj"], task_type = "SEQ_CLS"),
    )


def _repeat(model, target_modules):
    return FastLlamaModel.get_peft_model(
        model, r = 16, target_modules = target_modules, use_gradient_checkpointing = False
    )


def test_helper_lists_what_peft_adds():
    added = _classifier_with_lora().peft_config["default"].modules_to_save
    assert added and sorted(added) == sorted(_peft_classifier_modules())


def test_same_request_keeps_the_adapter():
    model = _classifier_with_lora()
    assert _repeat(model, ["q_proj"]) is model


def test_different_request_is_refused():
    with pytest.raises(TypeError, match = "new parameters are different"):
        _repeat(_classifier_with_lora(), ["q_proj", "v_proj"])
