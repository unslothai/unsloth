# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""trainable_token_indices with offload_embedding: PEFT looks rows up in the table itself, past the offload hooks, so
the table has to be on the card. "meta" stands in for the card: only placement is checked, no forward runs."""

import types

import pytest
import torch
import transformers
from transformers.trainer import Trainer

from unsloth.models import vision
from unsloth.models.llama import FastLlamaModel


def _offloaded_model():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        tie_word_embeddings = False,
    )
    model = transformers.LlamaForCausalLM(config)
    model.model.layers.to("meta")
    model.model.norm.to("meta")
    model.lm_head.to("meta")
    vision.offload_input_embedding(model)
    model.max_seq_length = 32
    model._saved_temp_tokenizer = types.SimpleNamespace(padding_side = "right")
    return model


@pytest.fixture(autouse = True)
def no_trainer_leak(monkeypatch):
    # The offload wraps Trainer for the whole process, which other test files check unwrapped.
    monkeypatch.setattr(vision, "_patch_trainer_move_keeps_host_embeddings", lambda: None)


@pytest.fixture
def patched_trainer(monkeypatch):
    # from_pretrained patches the trainer, get_peft_model checks that it did.
    def _fast_inner_training_loop(self):
        raise NotImplementedError

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)


@pytest.mark.parametrize("api", (FastLlamaModel, vision.FastBaseModel))
@pytest.mark.parametrize("tokens", (None, [3, 4]))
def test_trained_tokens_bring_the_offloaded_table_back(patched_trainer, api, tokens):
    model = api.get_peft_model(
        _offloaded_model(),
        r = 2,
        target_modules = ["q_proj"],
        trainable_token_indices = tokens,
        use_gradient_checkpointing = False,
    )
    embedding = model.get_input_embeddings()
    table = embedding.token_adapter.base_layer if tokens else embedding
    assert table.weight.device.type == ("meta" if tokens else "cpu")


def test_auto_offload_leaves_the_table_of_trained_tokens(monkeypatch):
    from peft import LoraConfig, get_peft_model

    monkeypatch.setattr(vision, "_EXTRA_EMBEDDING_MIN_BYTES", 1)
    model = _offloaded_model()
    model.model.per_layer = torch.nn.Embedding(8, 4)
    model = get_peft_model(
        model, LoraConfig(r = 2, target_modules = ["q_proj"], trainable_token_indices = [3, 4])
    )
    found, _ = vision._input_side_embeddings(model)
    assert model.get_input_embeddings().token_adapter.base_layer not in found
    assert model.base_model.model.model.per_layer in found  # other frozen tables still move
