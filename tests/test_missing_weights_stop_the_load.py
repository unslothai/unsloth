# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A load that leaves weights of the model random stops (transformers 5 changed the message the old check looked for),
and a load whose new weights are normal does not."""

import os

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file

from unsloth.models import _missing_weights as mw
from unsloth.models._utils import RaiseUninitialized

FIVE = int(transformers.__version__.split(".")[0]) >= 5


@pytest.fixture
def guard():
    check = RaiseUninitialized()
    yield
    check.remove()


def _moe():
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        moe_intermediate_size = 16,
        num_experts = 2,
        num_experts_per_tok = 1,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        tie_word_embeddings = False,
    )
    return transformers.Qwen3MoeForCausalLM(config)


def _save(
    model,
    path,
    drop = None,
):
    model.save_pretrained(path)
    file = os.path.join(path, "model.safetensors")
    state = load_file(file)
    if drop is not None:
        state = {k: v for k, v in state.items() if drop not in k}
        save_file(state, file, metadata = {"format": "pt"})
    return str(path)


@pytest.mark.parametrize("drop", ["experts", "q_proj", "lm_head", "layernorm"])
def test_missing_weights_stop_the_load(tmp_path, guard, drop):
    path = _save(_moe(), tmp_path, drop)
    with pytest.raises(Exception, match = "random|not initialized") as error:
        transformers.Qwen3MoeForCausalLM.from_pretrained(path)
    assert drop in str(error.value)
    if FIVE:
        assert "UNSLOTH_WARN_UNINITIALIZED=0" in str(error.value)


def test_the_switch_lets_it_go_on(tmp_path, guard, monkeypatch):
    path = _save(_moe(), tmp_path, "experts")
    monkeypatch.setenv("UNSLOTH_WARN_UNINITIALIZED", "0")
    transformers.Qwen3MoeForCausalLM.from_pretrained(path)


def test_only_loads_by_unsloth_are_checked(tmp_path):
    path = _save(_moe(), tmp_path, "experts")
    transformers.Qwen3MoeForCausalLM.from_pretrained(path)


def test_complete_and_tied_models_load(tmp_path, guard):
    transformers.Qwen3MoeForCausalLM.from_pretrained(_save(_moe(), tmp_path / "moe"))
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        tie_word_embeddings = True,
    )
    path = _save(transformers.LlamaForCausalLM(config), tmp_path / "tied")
    assert "lm_head.weight" not in load_file(os.path.join(path, "model.safetensors"))
    transformers.LlamaForCausalLM.from_pretrained(path)


def test_a_new_task_head_is_normal_but_missing_experts_are_not(tmp_path, guard):
    model = _moe()
    load = transformers.Qwen3MoeForSequenceClassification.from_pretrained
    load(_save(model, tmp_path / "whole"), num_labels = 3)
    if FIVE:
        with pytest.raises(RuntimeError, match = "experts"):
            load(_save(model, tmp_path / "part", "experts"), num_labels = 3)


@pytest.mark.skipif(not FIVE, reason = "the transformers 4 check reads its own message")
def test_a_vision_part_left_out_as_a_whole_loads(tmp_path, guard):
    vision = dict(hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2)
    text = dict(
        vocab_size = 64,
        num_hidden_layers = 1,
        num_key_value_heads = 2,
        head_dim = 16,
        **{k: v for k, v in vision.items() if k != "num_hidden_layers"},
    )
    config = transformers.Gemma3Config(
        text_config = text,
        vision_config = dict(vision, image_size = 28, patch_size = 14),
        mm_tokens_per_image = 4,
    )
    model = transformers.Gemma3ForConditionalGeneration(config)
    path = _save(model, tmp_path / "text", "vision_tower")
    state = load_file(os.path.join(path, "model.safetensors"))
    state = {k: v for k, v in state.items() if "multi_modal" not in k}
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    transformers.Gemma3ForConditionalGeneration.from_pretrained(path)
    # Half a vision tower is a broken checkpoint.
    half = _save(model, tmp_path / "half", "encoder.layers")
    with pytest.raises(RuntimeError, match = "vision"):
        transformers.Gemma3ForConditionalGeneration.from_pretrained(half)


def test_the_message_names_a_repo_that_works(monkeypatch):
    import huggingface_hub

    asked = []

    def model_info(self, name, **kwargs):
        asked.append(name)
        if not name.endswith("-BF16"):
            raise OSError("no such repo")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", model_info)
    assert mw._repo_that_works("org/Model-30B-NVFP4") == "org/Model-30B-BF16"
    assert mw._repo_that_works("org/Model-30B-FP8-Dynamic") == "org/Model-30B-BF16"
    assert asked == ["org/Model-30B", "org/Model-30B-BF16"] * 2
    assert mw._repo_that_works("org/Model-30B") is None
    assert mw._repo_that_works("/data/model-NVFP4") is None
