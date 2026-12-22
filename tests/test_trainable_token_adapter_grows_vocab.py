# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""trainable_token_indices saves the trained rows only: a reload must still grow the base table to hold them."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from unsloth.models.loader import _grow_vocab_for_adapter  # noqa: E402


def _model():
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size = 32,
            hidden_size = 16,
            intermediate_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            tie_word_embeddings = True,
        )
    )


@pytest.mark.parametrize("indices, rows", [([32, 34], 35), ({"embed_tokens": [33]}, 34), ([3], 32)])
def test_the_table_grows_to_the_highest_trained_token(tmp_path, indices, rows):
    model = _model()
    model.resize_token_embeddings(max(rows, 32))
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], trainable_token_indices = indices)
    peft.get_peft_model(model, config).save_pretrained(tmp_path, save_embedding_layers = False)

    base = _model()
    assert _grow_vocab_for_adapter(base, str(tmp_path)) is (rows > 32)
    assert base.get_input_embeddings().weight.shape[0] == rows
    peft.PeftModel.from_pretrained(base, tmp_path)


def test_added_tokens_that_were_not_trained_get_rows_too(tmp_path):
    model = _model()
    model.resize_token_embeddings(36)
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], trainable_token_indices = [32])
    peft.get_peft_model(model, config).save_pretrained(tmp_path, save_embedding_layers = False)
    base = _model()
    base._saved_temp_tokenizer = [None] * 36  # only its length counts
    assert _grow_vocab_for_adapter(base, str(tmp_path))
    assert base.get_input_embeddings().weight.shape[0] == 36


def test_a_plain_adapter_changes_nothing(tmp_path):
    peft.get_peft_model(_model(), peft.LoraConfig(r = 2, target_modules = ["q_proj"])).save_pretrained(
        tmp_path
    )
    base = _model()
    assert not _grow_vocab_for_adapter(base, str(tmp_path))
    assert base.get_input_embeddings().weight.shape[0] == 32


@pytest.mark.parametrize("index, expected", [(33, False), (3, "auto")])
def test_auto_offload_is_skipped_when_the_table_will_grow(tmp_path, monkeypatch, index, expected):
    # The resize after the load replaces the embedding, which would drop its offload hooks.
    from unsloth.models import loader

    model = _model()
    model.save_pretrained(tmp_path / "base")
    model.resize_token_embeddings(34)
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], trainable_token_indices = [index])
    trained = peft.get_peft_model(model, config)
    trained.peft_config["default"].base_model_name_or_path = str(tmp_path / "base")
    trained.save_pretrained(tmp_path / "adapter", save_embedding_layers = False)

    class Loaded(Exception):
        pass

    def load(*args, offload_embedding, **kwargs):
        raise Loaded(offload_embedding)

    monkeypatch.setattr(loader.FastBaseModel, "from_pretrained", load)
    with pytest.raises(Loaded) as caught:
        loader.FastModel.from_pretrained(
            str(tmp_path / "adapter"), load_in_4bit = False, use_gradient_checkpointing = False
        )
    assert caught.value.args == (expected,)
