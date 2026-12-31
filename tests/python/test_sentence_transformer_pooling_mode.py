# SPDX-License-Identifier: AGPL-3.0-only
"""pooling_mode decides how a model without modules.json is pooled."""

import pytest
import torch

pytest.importorskip("sentence_transformers")
pytest.importorskip("unsloth")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
from unsloth import FastSentenceTransformer

TEXTS = ["w1 w2 w3 w4", "w5 w6"]


def _encoder(folder):
    vocab = {name: i for i, name in enumerate(["[PAD]", "[UNK]", *(f"w{i}" for i in range(30))])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tokenizer, pad_token = "[PAD]", unk_token = "[UNK]", model_max_length = 16
    ).save_pretrained(folder)
    config = BertConfig(
        vocab_size = 32,
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        intermediate_size = 24,
    )
    BertModel(config).save_pretrained(folder)
    return str(folder)


def _load(path, **kwargs):
    return FastSentenceTransformer.from_pretrained(
        path, dtype = torch.float32, device_map = "cpu", **kwargs
    ).eval()


@pytest.mark.parametrize("for_inference", [False, True])
@pytest.mark.parametrize("mode", ["mean", "cls", "max", "lasttoken"])
def test_an_encoder_is_pooled_as_asked(tmp_path, mode, for_inference):
    path = _encoder(tmp_path / "bert")
    model = _load(path, pooling_mode = mode, for_inference = for_inference)
    batch = model.tokenizer(TEXTS, padding = True, return_tensors = "pt")
    with torch.no_grad():
        states = BertModel.from_pretrained(path).eval()(**batch).last_hidden_state
    rows = [row[: int(mask.sum())] for row, mask in zip(states, batch["attention_mask"])]
    pool = {
        "mean": lambda row: row.mean(0),
        "cls": lambda row: row[0],
        "max": lambda row: row.amax(0),
        "lasttoken": lambda row: row[-1],
    }[mode]
    expected = torch.stack([pool(row) for row in rows])
    torch.testing.assert_close(
        model.encode(TEXTS, convert_to_tensor = True), expected, atol = 1e-5, rtol = 0
    )


@pytest.mark.parametrize("for_inference", [False, True])
def test_modules_json_keeps_its_own_pooling(tmp_path, for_inference):
    _load(_encoder(tmp_path / "bert"), pooling_mode = "cls").save_pretrained(str(tmp_path / "saved"))
    model = _load(str(tmp_path / "saved"), pooling_mode = "max", for_inference = for_inference)
    assert model[1].get_pooling_mode_str() == "cls"


def test_the_dimension_of_a_composite_config_is_kept(tmp_path):
    """Gemma 3 keeps hidden_size in text_config."""
    from transformers import AutoModel, Gemma3Config

    path = _encoder(tmp_path / "gemma3")
    sizes = dict(hidden_size = 16, intermediate_size = 24, num_hidden_layers = 1, num_attention_heads = 2)
    config = Gemma3Config(
        text_config = dict(vocab_size = 32, num_key_value_heads = 2, head_dim = 8, **sizes),
        vision_config = dict(image_size = 28, patch_size = 14, **sizes),
        mm_tokens_per_image = 4,
        image_token_index = 29,
    )
    AutoModel.from_config(config).save_pretrained(path)
    model = _load(path, pooling_mode = "lasttoken", for_inference = True)
    assert model[1].get_pooling_mode_str() == "lasttoken"
    assert model.get_sentence_embedding_dimension() == model.encode(TEXTS).shape[1] == 16
