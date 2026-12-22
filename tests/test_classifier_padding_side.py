# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Only models that generate are left-padded: a BERT classifier reads the first token, which left padding makes a pad."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from unsloth.models.vision import _keep_classifier_padding_side, _set_padding_side  # noqa: E402
from unsloth.save import _left_padding_side, _never_generates  # noqa: E402

SMALL = dict(
    vocab_size = 40, hidden_size = 16, num_hidden_layers = 1, num_attention_heads = 2, intermediate_size = 16
)


def _tokenizer(folder, side = None):
    folder.mkdir(exist_ok = True)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"w{i}" for i in range(35)]
    (folder / "vocab.txt").write_text("\n".join(words), encoding = "utf-8")
    config = {"tokenizer_class": "BertTokenizer", **({"padding_side": side} if side else {})}
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    # The loader asks for left padding whatever the model is.
    return transformers.BertTokenizerFast.from_pretrained(folder, padding_side = "left")


def _classifier():
    torch.manual_seed(0)
    config = transformers.BertConfig(**SMALL, num_labels = 3, initializer_range = 0.5)
    return transformers.BertForSequenceClassification(config).eval()


def _llama():
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(**SMALL, num_key_value_heads = 2))


def test_a_peft_classifier_is_still_a_classifier():
    peft = pytest.importorskip("peft")
    config = peft.LoraConfig(r = 2, target_modules = ["query"], task_type = "SEQ_CLS")
    assert _never_generates(peft.get_peft_model(_classifier(), config))
    assert not _never_generates(
        peft.get_peft_model(_llama(), peft.LoraConfig(r = 2, target_modules = ["q_proj"]))
    )


def _scores(model, tokenizer, rows):
    with torch.no_grad():
        return model(**tokenizer(rows, padding = True, return_tensors = "pt")).logits


@pytest.mark.parametrize(
    "published, expected", [(None, "right"), ("right", "right"), ("left", "left")]
)
def test_a_classifier_keeps_the_published_side(tmp_path, published, expected):
    tokenizer = _tokenizer(tmp_path / "t", published)
    _keep_classifier_padding_side(_classifier(), tokenizer, str(tmp_path / "t"), subfolder = "")
    assert tokenizer.padding_side == expected
    for side in ("left", "right"):  # for_inference / for_training
        _set_padding_side(tokenizer, side)
        assert tokenizer.padding_side == expected


def test_a_generating_model_stays_left_padded(tmp_path):
    tokenizer = _tokenizer(tmp_path / "t")
    _keep_classifier_padding_side(_llama(), tokenizer, str(tmp_path / "t"), subfolder = "")
    assert tokenizer.padding_side == "left"
    _set_padding_side(tokenizer, "right")
    assert tokenizer.padding_side == "right"


def test_a_saved_classifier_scores_a_batch_like_single_rows(tmp_path):
    model, tokenizer = _classifier(), _tokenizer(tmp_path / "t")
    tokenizer.padding_side = "right"
    with _left_padding_side(tokenizer, model):
        tokenizer.save_pretrained(tmp_path / "saved")
    saved = transformers.AutoTokenizer.from_pretrained(tmp_path / "saved")
    rows = ["w1 w2", "w3 w4 w5 w6 w7 w8 w9"]
    single = torch.cat([_scores(model, saved, [row]) for row in rows])
    assert torch.allclose(_scores(model, saved, rows), single, atol = 1e-5)


def test_save_side_by_model(tmp_path):
    tokenizer = _tokenizer(tmp_path / "t")
    tokenizer.padding_side = "right"
    bart = transformers.BartForConditionalGeneration(
        transformers.BartConfig(
            vocab_size = 40,
            d_model = 16,
            encoder_layers = 1,
            decoder_layers = 1,
            encoder_attention_heads = 2,
            decoder_attention_heads = 2,
            encoder_ffn_dim = 16,
            decoder_ffn_dim = 16,
            max_position_embeddings = 32,
        )
    )

    class RepoCodeVLM(transformers.PreTrainedModel):  # its own generate(), no GenerationMixin
        config_class = transformers.LlamaConfig

        def generate(self):
            pass

    class TextDiffusion(
        transformers.PreTrainedModel
    ):  # LLaDA-MoE: sampled by Unsloth, no generate() at all
        config_class = transformers.LlamaConfig

    diffusion = TextDiffusion(transformers.LlamaConfig(**SMALL))
    diffusion._unsloth_slow_diffusion = True

    models = (
        (diffusion, "left"),
        (_llama(), "left"),
        (bart, "right"),
        (_classifier(), "right"),
        (None, "left"),
    )
    for model, side in (*models, (RepoCodeVLM(transformers.LlamaConfig(**SMALL)), "left")):
        with _left_padding_side(tokenizer, model):
            assert tokenizer.padding_side == side
        assert tokenizer.padding_side == "right"
