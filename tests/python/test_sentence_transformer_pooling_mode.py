# SPDX-License-Identifier: AGPL-3.0-only
"""pooling_mode decides how a model without modules.json is pooled."""

import pytest
import torch

pytest.importorskip("sentence_transformers")
pytest.importorskip("unsloth")
from sentence_transformers.models import Pooling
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


def _mode(pooling):
    # sentence-transformers 6 has the attribute, older versions the method.
    return getattr(pooling, "pooling_mode", None) or pooling.get_pooling_mode_str()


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
def test_modules_json_keeps_its_own_pooling(tmp_path, capsys, for_inference):
    _load(_encoder(tmp_path / "bert"), pooling_mode = "cls").save_pretrained(str(tmp_path / "saved"))
    for mode, warns in (("max", True), ("cls", False), ("mean", False)):
        capsys.readouterr()
        model = _load(str(tmp_path / "saved"), pooling_mode = mode, for_inference = for_inference)
        assert _mode(model[1]) == "cls"
        assert (f"pooling_mode = {mode!r} is ignored" in capsys.readouterr().out) is warns


def test_the_pooling_keeps_its_dimension(tmp_path):
    """The config of a model such as Gemma 3 has no hidden_size at its top level."""
    model = torch.nn.Sequential(Pooling(16))
    FastSentenceTransformer._apply_pooling_mode(model, "lasttoken", str(tmp_path))
    assert (_mode(model[0]), model[0].pooling_output_dimension) == ("lasttoken", 16)
