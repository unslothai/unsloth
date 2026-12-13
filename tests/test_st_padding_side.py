# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

pytest.importorskip("sentence_transformers")

from unsloth import FastSentenceTransformer  # noqa: E402

TEXTS = ["a", "big red square big blue square a red", "red square"]


def _bert_folder(tmp_path, padding_side = None):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square", "big", "blue"]
        ),
        encoding = "utf-8",
    )
    tokenizer_kwargs = {} if padding_side is None else {"padding_side": padding_side}
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size = 10,
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        intermediate_size = 32,
        max_position_embeddings = 64,
    )
    folder = tmp_path / "model"
    BertModel(config).eval().save_pretrained(folder)
    BertTokenizerFast(vocab_file = str(vocab), **tokenizer_kwargs).save_pretrained(folder)
    return folder


def _stock(folder, pooling, save):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.models import Normalize, Pooling, Transformer

    stock = SentenceTransformer(
        modules = [Transformer(str(folder)), Pooling(16, pooling_mode = pooling), Normalize()],
        device = "cpu",
    )
    if save:
        stock.save(str(folder))
        stock = SentenceTransformer(str(folder), device = "cpu")
    return stock


def _fast(
    folder,
    pooling_mode = "mean",
    tokenizer_folder = None,
):
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, BertModel

    model = BertModel.from_pretrained(folder).eval()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_folder or folder, padding_side = "left")
    modules, _ = FastSentenceTransformer._load_modules(
        str(folder), None, model, tokenizer, None, pooling_mode
    )
    return SentenceTransformer(modules = modules, device = "cpu")


def _assert_matches(fast, stock, side):
    torch.testing.assert_close(
        fast.encode(TEXTS, convert_to_tensor = True),
        stock.encode(TEXTS, convert_to_tensor = True),
        atol = 1e-5,
        rtol = 0,
    )
    assert fast.tokenizer.padding_side == stock.tokenizer.padding_side == side


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_modules_json_route_pads_like_the_checkpoint(tmp_path, pooling):
    folder = _bert_folder(tmp_path)
    stock = _stock(folder, pooling, save = True)

    _assert_matches(_fast(folder), stock, "right")


def test_no_modules_json_fallback_pads_like_the_checkpoint(tmp_path):
    folder = _bert_folder(tmp_path)
    stock = _stock(folder, "cls", save = False)

    _assert_matches(_fast(folder, pooling_mode = "cls"), stock, "right")


def test_a_left_padded_checkpoint_stays_left(tmp_path):
    folder = _bert_folder(tmp_path, padding_side = "left")
    stock = _stock(folder, "lasttoken", save = True)

    _assert_matches(_fast(folder), stock, "left")


def test_the_tokenizer_source_wins_over_the_weights_folder(tmp_path):
    from transformers import AutoTokenizer

    folder = _bert_folder(tmp_path)
    _stock(folder, "cls", save = True)
    tokenizer_folder = tmp_path / "tokenizer"
    AutoTokenizer.from_pretrained(folder, padding_side = "left").save_pretrained(tokenizer_folder)

    fast = _fast(folder, tokenizer_folder = tokenizer_folder)
    assert fast.tokenizer.padding_side == "left"


@pytest.mark.parametrize("merged_writer", [False, True])
def test_saving_keeps_the_restored_padding_side(tmp_path, merged_writer):
    from transformers import AutoTokenizer
    from unsloth.save import _left_padding_side

    folder = _bert_folder(tmp_path)
    _stock(folder, "cls", save = True)
    tokenizer = _fast(folder).tokenizer
    export = tmp_path / "export"
    if merged_writer:
        with _left_padding_side(tokenizer):
            assert tokenizer.padding_side == "right"
            tokenizer.save_pretrained(export)
    else:
        tokenizer.save_pretrained(export)
    assert AutoTokenizer.from_pretrained(export).padding_side == "right"


def test_a_cache_only_tokenizer_reads_its_padding_side_offline(monkeypatch):
    from transformers.models.auto import tokenization_auto
    from unsloth.models.sentence_transformer import _checkpoint_padding_side

    seen = []

    def get_tokenizer_config(name, **kwargs):
        seen.append((name, kwargs["local_files_only"], kwargs.get("revision")))
        return {"padding_side": "left"}

    monkeypatch.setattr(tokenization_auto, "get_tokenizer_config", get_tokenizer_config)

    class Tokenizer:
        name_or_path = "org/tokenizer"
        padding_side = "left"
        _unsloth_local_files_only = True
        init_kwargs = {}

    assert (
        _checkpoint_padding_side(Tokenizer(), "/local/weights", "", revision = "weights-ref")
        == "left"
    )
    assert seen == [("org/tokenizer", True, None)]


def test_the_tokenizer_source_is_read_at_its_own_revision(monkeypatch):
    from transformers.models.auto import tokenization_auto
    from unsloth.models.loader_utils import _LOADED_REVISION_ATTR
    from unsloth.models.sentence_transformer import _checkpoint_padding_side

    seen = []

    def get_tokenizer_config(name, **kwargs):
        seen.append((name, kwargs.get("revision")))
        return {}

    monkeypatch.setattr(tokenization_auto, "get_tokenizer_config", get_tokenizer_config)

    class Tokenizer:
        name_or_path = "org/tokenizer"
        padding_side = "left"
        init_kwargs = {}

    tokenizer = Tokenizer()
    setattr(tokenizer, _LOADED_REVISION_ATTR, "tokenizer-ref")
    assert _checkpoint_padding_side(tokenizer, "org/weights", "", revision = "weights-ref") == "left"
    assert seen == [("org/tokenizer", "tokenizer-ref"), ("org/weights", "weights-ref")]


def test_a_tokenizer_json_padding_direction_is_honoured(tmp_path):
    import json

    from tokenizers import Tokenizer, models, pre_tokenizers

    folder = _bert_folder(tmp_path)
    vocab = {w: i for i, w in enumerate((tmp_path / "vocab.txt").read_text().split("\n"))}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.enable_padding(direction = "left", pad_id = 0, pad_token = "[PAD]")
    for name in ("tokenizer_config.json", "vocab.txt", "special_tokens_map.json", "tokenizer.json"):
        (folder / name).unlink(missing_ok = True)
    backend.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "pad_token": "[PAD]"}),
        encoding = "utf-8",
    )
    stock = _stock(folder, "mean", save = False)

    _assert_matches(_fast(folder), stock, "left")


def test_a_tokenizer_config_without_a_side_keeps_the_tokenizer_default(monkeypatch):
    from transformers.models.auto import tokenization_auto
    from unsloth.models.sentence_transformer import _checkpoint_padding_side

    configs = {
        "org/tokenizer": {"tokenizer_class": "BertTokenizer"},
        "org/weights": {"padding_side": "left"},
    }
    monkeypatch.setattr(
        tokenization_auto, "get_tokenizer_config", lambda name, **kwargs: configs[name]
    )

    class Tokenizer:
        name_or_path = "org/tokenizer"
        padding_side = "right"
        init_kwargs = {}

    assert _checkpoint_padding_side(Tokenizer(), "org/weights", "") == "right"


def test_a_tokenizer_json_without_padding_keeps_the_tokenizer_default(monkeypatch):
    from transformers.models.auto import tokenization_auto
    from unsloth.models import sentence_transformer

    configs = {"org/tokenizer": {}, "org/weights": {"padding_side": "left"}}
    monkeypatch.setattr(
        tokenization_auto, "get_tokenizer_config", lambda name, **kwargs: configs[name]
    )
    monkeypatch.setattr(
        sentence_transformer,
        "_tokenizer_json_padding_side",
        lambda name, folder, **kwargs: "" if name == "org/tokenizer" else None,
    )

    class Tokenizer:
        name_or_path = "org/tokenizer"
        padding_side = "right"
        is_fast = True
        init_kwargs = {}

    assert sentence_transformer._checkpoint_padding_side(Tokenizer(), "org/weights", "") == "right"


def test_the_loaded_tokenizer_ref_wins_when_the_source_is_the_weights_repo(monkeypatch):
    from transformers.models.auto import tokenization_auto
    from unsloth.models.loader_utils import _LOADED_REVISION_ATTR
    from unsloth.models.sentence_transformer import _checkpoint_padding_side

    seen = []

    def get_tokenizer_config(name, **kwargs):
        seen.append((name, kwargs.get("revision")))
        return {"padding_side": "left"}

    monkeypatch.setattr(tokenization_auto, "get_tokenizer_config", get_tokenizer_config)

    class Tokenizer:
        name_or_path = "org/weights"
        padding_side = "right"
        init_kwargs = {}

    tokenizer = Tokenizer()
    setattr(tokenizer, _LOADED_REVISION_ATTR, "tokenizer-ref")
    assert _checkpoint_padding_side(tokenizer, "org/weights", "", revision = "weights-ref") == "left"
    assert seen == [("org/weights", "tokenizer-ref")]

    # Unstamped = loaded from the default branch, even when the weights were pinned.
    seen.clear()
    assert (
        _checkpoint_padding_side(Tokenizer(), "org/weights", "", revision = "weights-ref") == "left"
    )
    assert seen == [("org/weights", None)]
