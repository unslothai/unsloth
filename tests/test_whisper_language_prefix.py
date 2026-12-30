# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json

import pytest

import unsloth  # noqa: F401


def whisper_tokenizer_files(folder, english_only):
    from tokenizers import Tokenizer, models, processors

    end, start = (50256, 50257) if english_only else (50257, 50258)
    names = ["<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|translate|>"]
    names += ["<|notimestamps|>"]
    vocab = {"a": 0, **{f"f{i}": i for i in range(1, end)}}
    vocab.update({name: end + i for i, name in enumerate(names)})
    tokenizer = Tokenizer(models.BPE(vocab = vocab, merges = []))
    tokenizer.add_special_tokens(names)
    prefix = [("<|startoftranscript|>", start), ("<|notimestamps|>", vocab["<|notimestamps|>"])]
    tokenizer.post_processor = processors.TemplateProcessing(
        single = "<|startoftranscript|> <|notimestamps|> $A <|endoftext|>",
        special_tokens = [*prefix, ("<|endoftext|>", end)],
    )
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {"tokenizer_class": "WhisperTokenizer", "model_max_length": 1024}
    config.update({f"{kind}_token": "<|endoftext|>" for kind in ("bos", "eos", "unk", "pad")})
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    (folder / "vocab.json").write_text(json.dumps(vocab))
    (folder / "merges.txt").write_text("#version: 0.2\n")
    return str(folder)


@pytest.mark.parametrize("english_only", [False, True])
def test_labels_open_with_language_and_task_of_multilingual_models_only(tmp_path, english_only):
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from unsloth.models.vision import _apply_whisper_prefix

    tokenizer = transformers.WhisperTokenizerFast.from_pretrained(
        whisper_tokenizer_files(tmp_path, english_only), language = "English", task = "transcribe"
    )
    assert tokenizer.eos_token_id == (50256 if english_only else 50257)
    _apply_whisper_prefix(SimpleNamespace(tokenizer = tokenizer))
    tokens = tokenizer.convert_ids_to_tokens(tokenizer("a").input_ids)
    language = [] if english_only else ["<|en|>", "<|transcribe|>"]
    assert tokens == [
        "<|startoftranscript|>",
        *language,
        "<|notimestamps|>",
        "a",
        "<|endoftext|>",
    ]


def test_other_processors_are_left_alone():
    from types import SimpleNamespace

    from unsloth.models.vision import _apply_whisper_prefix

    class WhisperTokenizerOfRepoCode:
        eos_token_id = 50256

    for processor in (
        None,
        SimpleNamespace(),
        SimpleNamespace(tokenizer = SimpleNamespace(eos_token_id = 50256)),
        SimpleNamespace(tokenizer = WhisperTokenizerOfRepoCode()),
    ):
        assert _apply_whisper_prefix(processor) is processor


def test_vocab_with_holes_keeps_the_ids_it_was_loaded_with(tmp_path):
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from unsloth.models.vision import _apply_whisper_prefix

    folder = whisper_tokenizer_files(tmp_path, False)
    (tmp_path / "tokenizer.json").unlink()
    vocab = json.loads((tmp_path / "vocab.json").read_text())
    names = {name: i for name, i in vocab.items() if name.startswith("<|") and i > 50257}
    words = {name: i for name, i in vocab.items() if name not in names and not 100 <= i < 200}
    (tmp_path / "vocab.json").write_text(json.dumps(words))
    (tmp_path / "added_tokens.json").write_text(json.dumps(names))
    tokenizer = transformers.WhisperTokenizerFast.from_pretrained(
        folder, language = "English", task = "transcribe"
    )
    labels = tokenizer("a").input_ids
    _apply_whisper_prefix(SimpleNamespace(tokenizer = tokenizer))
    assert tokenizer("a").input_ids == labels
    if transformers.__version__.startswith("4."):
        assert labels[0] == names["<|startoftranscript|>"]


@pytest.mark.parametrize("override", [{"language": "English"}, {"task": "transcribe"}])
def test_partial_override_retains_other_saved_prefix_token(tmp_path, override):
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from unsloth.models.vision import _apply_whisper_prefix

    load = transformers.WhisperTokenizerFast.from_pretrained
    tokenizer = load(
        whisper_tokenizer_files(tmp_path, False), language = "English", task = "transcribe"
    )
    tokenizer.set_prefix_tokens()
    expected = tokenizer("a").input_ids
    tokenizer.save_pretrained(tmp_path / "adapter")

    restored = load(tmp_path / "adapter", **override)
    _apply_whisper_prefix(SimpleNamespace(tokenizer = restored))
    assert restored("a").input_ids == expected


@pytest.mark.parametrize("given", [{"language": "English", "task": "transcribe"}, {}])
def test_added_tokens_keep_their_ids_when_the_vocab_has_gaps(tmp_path, given):
    """CrisperWhisper: tokenizers would number them from len(vocab), onto the ids of words."""
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from unsloth.models.vision import _apply_whisper_prefix, _keep_whisper_added_ids

    folder = whisper_tokenizer_files(tmp_path, False)
    (tmp_path / "tokenizer.json").unlink()
    vocab = json.loads((tmp_path / "vocab.json").read_text())
    ids = {name: i for name, i in vocab.items() if name.startswith("<|") and i > 50257}
    words = {name: i for name, i in vocab.items() if name not in ids and not 100 <= i < 200}
    ids.update({"[UM]": 150, "[SPEAKER]": words["f300"]})  # one in a gap, one on the id of a word
    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    config["added_tokens_decoder"] = {
        str(i): dict(
            content = name,
            special = name[0] == "<",
            normalized = False,
            lstrip = False,
            rstrip = False,
            single_word = False,
        )
        for name, i in {**ids, "<|endoftext|>": 50257}.items()
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "vocab.json").write_text(json.dumps(words))
    (tmp_path / "added_tokens.json").write_text(json.dumps(ids))

    load = transformers.WhisperTokenizerFast.from_pretrained
    tokenizer = load(folder, **given)
    assert tokenizer.convert_tokens_to_ids("[UM]") != 150
    _keep_whisper_added_ids(SimpleNamespace(tokenizer = tokenizer), folder)
    if given:
        _apply_whisper_prefix(SimpleNamespace(tokenizer = tokenizer))
    tokenizer.save_pretrained(tmp_path / "saved")
    prefix = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
    prefix = [ids[name] for name in (prefix if given else prefix[::3])]
    for each in (tokenizer, load(tmp_path / "saved")):
        assert {name: each.convert_tokens_to_ids(name) for name in ids} == ids
        labels = each("a[UM]a[SPEAKER]").input_ids
        assert labels == [*prefix, 0, 150, 0, 300, 50257]
        assert each.decode(labels, skip_special_tokens = True) == "a[UM]a[SPEAKER]"
        moved = each.convert_tokens_to_ids("f300")
        assert moved not in set(ids.values()) and each.convert_ids_to_tokens(moved) == "f300"
        assert each.convert_tokens_to_ids("f99") == 99

    same = tokenizer._tokenizer
    _keep_whisper_added_ids(SimpleNamespace(tokenizer = tokenizer), folder)
    assert tokenizer._tokenizer is same


def test_a_folder_without_tokenizer_config_still_loads(tmp_path):
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from unsloth.models.vision import _keep_whisper_added_ids

    tokenizer = transformers.WhisperTokenizerFast.from_pretrained(
        whisper_tokenizer_files(tmp_path, False)
    )
    (tmp_path / "tokenizer_config.json").unlink()
    same = tokenizer._tokenizer
    _keep_whisper_added_ids(SimpleNamespace(tokenizer = tokenizer), str(tmp_path))
    assert tokenizer._tokenizer is same
