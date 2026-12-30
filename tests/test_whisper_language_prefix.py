# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""whisper_language and whisper_task must reach the labels: transformers 4.57 drops them with a tokenizer.json."""

import json

import pytest

import unsloth  # noqa: F401


def whisper_tokenizer_files(folder, english_only):
    """The layout of the published repositories: a tokenizer.json whose prefix names no language."""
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
