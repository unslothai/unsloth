# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Labels must drop <|startoftranscript|>, which the model re-adds when shifting right."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from utils.datasets.data_collators import DataCollatorSpeechSeq2SeqWithPadding

from ._stub_unsloth import stubbed_unsloth

EOT, SOT, EN, TRANSCRIBE, NO_TS = 50257, 50258, 50259, 50360, 50364


class _Batch(dict):
    __getattr__ = dict.__getitem__


class _Pad:
    def pad(
        self,
        rows,
        return_tensors = "pt",
    ):
        key = next(iter(rows[0]))
        width = max(len(r[key]) for r in rows)
        ids = torch.tensor([list(r[key]) + [EOT] * (width - len(r[key])) for r in rows])
        mask = torch.tensor([[1] * len(r[key]) + [0] * (width - len(r[key])) for r in rows])
        return _Batch({key: ids, "attention_mask": mask})


class _Tokenizer(_Pad):
    bos_token_id = EOT

    def convert_tokens_to_ids(self, token):
        return {"<|startoftranscript|>": SOT}[token]


class _Processor:
    feature_extractor = _Pad()
    tokenizer = _Tokenizer()


def _features():
    return [
        {"input_features": [0.0], "labels": [SOT, EN, TRANSCRIBE, NO_TS, 11, 12, EOT]},
        {"input_features": [0.0], "labels": [SOT, EN, TRANSCRIBE, NO_TS, 13, EOT]},
    ]


def test_strips_decoder_start_from_model_config():
    labels = DataCollatorSpeechSeq2SeqWithPadding(_Processor(), decoder_start_token_id = SOT)(
        _features()
    )["labels"]
    assert labels[:, 0].tolist() == [EN, EN]
    assert labels[1].tolist() == [EN, TRANSCRIBE, NO_TS, 13, EOT, -100]


def test_strips_startoftranscript_without_a_model_config_value():
    labels = DataCollatorSpeechSeq2SeqWithPadding(_Processor())(_features())["labels"]
    assert labels[:, 0].tolist() == [EN, EN]


def test_english_only_whisper_gets_no_language_or_task_token():
    from types import SimpleNamespace

    with stubbed_unsloth():
        from core.training.trainer import _reset_english_only_whisper_prefix

    class Tokenizer:
        language, task = "english", "transcribe"

        def __init__(self, end, looked_up):
            self.eos_token_id, self.looked_up, self.calls = end, looked_up, []

        def __call__(self, text):
            return SimpleNamespace(input_ids = [SOT, self.eos_token_id])

        def convert_tokens_to_ids(self, token):
            return self.looked_up

        def set_prefix_tokens(self):
            self.calls.append(True)

    # Last row: CrisperWhisper on Transformers 4.57, whose loaded prefix must stay.
    for end, looked_up, english_only, called in (
        (50256, SOT, True, [True]),
        (EOT, SOT, False, [True]),
        (EOT, 45073, False, []),
    ):
        tokenizer = Tokenizer(end, looked_up)
        assert (
            _reset_english_only_whisper_prefix(SimpleNamespace(tokenizer = tokenizer)) is english_only
        )
        assert (tokenizer.language is None and tokenizer.task is None) is english_only
        assert tokenizer.calls == called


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


@pytest.mark.parametrize("language, task", [("English", "translate"), (None, None)])
@pytest.mark.parametrize("english_only", [False, True])
@pytest.mark.parametrize("only_in_tokenizer_json", [False, True])
def test_an_export_keeps_the_language_and_task_of_the_run(
    tmp_path, only_in_tokenizer_json, english_only, language, task
):
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from utils.audio_tokens import keep_or_default_whisper_prefix

    def saved(folder):
        return transformers.WhisperTokenizerFast.from_pretrained(folder)

    run, export = tmp_path / "run", tmp_path / "export"
    run.mkdir()
    tokenizer = saved(whisper_tokenizer_files(run, english_only))
    if language and not english_only:
        tokenizer.language, tokenizer.task = language, task
        tokenizer.set_prefix_tokens()
        tokenizer.save_pretrained(run)
    if only_in_tokenizer_json:  # as Transformers 4.57 saves it
        config = json.loads((run / "tokenizer_config.json").read_text())
        for name in ("language", "task", "predict_timestamps"):
            config.pop(name, None)
        (run / "tokenizer_config.json").write_text(json.dumps(config))
    tokenizer = saved(run)
    keep_or_default_whisper_prefix(SimpleNamespace(tokenizer = tokenizer))
    tokenizer.save_pretrained(export)
    tokens = saved(export).convert_ids_to_tokens(saved(export)("a").input_ids)
    prefix = [] if english_only else ["<|en|>", f"<|{task or 'transcribe'}|>"]
    assert tokens == ["<|startoftranscript|>", *prefix, "<|notimestamps|>", "a", "<|endoftext|>"]


@pytest.mark.parametrize("english_only", [False, True])
def test_labels_open_with_language_and_task_of_multilingual_models_only(tmp_path, english_only):
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from core.training.trainer import _reset_english_only_whisper_prefix

    tokenizer = transformers.WhisperTokenizerFast.from_pretrained(
        whisper_tokenizer_files(tmp_path, english_only), language = "English", task = "transcribe"
    )
    assert tokenizer.eos_token_id == (50256 if english_only else 50257)
    _reset_english_only_whisper_prefix(SimpleNamespace(tokenizer = tokenizer))
    tokens = tokenizer.convert_ids_to_tokens(tokenizer("a").input_ids)
    language = [] if english_only else ["<|en|>", "<|transcribe|>"]
    assert tokens == [
        "<|startoftranscript|>",
        *language,
        "<|notimestamps|>",
        "a",
        "<|endoftext|>",
    ]
