# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import pathlib

import pytest

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from transformers import AutoTokenizer, tokenization_utils_base  # noqa: E402
from transformers.models.auto import tokenization_auto  # noqa: E402

FILE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "_tokenizer_versions.py"
WORDS = ["<unk>", "<s>", "</s>", "<pad>", "<audio>", "<image>", "hello", "world"]
# What Transformers 5 writes into every tokenizer_config.json.
NEW = {
    "backend": "tokenizers",
    "is_local": True,
    "local_files_only": True,
    "bos_token": "<s>",
    "eos_token": "</s>",
    "pad_token": "<pad>",
    "unk_token": "<unk>",
    "model_max_length": 128,
}


@pytest.fixture
def fixed(monkeypatch):
    base = tokenization_utils_base.PreTrainedTokenizerBase
    monkeypatch.setattr(base, "_from_pretrained", base.__dict__["_from_pretrained"])
    name = "tokenizer_class_from_name"
    monkeypatch.setattr(tokenization_auto, name, getattr(tokenization_auto, name))
    spec = importlib.util.spec_from_file_location("_tokenizer_versions", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.fix_transformers_tokenizers_of_other_versions()
    return module


def _write(
    folder,
    config,
    bos = False,
):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors

    backend = Tokenizer(models.BPE({w: i for i, w in enumerate(WORDS)}, [], unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens([AddedToken(w, special = True) for w in WORDS[:6]])
    backend.add_tokens(WORDS[6:])
    if bos:
        backend.post_processor = processors.TemplateProcessing(
            single = "<s> $A", pair = "<s> $A $B", special_tokens = [("<s>", 1)]
        )
    folder.mkdir()
    backend.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({**NEW, **config}), encoding = "utf-8")
    return str(folder)


@pytest.mark.parametrize("bos", [True, False])
def test_the_generic_class_of_transformers_5_loads(fixed, tmp_path, bos):
    folder = _write(tmp_path / "saved", {"tokenizer_class": "TokenizersBackend"}, bos = bos)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    ids = [1] * bos + [6, 7]
    assert tokenizer("hello world")["input_ids"] == ids
    assert (tokenizer.bos_token, tokenizer.eos_token, tokenizer.pad_token) == (
        "<s>",
        "</s>",
        "<pad>",
    )
    tokenizer.save_pretrained(tmp_path / "again")
    assert AutoTokenizer.from_pretrained(tmp_path / "again")("hello world")["input_ids"] == ids


def test_listed_and_named_special_tokens_stay_special(fixed, tmp_path):
    config = {
        "tokenizer_class": "TokenizersBackend",
        "extra_special_tokens": ["<audio>"],
        "model_specific_special_tokens": {"image_token": "<image>"},
    }
    tokenizer = AutoTokenizer.from_pretrained(_write(tmp_path / "saved", config))
    assert {"<audio>", "<image>"} <= set(tokenizer.all_special_tokens)
    assert (tokenizer.image_token, tokenizer.image_token_id) == ("<image>", 5)
    assert tokenizer.decode([4, 6, 5, 7], skip_special_tokens = True).split() == ["hello", "world"]


@pytest.mark.skipif(int(transformers.__version__.split(".")[0]) >= 5, reason = "reads its own files")
@pytest.mark.parametrize("bos", [True, False])
def test_a_llama_tokenizer_adds_a_bos_only_when_the_file_does(fixed, tmp_path, bos):
    folder = _write(tmp_path / "saved", {"tokenizer_class": "LlamaTokenizer"}, bos = bos)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    assert type(tokenizer).__name__ == "LlamaTokenizerFast"
    assert tokenizer("hello world")["input_ids"] == [1] * bos + [6, 7]


def test_files_of_transformers_4_are_left_alone(fixed):
    old = {k: v for k, v in NEW.items() if k not in ("backend", "is_local", "local_files_only")}
    old.update(tokenizer_class = "PreTrainedTokenizerFast", additional_special_tokens = ["<audio>"])
    assert fixed._for_transformers_4({**old, "extra_special_tokens": {}}, None) is None
    assert fixed._for_transformers_4(old, None) is None


def test_fields_of_the_file_win_over_what_the_tokenizer_json_says(fixed, tmp_path):
    folder = _write(tmp_path / "saved", {}, bos = True)
    config = {**NEW, "tokenizer_class": "GemmaTokenizer", "add_bos_token": False}
    config = fixed._for_transformers_4(config, folder + "/tokenizer.json")
    assert (config["add_bos_token"], config["add_eos_token"]) == (False, False)
    assert not {"backend", "is_local", "local_files_only"} & set(config)


@pytest.mark.parametrize("words", [1, 5000])
def test_only_the_post_processor_is_read(fixed, tmp_path, words):
    # Longer than the part that is read first, then the whole file is parsed.
    post_processor = {"type": "Other", "words": ['a "post_processor": word'] * words}
    data = {"added_tokens": ['"post_processor": 1'], "post_processor": post_processor, "model": {}}
    path = tmp_path / "tokenizer.json"
    for indent in (None, 2):
        path.write_text(json.dumps(data, indent = indent), encoding = "utf-8")
        assert fixed._read_post_processor(path) == post_processor
    path.write_text("{}", encoding = "utf-8")
    assert fixed._read_post_processor(path) is None
