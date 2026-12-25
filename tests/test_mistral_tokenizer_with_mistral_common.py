# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""mistral-common comes with vLLM and with the GGUF converter. Installing it must not change which tokenizer a
Mistral repo with a tokenizer.json gets: MistralCommonBackend refuses the chats that SFT and DPO train on."""

from __future__ import annotations

import json

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("unsloth")

from transformers.models.auto import tokenization_auto  # noqa: E402

if not hasattr(tokenization_auto, "_use_mistral_format"):
    pytest.skip(
        "this transformers never picks MistralCommonBackend by itself", allow_module_level = True
    )

TEMPLATE = "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
CHAT = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers

    import transformers.integrations.mistral.tokenizer as mistral

    # The choice only asks whether the package is there; the class itself is replaced below.
    monkeypatch.setattr(mistral, "is_mistral_common_available", lambda: True)
    monkeypatch.setitem(
        tokenization_auto.TOKENIZER_MAPPING_NAMES, "mistral", "MistralCommonBackend"
    )

    class MistralCommonBackend:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    find = tokenization_auto.tokenizer_class_from_name
    monkeypatch.setattr(
        tokenization_auto,
        "tokenizer_class_from_name",
        lambda name: MistralCommonBackend if name == "MistralCommonBackend" else find(name),
    )

    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "hello": 3,
        "world": 4,
        "user": 5,
        "assistant": 6,
        "[": 7,
        "]": 8,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": TEMPLATE,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "mistral", "architectures": ["MistralForCausalLM"]})
    )
    (tmp_path / "tekken.json").write_text("{}")
    return tmp_path


def _name(repo, **kwargs):
    return type(transformers.AutoTokenizer.from_pretrained(str(repo), **kwargs)).__name__


def test_a_repo_with_tokenizer_json_keeps_its_chat_template(repo):
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(repo))
    assert type(tokenizer).__name__ != "MistralCommonBackend"
    assert tokenizer.apply_chat_template(CHAT, tokenize = False) == "[user]hello[assistant]world"


def test_a_repo_with_only_tekken_json_still_uses_mistral_common(repo):
    (repo / "tokenizer.json").unlink()
    assert _name(repo) == "MistralCommonBackend"


def test_an_explicit_choice_wins(repo):
    assert _name(repo, mistral_format = True) == "MistralCommonBackend"
    assert _name(repo, mistral_format = False) != "MistralCommonBackend"
