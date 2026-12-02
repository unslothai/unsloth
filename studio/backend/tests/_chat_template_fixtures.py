# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Offline tokenizers carrying real chat templates: byte-level vocab plus each family's special tokens."""

import json
from pathlib import Path

import pytest

FAMILIES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "chat_template_families.json").read_text(
        encoding = "utf-8"
    )
)


def byte_level_tokenizer(
    chat_template,
    special_tokens,
    bos_token = None,
    eos_token = None,
):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    backend = tokenizers.Tokenizer(
        tokenizers.models.BPE({c: i for i, c in enumerate(alphabet)}, [])
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, bos_token = bos_token, eos_token = eos_token
    )
    extra = [t for t in special_tokens if t.strip() and t not in (bos_token, eos_token)]
    tokenizer.add_special_tokens({"additional_special_tokens": extra})
    tokenizer.chat_template = chat_template
    return tokenizer


def family_tokenizer(name):
    family = FAMILIES[name]
    return byte_level_tokenizer(
        family["chat_template"], family["special_tokens"], family["bos_token"], family["eos_token"]
    )
