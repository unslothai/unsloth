# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""get_chat_template must keep the pad patch_tokenizer heals when it rebuilds the vocab to map EOS."""

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from unsloth.chat_templates import get_chat_template


def _tokenizer(pad_token):
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "<|im_start|>": 4, "<|im_end|>": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object = backend,
        bos_token = "<s>",
        eos_token = "</s>",
        unk_token = "<unk>",
        pad_token = pad_token,
    )


@pytest.mark.parametrize("pad_token", [None, "<|im_end|>"])
def test_mapped_eos_keeps_healed_pad(pad_token):
    tokenizer = get_chat_template(_tokenizer(pad_token), "chatml", map_eos_token = True)

    assert tokenizer.eos_token == "<|im_end|>"
    assert tokenizer.pad_token_id is not None
    assert tokenizer.pad_token_id != tokenizer.eos_token_id


def test_mapped_eos_keeps_valid_pad():
    tokenizer = get_chat_template(_tokenizer("<unk>"), "chatml", map_eos_token = True)

    assert tokenizer.pad_token == "<unk>"
    assert tokenizer.bos_token == "<s>"
