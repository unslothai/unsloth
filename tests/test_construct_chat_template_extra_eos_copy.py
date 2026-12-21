# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from unsloth.chat_templates import construct_chat_template

ALPACA = """Below are some instructions that describe some tasks. Write responses that appropriately complete each request.

### Instruction:
{INPUT}

### Response:
{OUTPUT}

### Instruction:
{INPUT}

### Response:
{OUTPUT}"""


def test_construct_chat_template_does_not_mutate_the_caller_extra_eos_tokens():
    tok = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(
            models.WordLevel({"[UNK]": 0, "</s>": 1, "<|myeos|>": 2}, unk_token = "[UNK]")
        ),
        unk_token = "[UNK]",
        eos_token = "</s>",
    )
    tok.name_or_path = "tiny"
    tokens = ["<|myeos|>"]
    construct_chat_template(tok, ALPACA, extra_eos_tokens = tokens)
    assert tokens == ["<|myeos|>"]
    construct_chat_template(tok, ALPACA, extra_eos_tokens = tokens)
    assert tokens == ["<|myeos|>"]
