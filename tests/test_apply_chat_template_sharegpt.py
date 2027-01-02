# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from datasets import Dataset
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from unsloth.chat_templates import apply_chat_template, to_sharegpt

ALPACA = """Below are some instructions that describe some tasks. Write responses that appropriately complete each request.

### Instruction:
{INPUT}

### Response:
{OUTPUT}"""


def _tokenizer():
    tok = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(
            models.WordLevel({"[UNK]": 0, "Hi": 1, "Hello": 2}, unk_token = "[UNK]")
        ),
        unk_token = "[UNK]",
        eos_token = "[UNK]",
    )
    tok.name_or_path = "tiny"
    return tok


def test_apply_chat_template_accepts_sharegpt_rows_from_to_sharegpt():
    tok = _tokenizer()
    sharegpt = to_sharegpt(Dataset.from_dict({"instruction": ["Hi"], "output": ["Hello"]}))
    assert sharegpt[0]["conversations"][0]["from"] == "human"

    rendered = apply_chat_template(sharegpt, tokenizer = tok, chat_template = ALPACA)
    text = rendered[0]["text"]
    assert "Hi" in text and "Hello" in text

    role_rows = Dataset.from_dict(
        {
            "conversations": [
                [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ]
            ]
        }
    )
    assert (
        apply_chat_template(role_rows, tokenizer = _tokenizer(), chat_template = ALPACA)[0]["text"]
        == text
    )
