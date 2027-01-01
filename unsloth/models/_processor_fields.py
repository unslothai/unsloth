# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Special tokens of a processor that the trainer loaded itself or that did not come from FastVisionModel."""

_FIELDS = ("bos_token", "bos_token_id", "eos_token", "eos_token_id", "pad_token", "pad_token_id")


def show_tokenizer_fields(processor):
    """Processors keep these fields on their tokenizer. FastVisionModel copies them out, and the GRPO loss reads them."""
    tokenizer = getattr(processor, "tokenizer", None)
    for name in () if tokenizer is None else _FIELDS:
        # Tokenizer first: reading pad_token raises on a mistral-common one without a pad (Transformers 4).
        if hasattr(tokenizer, name) and not hasattr(processor, name):
            setattr(processor, name, getattr(tokenizer, name))
