# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One BOS for RL prompts already rendered with apply_chat_template(tokenize = False)."""

import os

__all__ = ["tokenize_prompts"]


def _doubles_bos(processing_class, tokenizer):
    # Not for tokenizers that add no BOS (Gemma 4) or read "<s>" as plain characters (mistral-common).
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    ids = processing_class(text = [tokenizer.bos_token], return_tensors = None)["input_ids"][0]
    ids = list(ids[:-1] if ids[-1] == eos else ids)
    return bos != eos and ids == [bos, bos]


def tokenize_prompts(
    processing_class,
    prompts,
    add_special_tokens = None,
    **kwargs,
):
    """processing_class(text = prompts), where a row whose text starts with BOS gets no second one.

    The rule is per row and the one SFT uses: such a row is tokenized with add_special_tokens = False. Batches
    without such a row take the plain call. TRL after 1.20 passes add_special_tokens, chosen from the first row for
    the whole batch; only UNSLOTH_RL_SINGLE_BOS = 0, which turns this off, keeps that."""
    if os.environ.get("UNSLOTH_RL_SINGLE_BOS", "1") == "0":
        if add_special_tokens is not None:
            kwargs["add_special_tokens"] = add_special_tokens
        return processing_class(text = prompts, **kwargs)
    tokenizer = (
        processing_class
        if hasattr(processing_class, "bos_token")
        else getattr(processing_class, "tokenizer", None)
    )
    bos = getattr(tokenizer, "bos_token", None)
    rendered = [isinstance(x, str) and x.startswith(bos) for x in prompts] if bos else []
    if not any(rendered) or not _doubles_bos(processing_class, tokenizer):
        return processing_class(text = prompts, **kwargs)
    if all(rendered):
        return processing_class(text = prompts, add_special_tokens = False, **kwargs)
    rows = [None] * len(prompts)
    for flag, extra in ((True, {"add_special_tokens": False}), (False, {})):
        index = [i for i, x in enumerate(rendered) if x is flag]
        ids = processing_class(
            text = [prompts[i] for i in index], padding = False, return_tensors = None, **extra
        )["input_ids"]
        for i, row in zip(index, ids):
            rows[i] = row
    if not kwargs.get("padding"):
        return {"input_ids": rows}
    return tokenizer.pad({"input_ids": rows}, **kwargs)
