# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    """Per-row BOS dedup, as SFT does; a caller's add_special_tokens is honored only with pictures or UNSLOTH_RL_SINGLE_BOS = 0."""
    single = os.environ.get("UNSLOTH_RL_SINGLE_BOS", "1") != "0"
    tokenizer = getattr(processing_class, "tokenizer", None)
    if not hasattr(tokenizer, "bos_token_id"):
        tokenizer = (
            processing_class  # a tokenizer; processors have no pad() for the mixed rows below
        )
    bos = getattr(tokenizer, "bos_token", None)
    rendered = [isinstance(x, str) and x.startswith(bos) for x in prompts] if bos else []
    if not single or kwargs.get("images") is not None:
        # One call: rows tokenized apart would lose their pictures.
        if single and add_special_tokens is None and rendered and all(rendered):
            add_special_tokens = False if _doubles_bos(tokenizer, tokenizer) else None
        if add_special_tokens is not None:
            kwargs["add_special_tokens"] = add_special_tokens
        return processing_class(text = prompts, **kwargs)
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
