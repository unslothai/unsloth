# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tiny random checkpoints of the models whose layers Unsloth ships, for the context parallel tests."""

import os
import sys

import torch

OWN_LAYERS = ("nemochonk", "deepseek_v41")


def save(name, path, tokenizer, vocab_size):
    """Write a tiny ``name`` checkpoint and ``tokenizer`` to ``path``."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [p for p in (os.path.dirname(here), here) if p not in sys.path]
    path = str(path)
    torch.manual_seed(0)
    if name == "nemochonk":
        import _nemochonk_reference
        from unsloth.models.nemochonk.convert import convert_checkpoint

        params = _nemochonk_reference.params(idx_topk = 6)
        params["vocab_size"] = vocab_size
        _nemochonk_reference.make(path + "_released", params)
        convert_checkpoint(path + "_released", path)
    else:
        from test_parallel_deepseek_v41_gloo import build
        from unsloth.models.deepseek_v41.modeling import build_compressed_token_map

        token_map, distinct = build_compressed_token_map(tokenizer)
        assert len(token_map) <= vocab_size, (len(token_map), vocab_size)
        build(
            lora = False, vocab_size = vocab_size, engram_compressed_vocab_size = distinct
        ).save_pretrained(path)
    tokenizer.save_pretrained(path)
