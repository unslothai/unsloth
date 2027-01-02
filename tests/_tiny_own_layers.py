# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import torch

OWN_LAYERS = ("nemochonk", "deepseek_v41")


def save(
    name,
    path,
    tokenizer,
    vocab_size,
    wide = False,
    heads = 2,
):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [p for p in (os.path.dirname(here), here) if p not in sys.path]
    path = str(path)
    torch.manual_seed(0)
    if name == "nemochonk":
        import _nemochonk_reference
        from unsloth.models.nemochonk.convert import convert_checkpoint

        params = _nemochonk_reference.params(idx_topk = 6, heads = heads)
        params["vocab_size"] = vocab_size
        if wide:  # tensor parallelism halves whole 4-bit blocks
            params["hidden_dim"] = 128
        _nemochonk_reference.make(path + "_released", params)
        convert_checkpoint(path + "_released", path)
    else:
        import test_parallel_deepseek_v41_gloo as deepseek
        from unsloth.models.deepseek_v41.modeling import build_compressed_token_map

        token_map, distinct = build_compressed_token_map(tokenizer)
        assert len(token_map) <= vocab_size, (len(token_map), vocab_size)
        size = dict(moe_intermediate_size = 128) if wide else {}
        deepseek.build(
            **size, lora = False, vocab_size = vocab_size, engram_compressed_vocab_size = distinct
        ).save_pretrained(path)
    tokenizer.save_pretrained(path)
