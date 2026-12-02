# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed Qwen4Exp (Qwen3.8-Flash-Next) PLE keeps documents apart, on a tiny random model built
from the real transformers classes. GDN gets exact per-document reference kernels so PLE is the
only mixer that could leak."""

import importlib.util
import inspect
import sys

import pytest
import torch

"""transformers 5.25 passes Qwen4Exp's decoder kwargs (output_router_logits, ...) on to the PLE layer's short conv
and n-gram embedding. The packing wrappers around both must take them, pass them on outside a packed batch, and
keep working when none come (transformers <= 5.24)."""

import types

import torch

from unsloth.utils.packing import _wrap_ple_boundaries


def _module(seen):
    def short_conv(hidden_states, past_key_values, **kwargs):
        seen.append(("conv", kwargs))
        return hidden_states + 1

    def embedding(input_ids, past_key_values, **kwargs):
        seen.append(("embedding", kwargs))
        return input_ids * 2

    module = types.SimpleNamespace(
        _short_conv = short_conv,
        ple_embedding = types.SimpleNamespace(forward = embedding, context_len = 3, eos_token_id = 0),
        short_conv_state_len = 2,
        _unsloth_varlen = None,
    )
    _wrap_ple_boundaries(module)
    return module


def test_ple_packing_wrappers_take_decoder_kwargs():
    seen = []
    module = _module(seen)
    x = torch.zeros(1, 4, 2)
    ids = torch.ones(1, 4, dtype = torch.long)
    assert torch.equal(module._short_conv(x, None, output_router_logits = True), x + 1)
    assert torch.equal(module.ple_embedding.forward(ids, None, output_router_logits = True), ids * 2)
    assert torch.equal(module._short_conv(x, None), x + 1)
    assert torch.equal(module.ple_embedding.forward(ids, None), ids * 2)
    assert seen == [
        ("conv", {"output_router_logits": True}),
        ("embedding", {"output_router_logits": True}),
        ("conv", {}),
        ("embedding", {}),
    ]
