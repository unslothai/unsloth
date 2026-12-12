# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


def test_ple_packed_call_drops_decoder_kwargs():
    seen = []
    module = _module(seen)
    # Two packed documents of length 2: seq_idx [[0, 0, 1, 1]], cu_seqlens [0, 2, 4].
    module._unsloth_varlen = (
        torch.tensor([0, 2, 4], dtype = torch.int32),
        torch.tensor([[0, 0, 1, 1]], dtype = torch.int32),
    )
    x = torch.zeros(1, 4, 2)
    ids = torch.ones(1, 4, dtype = torch.long)
    assert torch.equal(module._short_conv(x, None, output_router_logits = True), x + 1)
    assert torch.equal(module.ple_embedding.forward(ids, None, output_router_logits = True), ids * 2)
    assert seen == [("conv", {}), ("embedding", {})]
    assert module._unsloth_varlen_conv_hit and module._unsloth_varlen_embedding_hit


def test_ple_packed_output_and_varlen_carry_dynamic_marks():
    # The packed call is compiler-disabled, so a compiled PLE layer graph-breaks there and its resume restarts from
    # this eager output: unmarked, it compiled the first batch's token length static and recompiled on the second.
    from unsloth.utils.packing import _mark_varlen_dynamic

    module = _module([])
    varlen = (
        torch.tensor([0, 2, 4], dtype = torch.int32),
        torch.tensor([[0, 0, 1, 1]], dtype = torch.int32),
    )
    _mark_varlen_dynamic(varlen)
    assert getattr(varlen[0], "_dynamo_weak_dynamic_indices", set()) == {0}
    assert getattr(varlen[1], "_dynamo_weak_dynamic_indices", set()) == {1}
    module._unsloth_varlen = varlen
    out = module._short_conv(torch.zeros(1, 4, 2), None)
    ids = module.ple_embedding.forward(torch.ones(1, 4, dtype = torch.long), None)
    assert 1 in getattr(out, "_dynamo_weak_dynamic_indices", set())
    assert 1 in getattr(ids, "_dynamo_weak_dynamic_indices", set())
