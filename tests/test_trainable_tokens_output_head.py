# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A PEFT TrainableTokensWrapper (trainable_token_indices / new tokens on the head) builds a merged [V, H] copy of
the head on every .weight read. CausalLM_fast_forward read it once per step for dtype / device only and held the
copy across the whole loss; output_head_weight now answers from the base weight and the fused branch alone merges."""

from __future__ import annotations

import contextlib

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.models import llama as llama_module

pytest.importorskip("peft")
layer_module = pytest.importorskip("peft.tuners.trainable_tokens.layer")
other = pytest.importorskip("peft.utils.other")
TrainableTokensWrapper = getattr(other, "TrainableTokensWrapper", None)
if TrainableTokensWrapper is None:
    pytest.skip(
        reason = "PEFT before trainable_token_indices has no TrainableTokensWrapper to test",
        allow_module_level = True,
    )

V, H = 64, 16


@pytest.fixture
def merges(monkeypatch):
    count = [0]
    real = layer_module.TrainableTokensLayer.get_merged_weights

    def spy(self, *args, **kwargs):
        count[0] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(layer_module.TrainableTokensLayer, "get_merged_weights", spy)
    return count


def _head(dtype = torch.float32):
    torch.manual_seed(0)
    base = torch.nn.Linear(H, V, bias = False).to(dtype).requires_grad_(False)
    head = TrainableTokensWrapper(base, "default", token_indices = [2, 5, 9])
    with torch.no_grad():
        head.token_adapter.trainable_tokens_delta["default"].add_(1.0)
    return head


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["grad", "no_grad", "inference_mode"])
def test_output_head_weight_does_not_merge(dtype, mode, merges):
    head = _head(dtype)
    grad_mode = {"no_grad": torch.no_grad, "inference_mode": torch.inference_mode}.get(
        mode, contextlib.nullcontext
    )
    with grad_mode():
        weight, meta = llama_module.output_head_weight(head)
        assert merges[0] == 0 and weight is None
        merged = head.weight
        assert (meta.dtype, meta.device, meta.requires_grad, meta.shape) == (
            merged.dtype,
            merged.device,
            merged.requires_grad,
            merged.shape,
        )
    assert meta.requires_grad == (mode == "grad")


def test_fused_branch_still_gets_the_merged_weight(merges):
    head = _head()
    weight, _ = llama_module.output_head_weight(head)
    hidden = torch.randn(2, 3, H)
    out_hidden, fused_weight = llama_module.fake_quantize_lm_head_inputs(head, hidden, weight)
    assert merges[0] == 1 and out_hidden is hidden
    assert torch.equal(fused_weight, head.weight) and fused_weight.requires_grad


def test_disabled_plain_and_packed_heads_keep_their_weight(merges):
    head = _head()
    head.enable_adapters(False)
    weight, meta = llama_module.output_head_weight(head)
    assert weight is meta and weight is head.token_adapter.base_layer.weight and merges[0] == 0
    plain = torch.nn.Linear(H, V, bias = False)
    assert llama_module.output_head_weight(plain) == (plain.weight, plain.weight)
    assert llama_module.fake_quantize_lm_head_inputs(plain, None, None) == (None, None)
