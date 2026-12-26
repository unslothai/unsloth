# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


def _zoo_chunks_tt_heads(monkeypatch, on):
    ce = pytest.importorskip("unsloth_zoo.fused_losses.cross_entropy_loss")
    if not hasattr(ce, "_TT_HEAD_CHUNKED") or llama_module._zoo_trainable_tokens_head_parts is None:
        pytest.skip("this unsloth_zoo has no chunked trainable tokens head loss")
    monkeypatch.setattr(ce, "_TT_HEAD_CHUNKED", on)


def test_fused_branch_hands_a_chunkable_head_to_the_loss_unmerged(merges, monkeypatch):
    _zoo_chunks_tt_heads(monkeypatch, True)
    head = _head()
    weight, _ = llama_module.output_head_weight(head)
    hidden = torch.randn(2, 3, H)
    # The live adapter alone would keep the full-logits branch; the zoo loss scores it from base weight + rows.
    assert llama_module.output_head_not_fusable(head)
    assert not llama_module.output_head_ce_not_fusable(head)
    out_hidden, fused_weight = llama_module.fake_quantize_lm_head_inputs(head, hidden, weight)
    assert merges[0] == 0 and out_hidden is hidden and fused_weight is None


def test_fused_branch_without_the_chunked_loss_gets_the_merged_weight(merges, monkeypatch):
    _zoo_chunks_tt_heads(monkeypatch, False)
    head = _head()
    assert llama_module.output_head_ce_not_fusable(head)
    weight, _ = llama_module.output_head_weight(head)
    hidden = torch.randn(2, 3, H)
    out_hidden, fused_weight = llama_module.fake_quantize_lm_head_inputs(head, hidden, weight)
    assert merges[0] == 1 and out_hidden is hidden
    assert torch.equal(fused_weight, head.weight) and fused_weight.requires_grad


def test_chunked_head_loss_matches_the_heads_forward(merges, monkeypatch):
    _zoo_chunks_tt_heads(monkeypatch, True)
    from unsloth_zoo.fused_losses import unsloth_fused_ce_loss

    head = _head(torch.float64)
    delta = head.token_adapter.trainable_tokens_delta["default"]
    hidden = torch.randn(2, 7, H, dtype = torch.float64)
    labels = torch.randint(0, V, (2, 7))
    labels[:, 3] = 5
    h = hidden.clone().requires_grad_(True)
    loss = unsloth_fused_ce_loss(
        trainer = None,
        hidden_states = h,
        lm_head_weight = None,
        lm_head_bias = None,
        labels = labels,
        torch_compile = False,
        lm_head_module = head,
    )
    got = torch.autograd.grad(loss, (h, delta))
    assert merges[0] == 0
    h2 = hidden.clone().requires_grad_(True)
    logits = head(h2)[:, :-1].float()
    want_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), labels[:, 1:].reshape(-1))
    want = torch.autograd.grad(want_loss, (h2, delta))
    torch.testing.assert_close(loss.float(), want_loss, rtol = 1e-6, atol = 1e-7)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w.to(g.dtype), rtol = 1e-5, atol = 1e-7)


def test_disabled_plain_and_packed_heads_keep_their_weight(merges):
    head = _head()
    head.enable_adapters(False)
    weight, meta = llama_module.output_head_weight(head)
    assert weight is meta and weight is head.token_adapter.base_layer.weight and merges[0] == 0
    plain = torch.nn.Linear(H, V, bias = False)
    assert llama_module.output_head_weight(plain) == (plain.weight, plain.weight)
    assert llama_module.fake_quantize_lm_head_inputs(plain, None, None) == (None, None)
