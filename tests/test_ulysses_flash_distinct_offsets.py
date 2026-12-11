# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses packed Flash attention hands the varlen entry two distinct int32 offset tensors with equal values:
a Flash autograd Function that saves both offsets rejects one tensor passed twice under torch.compile
("autograd.Function.apply: duplicate tensor input"), a graph break per layer and an error under fullgraph.
The pair is built once per batch and shared by every layer; the int32 document-group split keeps a distinct
pair per group. CPU, a one-rank gloo group, a stub Flash autograd Function."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

import unsloth  # noqa: F401
from unsloth.utils import attention_dispatch as ad
from unsloth.utils import packing as packing_utils
from unsloth.utils import ulysses_hybrid as uh

HEADS, KV_HEADS, DIM = 4, 2, 8


@pytest.fixture(scope = "module")
def group():
    if dist.is_initialized():
        yield dist.group.WORLD
        return
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(
            "gloo", init_method = "file://" + os.path.join(tmp, "store"), rank = 0, world_size = 1
        )
        try:
            yield dist.group.WORLD
        finally:
            dist.destroy_process_group()


class _Attn(torch.nn.Module):
    is_causal = True
    num_key_value_groups = HEADS // KV_HEADS
    sliding_window = None


class _Flash(torch.autograd.Function):
    """Saves both offsets, as flash-attn's varlen Function does."""

    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k):
        ctx.save_for_backward(q, k, v, cu_q, cu_k)
        return q * k + v

    @staticmethod
    def backward(ctx, grad):
        q, k, v, _, _ = ctx.saved_tensors
        return grad * k, grad * q, grad, None, None


def _block(x, cu_q, cu_k):
    return _Flash.apply(x, x * 2, x * 3, cu_q, cu_k).sum()


def _compiled_backward(cu_q, cu_k):
    torch._dynamo.reset()
    compiled = torch.compile(_block, fullgraph = True, backend = "eager")
    x = torch.randn(cu_q.numel(), 4, requires_grad = True)
    checkpoint(compiled, x, cu_q, cu_k, use_reentrant = False).backward()
    assert x.grad is not None


def _layers(
    group,
    lengths,
    total,
    layers,
    monkeypatch = None,
    limit = None,
):
    packing_utils.clear_packed_caches()
    if limit is not None:
        monkeypatch.setattr(ad, "_INT32_ELEMENTS", limit)
        monkeypatch.setattr(uh, "_flash_attn_dq_accum_int32", lambda: True)
    seen = []

    def attention_fn(shard, q, k, v, mask, **kw):
        seen.append((kw["cu_seq_lens_q"], kw["cu_seq_lens_k"]))
        return q.transpose(1, 2), None

    torch.manual_seed(0)
    q = torch.randn(1, HEADS, total, DIM)
    k = torch.randn(1, KV_HEADS, total, DIM)
    packed = torch.tensor(lengths, dtype = torch.int32)
    packing_utils.get_packed_info_from_kwargs({"packed_seq_lengths": packed}, q.device)
    for _ in range(layers):
        uh._ulysses_hf_attention(
            _Attn().train(),
            q,
            k,
            k,
            None,
            group = group,
            attention_fn = attention_fn,
            implementation = "flash_attention_2",
            packed_seq_lengths = packed,
        )
    return seen


def test_duplicate_offsets_break_a_compiled_flash_function():
    # The contract this fix follows: the same tensor twice fails, equal-valued distinct tensors pass.
    cu = torch.tensor([0, 3, 8], dtype = torch.int32)
    with pytest.raises(Exception, match = "duplicate tensor input"):
        _compiled_backward(cu, cu)
    _compiled_backward(cu, cu.clone())


@pytest.mark.parametrize(
    "lengths, total, cu",
    [([5, 7, 3], 16, [0, 5, 12, 15, 16]), ([5, 7, 4], 16, [0, 5, 12, 16])],
    ids = ["cp_pad_tail", "no_tail"],
)
def test_packed_flash_offsets_are_distinct_and_built_once(group, lengths, total, cu):
    seen = _layers(group, lengths, total, layers = 4)
    assert len(seen) == 4
    pointers = set()
    for cu_q, cu_k in seen:
        assert cu_q is not cu_k
        assert cu_q.dtype == cu_k.dtype == torch.int32
        assert cu_q.is_contiguous() and cu_k.is_contiguous()
        assert cu_q.tolist() == cu_k.tolist() == cu
        pointers.add((cu_q.data_ptr(), cu_k.data_ptr()))
    # One pair per batch, shared by every layer.
    assert len(pointers) == 1
    _compiled_backward(*seen[0])


def test_int32_split_groups_get_distinct_offsets(group, monkeypatch):
    # Same row as test_ulysses_flash_int32_split: a few documents per group under the limit.
    seen = _layers(group, [5, 1, 7, 3, 3, 9, 2, 4, 6, 1], 44, 1, monkeypatch, limit = 80_000)
    assert len(seen) > 1
    for cu_q, cu_k in seen:
        assert cu_q is not cu_k and cu_q.tolist() == cu_k.tolist() and cu_q[0] == 0
        assert cu_q.is_contiguous() and cu_k.is_contiguous()
        _compiled_backward(cu_q, cu_k)


def test_inference_pair_is_not_cached_for_training():
    packing_utils.clear_packed_caches()
    packed = torch.tensor([5, 7, 3], dtype = torch.int32)
    info = packing_utils.get_packed_info_from_kwargs({"packed_seq_lengths": packed}, "cpu")
    with torch.inference_mode():
        pair, _ = packing_utils.cover_padded_cu_seqlens_qk(info, 16)
        assert torch.is_inference(pair)
    pair, longest = packing_utils.cover_padded_cu_seqlens_qk(info, 16)
    assert not torch.is_inference(pair) and longest == 7
    assert pair.tolist() == [[0, 5, 12, 15, 16]] * 2
    assert packing_utils.cover_padded_cu_seqlens_qk(info, 16)[0] is pair


def test_fullgraph_checkpointed_ulysses_flash_backward(group):
    # The whole Ulysses attention under fullgraph compile and non-reentrant checkpointing, Flash entry
    # a Function saving both offsets: the duplicate offset broke this trace.
    packing_utils.clear_packed_caches()
    packed = torch.tensor([5, 7, 3], dtype = torch.int32)
    packing_utils.get_packed_info_from_kwargs({"packed_seq_lengths": packed}, "cpu")

    def attention_fn(shard, q, k, v, mask, **kw):
        out = _Flash.apply(q, q * 2, q * 3, kw["cu_seq_lens_q"], kw["cu_seq_lens_k"])
        return out.transpose(1, 2) + (k.sum() + v.sum()), None

    def layer(q, k, v):
        return uh._ulysses_hf_attention(
            _Attn().train(),
            q,
            k,
            v,
            None,
            group = group,
            attention_fn = attention_fn,
            implementation = "flash_attention_2",
            packed_seq_lengths = packed,
        )[0]

    torch.manual_seed(0)
    q = torch.randn(1, HEADS, 16, DIM, requires_grad = True)
    k, v = (torch.randn(1, KV_HEADS, 16, DIM, requires_grad = True) for _ in range(2))
    expected = layer(q, k, v)  # eager: builds the per batch metadata, as the first layer does
    grads = torch.autograd.grad(expected.sum(), (q, k, v))
    torch._dynamo.reset()
    compiled = torch.compile(layer, fullgraph = True, backend = "eager")
    for _ in range(2):  # two layers share the batch's offsets
        out = checkpoint(compiled, q, k, v, use_reentrant = False)
        torch.testing.assert_close(out, expected, rtol = 0, atol = 0)
        for a, b in zip(torch.autograd.grad(out.sum(), (q, k, v)), grads):
            torch.testing.assert_close(a, b, rtol = 0, atol = 0)
