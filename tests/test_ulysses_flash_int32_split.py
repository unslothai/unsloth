# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses packed flash attention keeps each flash-attn 2 varlen backward under the int32 dq_accum
limit: a row past it runs whole-document groups with rebased cu_seqlens, exactly; one document past
it alone raises a clear error instead of an illegal memory access. CPU, a one-rank gloo group, a
stub flash attention function that computes per-document causal attention."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist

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


def _flash_reference(q, k, v, cu):
    """[B, H, T, D] in, [B, T, H, D] out: causal attention inside each cu_seqlens segment."""
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim = 1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim = 1)
    bounds = cu.tolist()
    outs = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        outs.append(
            torch.nn.functional.scaled_dot_product_attention(
                q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop], is_causal = True
            )
        )
    return torch.cat(outs, dim = 2).transpose(1, 2)


def _run(
    group,
    monkeypatch,
    lengths,
    total,
    limit,
    *,
    buggy = True,
    implementation = "flash_attention_2",
):
    monkeypatch.setattr(ad, "_INT32_ELEMENTS", limit)
    monkeypatch.setattr(uh, "_flash_attn_dq_accum_int32", lambda: buggy)
    packing_utils.clear_packed_caches()
    calls = []

    def attention_fn(shard, q, k, v, mask, **kw):
        cu = kw["cu_seq_lens_q"]
        assert kw["max_length_q"] == max(int(x) for x in cu.diff())
        calls.append(ad._varlen_backward_dq_accum_elements(cu.numel() - 1, q.shape[2], HEADS, DIM))
        return _flash_reference(q, k, v, cu), None

    torch.manual_seed(0)
    q, k, v = (
        torch.randn(1, heads, total, DIM, requires_grad = True)
        for heads in (HEADS, KV_HEADS, KV_HEADS)
    )
    packed = torch.tensor(lengths, dtype = torch.int32)
    module = _Attn().train()
    out, _ = uh._ulysses_hf_attention(
        module,
        q,
        k,
        v,
        None,
        group = group,
        attention_fn = attention_fn,
        implementation = implementation,
        packed_seq_lengths = packed,
    )
    return (q, k, v), out, calls


LENGTHS, TOTAL = [5, 1, 7, 3, 3, 9, 2, 4, 6, 1], 44  # cp padding tail of 3 tokens
# Whole row: (44 + 128 * 11) * 4 * 32 = 185,856 elements; a few documents per group fit 80,000.
LIMIT = 80_000


def test_overflowing_row_runs_flash_in_document_groups(group, monkeypatch):
    stats = getattr(uh, "ULYSSES_INT32_SPLIT_STATS", {"split": 0})
    before = stats["split"]
    (q, k, v), out, calls = _run(group, monkeypatch, LENGTHS, TOTAL, LIMIT)
    assert len(calls) > 1 and all(elements < LIMIT for elements in calls), calls
    assert stats["split"] == before + 1

    q2, k2, v2 = (x.detach().clone().requires_grad_() for x in (q, k, v))
    cu = torch.tensor([0, 5, 6, 13, 16, 19, 28, 30, 34, 40, 41, 44])
    reference = _flash_reference(q2, k2, v2, cu)
    torch.testing.assert_close(out, reference, rtol = 0, atol = 0)
    grad = torch.randn_like(reference)
    out.backward(grad)
    reference.backward(grad)
    for a, b in ((q, q2), (k, k2), (v, v2)):
        torch.testing.assert_close(a.grad, b.grad, rtol = 0, atol = 0)


def test_one_document_past_the_limit_raises_a_clear_error(group, monkeypatch):
    # One 30-token document alone: (30 + 128) * 4 * 32 = 20,224 elements.
    with pytest.raises(RuntimeError, match = "indexes past int32"):
        _run(group, monkeypatch, [30, 2], 32, 20_000)


def test_row_under_the_limit_is_one_flash_call(group, monkeypatch):
    _, _, calls = _run(group, monkeypatch, LENGTHS, TOTAL, 2**31)
    assert len(calls) == 1


def test_guard_kill_switch_keeps_one_call(group, monkeypatch):
    monkeypatch.setattr(ad, "_VARLEN_INT32_GUARD_DISABLED", True)
    _, _, calls = _run(group, monkeypatch, LENGTHS, TOTAL, LIMIT)
    assert len(calls) == 1


@pytest.mark.parametrize("n_docs, calls_expected", [(8126, 1), (8127, 2)])
def test_real_limit_boundary(group, monkeypatch, n_docs, calls_expected):
    monkeypatch.setattr(uh, "_flash_attn_dq_accum_int32", lambda: True)
    # 16 heads x 128, 8192 rows: 8127 one-token documents + pad tail is exactly 2**31 elements.
    packing_utils.clear_packed_caches()
    calls = []

    def attention_fn(shard, q, k, v, mask, **kw):
        cu = kw["cu_seq_lens_q"]
        calls.append(ad._varlen_backward_dq_accum_elements(cu.numel() - 1, q.shape[2], 16, 128))
        return q.transpose(1, 2), None

    total = 8192
    q = torch.zeros(1, 16, total, 128, dtype = torch.bfloat16, requires_grad = True)
    k = torch.zeros(1, 8, total, 128, dtype = torch.bfloat16, requires_grad = True)
    module = _Attn().train()
    module.num_key_value_groups = 2
    uh._ulysses_hf_attention(
        module,
        q,
        k,
        k,
        None,
        group = group,
        attention_fn = attention_fn,
        implementation = "flash_attention_2",
        packed_seq_lengths = torch.ones(n_docs, dtype = torch.int32),
    )
    assert len(calls) == calls_expected
    assert all(elements < 2**31 for elements in calls), calls


def test_fixed_flash_attn_keeps_one_call(group, monkeypatch):
    _, _, calls = _run(group, monkeypatch, LENGTHS, TOTAL, LIMIT, buggy = False)
    assert len(calls) == 1
    _, _, calls = _run(group, monkeypatch, [30, 2], 32, 20_000, buggy = False)
    assert len(calls) == 1


def test_hub_kernel_keeps_one_call(group, monkeypatch):
    _, _, calls = _run(
        group, monkeypatch, LENGTHS, TOTAL, LIMIT, implementation = "kernels-community/flash-attn2"
    )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "installed, buggy",
    [("2.7.4.post1", True), ("2.8.0", False), ("2.8.3", False), (None, False)],
)
def test_flash_attn_version_probe(monkeypatch, installed, buggy):
    import importlib.metadata

    def version(name):
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", version)
    uh._flash_attn_dq_accum_int32.cache_clear()
    try:
        assert uh._flash_attn_dq_accum_int32() is buggy
    finally:
        uh._flash_attn_dq_accum_int32.cache_clear()
