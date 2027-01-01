# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.utils import attention_dispatch as AD
from unsloth.utils import hf_packed_attention as HP

LENGTHS = (3, 7, 5)


class _CudaLooking(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _info(lengths = LENGTHS):
    from unsloth.utils.packing import get_packed_info_from_kwargs
    lengths = torch.tensor(lengths, dtype = torch.int32)
    return get_packed_info_from_kwargs({"packed_seq_lengths": lengths}, torch.device("cpu"))


def _qkv(
    total,
    heads = 4,
    kv_heads = 2,
    head_dim = 16,
):
    generator = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(1, h, total, head_dim, generator = generator).as_subclass(_CudaLooking)
        for h in (heads, kv_heads, kv_heads)
    )


@pytest.fixture
def no_flash_card(monkeypatch):
    calls = []

    def kernel(
        q,
        k,
        v,
        cu_seqlens,
        max_seqlen,
        scale,
        window,
        causal = True,
    ):
        lengths = torch.diff(cu_seqlens).tolist()
        assert max_seqlen >= max(lengths)
        calls.append((tuple(lengths), window, causal))
        q, k, v = (x.as_subclass(torch.Tensor) for x in (q, k, v))
        return HP._document_reference(q, k, v, lengths, scale, window, causal)

    monkeypatch.setattr(HP, "_efficient_before_flash", lambda device: True)
    monkeypatch.setattr(HP, "_efficient_varlen_takes", lambda *args, **kwargs: True)
    monkeypatch.setattr(HP, "_efficient_varlen", kernel)
    monkeypatch.setattr(torch.version, "hip", None)
    return calls


def _packed(
    lengths = LENGTHS,
    window = None,
    causal = True,
    sdpa_kwargs = None,
    grad = False,
):
    q, k, v = _qkv(sum(lengths))
    args = dict(is_causal = causal, sliding_window = window, sdpa_kwargs = sdpa_kwargs or {})
    out = AD._efficient_varlen_packed(q, k, v, _info(lengths), lengths, requires_grad = grad, **args)
    q, k, v = (x.as_subclass(torch.Tensor) for x in (q, k, v))
    want = AD._sdpa_packed_segments(q, k, v, lengths, n_groups = 2, **args)
    return out, want


@pytest.mark.parametrize("causal, window", [(True, None), (True, 4), (False, None)])
def test_whole_row_is_one_call_with_the_same_result(no_flash_card, causal, window):
    out, want = _packed(window = window, causal = causal)
    torch.testing.assert_close(out, want)
    assert no_flash_card == [(LENGTHS, window, causal)]


def test_a_window_no_document_reaches_is_dropped(no_flash_card):
    out, want = _packed(window = 7)
    torch.testing.assert_close(out, want)
    assert no_flash_card == [(LENGTHS, None, True)]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(lengths = (5, 5, 5)),
        dict(sdpa_kwargs = {"dropout_p": 0.1}),
        dict(window = 4, causal = False),
    ],
)
def test_other_rows_keep_sdpa(no_flash_card, kwargs):
    assert _packed(**kwargs)[0] is None and no_flash_card == []


def test_rows_past_the_int32_limit_keep_sdpa(no_flash_card, monkeypatch):
    monkeypatch.setattr(AD, "_varlen_backward_overflows_int32", lambda *args: True)
    assert _packed(grad = True)[0] is None
    assert _packed(grad = False)[0] is not None


def test_cards_with_flash_are_unchanged(no_flash_card, monkeypatch):
    monkeypatch.setattr(HP, "_efficient_before_flash", lambda device: False)
    assert _packed()[0] is None and no_flash_card == []


def test_run_attention_takes_the_route(no_flash_card):
    q, k, v = _qkv(sum(LENGTHS))
    config = AD.AttentionConfig(backend = AD.SDPA, n_kv_heads = 2, n_groups = 2)
    context = AD.AttentionContext(
        bsz = 1,
        q_len = sum(LENGTHS),
        kv_seq_len = sum(LENGTHS),
        n_heads = 4,
        head_dim = 16,
        requires_grad = False,
        seq_info = _info(),
        attention_mask = None,
        causal_mask = None,
    )
    AD.run_attention(config = config, context = context, Q = q, K = k, V = v)
    assert no_flash_card == [(LENGTHS, None, True)]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_every_layer_of_a_chain_takes_the_route_in_the_autocast_dtype(
    no_flash_card, monkeypatch, dtype
):
    kernel, dtypes = HP._efficient_varlen, []

    def record(q, k, v, *args):
        dtypes.append((q.dtype, k.dtype, v.dtype))
        return kernel(q, k, v, *args)

    monkeypatch.setattr(HP, "_efficient_varlen", record)
    monkeypatch.setattr(AD, "_torch_varlen_takes", lambda *args: False)
    layers, total = 6, sum(LENGTHS)
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(64, 64, generator = generator).div(8).requires_grad_()
    first = hidden = torch.randn(1, total, 64, generator = generator).requires_grad_()
    config = AD.AttentionConfig(backend = AD.SDPA, n_kv_heads = 2, n_groups = 2)
    context = AD.AttentionContext(
        bsz = 1,
        q_len = total,
        kv_seq_len = total,
        n_heads = 4,
        head_dim = 16,
        requires_grad = True,
        seq_info = _info(),
        attention_mask = None,
        causal_mask = None,
    )
    with torch.autocast("cpu", dtype = torch.float16):
        for _ in range(layers):
            heads = (hidden @ weight).to(dtype).unflatten(-1, (4, 16)).transpose(1, 2)
            q, k, v = (x.as_subclass(_CudaLooking) for x in (heads, heads[:, :2], heads[:, 2:]))
            out = AD.run_attention(config = config, context = context, Q = q, K = k, V = v)
            assert out.dtype == torch.float16
            hidden = hidden + out.flatten(2).float()
    grads = torch.autograd.grad(hidden.sum(), (first, weight))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)
    assert no_flash_card == [(LENGTHS, None, True)] * layers
    assert dtypes == [(torch.float16,) * 3] * layers


def test_grouped_query_transformers_models_take_the_route(no_flash_card, monkeypatch):
    """Regression: grouped heads without flash got SDPA's MATH choice, read as an SDPA request: the dense mask."""
    monkeypatch.setattr(HP, "_mask_is_block_causal", lambda *args: True)
    monkeypatch.setattr(HP, "_static_window", lambda *args: None)
    monkeypatch.setattr(HP, "_autocast_float32", lambda *qkv: qkv)
    monkeypatch.setattr(HP, "_ORIG_SDPA", [lambda *a, **k: pytest.fail("dense mask")])
    monkeypatch.delenv("UNSLOTH_HF_PACKED_VARLEN", raising = False)
    q, k, v = _qkv(sum(LENGTHS))
    module = types.SimpleNamespace(is_causal = True, num_key_value_groups = 2, training = True)
    lengths = torch.tensor(LENGTHS, dtype = torch.int32)
    before = HP.HF_PACKED_ATTENTION_STATS["efficient"]
    HP._sdpa_packed_varlen(module, q, k, v, None, packed_seq_lengths = lengths)
    assert no_flash_card == [(LENGTHS, None, True)]
    assert HP.HF_PACKED_ATTENTION_STATS["efficient"] == before + 1


def _kernel_card():
    return torch.cuda.is_available() and torch.version.hip is None


@pytest.mark.gpu
@pytest.mark.skipif(not _kernel_card(), reason = "needs an NVIDIA card")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("heads, kv_heads, head_dim", [(16, 8, 128), (32, 8, 64), (4, 1, 256)])
def test_kernel_matches_float32_and_keeps_documents_apart(dtype, heads, kv_heads, head_dim):
    device = torch.device("cuda", torch.cuda.current_device())
    lengths = (41, 97, 25, 33)
    q, k, v = (
        torch.randn(1, h, sum(lengths), head_dim, device = device, dtype = dtype).requires_grad_()
        for h in (heads, kv_heads, kv_heads)
    )
    cu_seqlens = torch.tensor([0, 41, 138, 163, 196], dtype = torch.int32, device = device)
    scale = head_dim**-0.5
    out = HP._efficient_varlen(q, k, v, cu_seqlens, 97, scale, None)
    grad = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad)
    inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
    want = HP._document_reference(*inputs, lengths, scale, None)
    wants = torch.autograd.grad(want, inputs, grad.float())
    for a, b in zip((out, *grads), (want, *wants)):
        assert (a.float() - b).norm() <= 5e-3 * b.norm()
    with torch.no_grad():
        changed = [torch.cat((x[:, :, :41] + 1, x[:, :, 41:]), 2) for x in (q, k, v)]
        other = HP._efficient_varlen(*changed, cu_seqlens, 97, scale, None)
    assert torch.equal(out[:, 41:], other[:, 41:]) and not torch.equal(out[:, :41], other[:, :41])


@pytest.mark.parametrize(
    "lengths, want",
    [
        ((64,) * 8, 1),
        ((60, 34, 29, 21, 18), 1),
        ((400, *(4,) * 100), 2),  # one long document no longer pads 100 short ones
        ((*(4,) * 100, 400), 2),
        ((400, *(4,) * 100, 400), 3),
    ],
)
def test_backward_groups_cover_the_row_without_padding_short_documents(lengths, want):
    starts = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    groups = HP._even_groups(starts)
    assert len(groups) == want
    assert [g[0] for g in groups] == [0, *(g[1] for g in groups[:-1])]
    assert groups[-1][1] == len(lengths)
    for first, end, longest in groups:
        assert longest == max(lengths[first:end])
        assert (end - first) * longest <= 2 * (starts[end] - starts[first])


@pytest.mark.parametrize(
    "lengths, calls",
    [((2048, 2048), 1), ((4096, *(40,) * 102), 2), ((*(0,) * 9, 4096, *(0,) * 9), 1)],
)
def test_only_a_row_that_pads_much_runs_its_backward_in_groups(monkeypatch, lengths, calls):
    seen = []

    def kernel(grad, query, *args, **kwargs):
        seen.append((query.shape[1], args[4].tolist(), args[6], tuple(args[8].shape)))
        return query, query, query, None

    monkeypatch.setattr(torch.ops.aten, "_efficient_attention_backward", kernel)
    starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype = torch.int32)
    total, longest = int(starts[-1]), max(lengths)
    row = torch.arange(total).view(1, total, 1, 1).expand(1, total, 32, 128)
    lse = torch.empty(1).expand(len(lengths), 32, longest)
    grads = HP.efficient_varlen_backward(
        (row,) * 5, lse, starts, longest, (None, None), True, scale = 1.0
    )
    assert len(seen) == calls and all(torch.equal(g, row) for g in grads)
    if calls == 2:
        # The short documents get rows of their own length, rounded up to 32 as the kernel pads them.
        assert seen[0][0] == 4136 and seen[0][2] == 4096 and seen[0][3] == (2, 32, 4096)
        assert seen[1] == (4040, list(range(0, 4041, 40)), 40, (101, 32, 64))


@pytest.mark.gpu
@pytest.mark.skipif(not _kernel_card(), reason = "needs an NVIDIA card")
@pytest.mark.parametrize("window", [None, 32])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_one_long_document_takes_no_padded_memory(dtype, window):
    device = torch.device("cuda", torch.cuda.current_device())
    lengths = (1024, *(8,) * 128)
    starts = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    cu_seqlens = torch.tensor(starts, dtype = torch.int32, device = device)
    q, k, v = (
        torch.randn(1, h, 2048, 64, device = device, dtype = dtype).requires_grad_() for h in (16, 8, 8)
    )
    out = HP._efficient_varlen(q, k, v, cu_seqlens, 1024, 0.125, window)
    grad = torch.randn_like(out)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    grads = torch.autograd.grad(out, (q, k, v), grad)
    # Padded to 129 documents of 1,024 tokens this takes 516 MiB.
    assert torch.cuda.max_memory_allocated(device) - before < 200 * 2**20
    inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
    want = HP._document_reference(*inputs, lengths, 0.125, window)
    wants = torch.autograd.grad(want, inputs, grad.float())
    for a, b in zip((out, *grads), (want, *wants)):
        assert (a.float() - b).norm() <= 5e-3 * b.norm()
