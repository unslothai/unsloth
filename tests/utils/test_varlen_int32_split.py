# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A packed row whose flash varlen backward would overflow int32 runs in whole-document groups."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.utils import attention_dispatch as ad
from unsloth.utils import packing as packing_utils

N_HEADS, HEAD_DIM, SOFTCAP = 2, 32, 5.0


def _reference_varlen(
    q,
    k,
    v,
    cu_q,
    cu_k,
    max_q,
    max_k,
    softcap = 0.0,
    **kwargs,
):
    """Causal per-document attention with tanh logit softcapping, (T, H, D) in and out."""
    outs = []
    bounds = cu_q.tolist()
    for start, stop in zip(bounds[:-1], bounds[1:]):
        qs, ks, vs = (x[start:stop].transpose(0, 1).float() for x in (q, k, v))
        scores = qs @ ks.transpose(-1, -2) * kwargs.get("softmax_scale", HEAD_DIM**-0.5)
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        length = stop - start
        causal = torch.ones(length, length, dtype = torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        outs.append((scores.softmax(-1) @ vs).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim = 0)


def _setup(monkeypatch, limit, calls):
    def fake_flash(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
        n_seqs = cu_q.numel() - 1
        calls.append(ad._varlen_backward_dq_accum_elements(n_seqs, q.shape[0], N_HEADS, HEAD_DIM))
        assert max_q == max(int(x) for x in cu_q.diff())
        return _reference_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs)

    monkeypatch.setattr(ad, "flash_attn_varlen_func", fake_flash, raising = False)
    monkeypatch.setattr(
        ad,
        "scaled_dot_product_attention",
        lambda Q, *a, **k: calls.append("sdpa") or torch.zeros_like(Q),
    )
    monkeypatch.setattr(ad, "build_sdpa_packed_attention_mask", lambda *a, **k: None)
    monkeypatch.setattr(ad, "_VARLEN_INT32_GUARD_DISABLED", False)
    monkeypatch.setattr(ad, "HAS_FLASH_ATTENTION", True)
    # Lower the limit so a CPU-sized row overflows exactly like a 2**31 one would.
    monkeypatch.setattr(ad, "_INT32_ELEMENTS", limit)
    ad._VARLEN_INT32_WARNED[0] = False
    packing_utils.clear_packed_caches()


def _row(lengths, pad):
    torch.manual_seed(0)
    total = sum(lengths) + pad
    qkv = [
        torch.randn(1, N_HEADS, total, HEAD_DIM, dtype = torch.bfloat16, requires_grad = True)
        for _ in range(3)
    ]
    seq_lengths = torch.tensor(lengths, dtype = torch.int32)
    cu = torch.nn.functional.pad(seq_lengths.cumsum(0, dtype = torch.int32), (1, 0))
    context = ad.AttentionContext(
        bsz = 1,
        q_len = total,
        kv_seq_len = total,
        n_heads = N_HEADS,
        head_dim = HEAD_DIM,
        requires_grad = True,
        seq_info = (seq_lengths, cu, max(lengths)),
        attention_mask = None,
        causal_mask = None,
    )
    return qkv, context


def _config(softcap):
    kwargs = {"causal": True, "softmax_scale": HEAD_DIM**-0.5}
    if softcap:
        kwargs["softcap"] = softcap
    return ad.AttentionConfig(
        backend = ad.FLASH_VARLEN,
        n_kv_heads = N_HEADS,
        n_groups = 1,
        flash_varlen_kwargs = kwargs,
    )


LENGTHS, PAD = [5, 1, 7, 3, 3, 9, 2, 4, 6, 1], 3
# The whole row: (52 + 128 * 11) * 2 * 32 = 93,440 elements; a group of a few documents fits 40,000.
LIMIT = 40_000


@pytest.mark.parametrize("softcap", [SOFTCAP, None])
def test_overflowing_row_runs_flash_in_groups_matching_the_whole_row(monkeypatch, softcap):
    calls = []
    _setup(monkeypatch, LIMIT, calls)
    (q, k, v), context = _row(LENGTHS, PAD)
    stats = getattr(ad, "VARLEN_INT32_SPLIT_STATS", {"split": 0})
    before = stats["split"]
    # Before: softcap raised, and every other model was rerouted to SDPA.
    out = ad.run_attention(config = _config(softcap), context = context, Q = q, K = k, V = v)
    assert "sdpa" not in calls and len(calls) > 1
    assert stats["split"] == before + 1
    assert all(elements < LIMIT for elements in calls)

    # Reference: one unsplit varlen call over the same row, pad tail as its own segment.
    q2, k2, v2 = (x.detach().clone().requires_grad_() for x in (q, k, v))
    total = q.shape[-2]
    cu, _ = packing_utils.cover_padded_cu_seqlens(context.seq_info, total)
    flat = [x[0].transpose(0, 1) for x in (q2, k2, v2)]
    kwargs = {"softmax_scale": HEAD_DIM**-0.5}
    if softcap:
        kwargs["softcap"] = softcap
    ref = _reference_varlen(*flat, cu, cu, None, None, **kwargs).view(1, total, N_HEADS, HEAD_DIM)
    assert torch.equal(out, ref)
    grad = torch.randn_like(ref)
    out.backward(grad)
    ref.backward(grad)
    for a, b in ((q, q2), (k, k2), (v, v2)):
        torch.testing.assert_close(a.grad, b.grad, rtol = 0, atol = 0)


def test_one_document_over_the_limit_still_raises_for_softcap(monkeypatch):
    calls = []
    # One 40-token document alone is (40 + 128) * 64 = 10,752 elements.
    _setup(monkeypatch, 10_000, calls)
    (q, k, v), context = _row([40, 2], 0)
    with pytest.raises(RuntimeError, match = "softcap=5.0"):
        ad.run_attention(config = _config(SOFTCAP), context = context, Q = q, K = k, V = v)
    assert calls == []


def test_kill_switch_restores_the_error(monkeypatch):
    calls = []
    _setup(monkeypatch, LIMIT, calls)
    monkeypatch.setattr(ad, "_VARLEN_INT32_SPLIT_DISABLED", True, raising = False)
    (q, k, v), context = _row(LENGTHS, PAD)
    with pytest.raises(RuntimeError, match = "softcap=5.0"):
        ad.run_attention(config = _config(SOFTCAP), context = context, Q = q, K = k, V = v)


def test_row_under_the_limit_is_one_flash_call(monkeypatch):
    calls = []
    _setup(monkeypatch, 2**31, calls)
    (q, k, v), context = _row(LENGTHS, PAD)
    stats = getattr(ad, "VARLEN_INT32_SPLIT_STATS", {"split": 0})
    before = stats["split"]
    ad.run_attention(config = _config(SOFTCAP), context = context, Q = q, K = k, V = v)
    assert len(calls) == 1 and stats["split"] == before


@pytest.mark.parametrize("n_docs, calls_expected", [(8126, 1), (8127, 2)])
def test_real_limit_boundary(monkeypatch, n_docs, calls_expected):
    """At the real 2**31 limit: 16 heads x 128, one-token documents and a pad tail over 8192 rows.
    8127 documents + tail is exactly 2**31 elements (the first faulting size): it splits."""
    calls = []
    _setup(monkeypatch, 2**31, calls)
    monkeypatch.setattr(
        ad,
        "flash_attn_varlen_func",
        lambda q, k, v, cu_q, *a, **kw: calls.append(
            ad._varlen_backward_dq_accum_elements(cu_q.numel() - 1, q.shape[0], 16, 128)
        )
        or torch.zeros_like(q),
        raising = False,
    )
    total = 8192
    seq_lengths = torch.ones(n_docs, dtype = torch.int32)
    context = ad.AttentionContext(
        bsz = 1,
        q_len = total,
        kv_seq_len = total,
        n_heads = 16,
        head_dim = 128,
        requires_grad = True,
        seq_info = (seq_lengths, torch.arange(n_docs + 1, dtype = torch.int32), 1),
        attention_mask = None,
        causal_mask = None,
    )
    q = torch.zeros((1, 16, total, 128), dtype = torch.bfloat16, requires_grad = True)
    config = ad.AttentionConfig(
        backend = ad.FLASH_VARLEN,
        n_kv_heads = 16,
        n_groups = 1,
        flash_varlen_kwargs = {"causal": True, "softcap": SOFTCAP},
    )
    ad.run_attention(config = config, context = context, Q = q, K = q, V = q)
    assert len(calls) == calls_expected
    assert all(elements < 2**31 for elements in calls), calls
