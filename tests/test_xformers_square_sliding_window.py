# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The xformers route keeps the sliding window on a square prefill with no caller mask.

A stub of the xformers bias classes materializes each mask, so this runs on CPU and checks the
dispatcher's mask choice against SDPA with the same window.
"""

import types

import pytest
import torch

ad = pytest.importorskip("unsloth.utils.attention_dispatch")
packing = pytest.importorskip("unsloth.utils.packing")


def _allowed(
    q_len,
    k_len,
    window = None,
):
    q = torch.arange(q_len)[:, None] + (k_len - q_len)
    k = torch.arange(k_len)[None, :]
    allowed = k <= q
    if window is not None:
        allowed &= q - k < window
    return allowed


class LowerTriangularMask:
    def allowed(self, q_len, k_len):
        return _allowed(q_len, q_len)[:, :k_len]


class LowerTriangularFromBottomRightMask:
    def allowed(self, q_len, k_len):
        return _allowed(q_len, k_len)

    def make_local_attention(self, window_size):
        return LowerTriangularFromBottomRightLocalAttentionMask(window_size)


class LowerTriangularFromBottomRightLocalAttentionMask(LowerTriangularFromBottomRightMask):
    def __init__(self, window_size):
        self.window_size = window_size

    def allowed(self, q_len, k_len):
        return _allowed(q_len, k_len, self.window_size)


class BlockDiagonalCausalMask:
    pass


def _fake_xformers_attention(
    Q,
    K,
    V,
    attn_bias = None,
    **kwargs,
):
    # (B, M, H, D) layout, the shape the dispatcher passes on the grad / MHA path.
    q, k, v = (t.transpose(1, 2).float() for t in (Q, K, V))
    mask = None
    if attn_bias is not None:
        mask = attn_bias.allowed(q.shape[-2], k.shape[-2])
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask = mask)
    return out.transpose(1, 2).to(Q.dtype)


@pytest.fixture
def stub_xformers(monkeypatch):
    attn_bias = types.SimpleNamespace(
        LowerTriangularMask = LowerTriangularMask,
        LowerTriangularFromBottomRightMask = LowerTriangularFromBottomRightMask,
        LowerTriangularFromBottomRightLocalAttentionMask = (
            LowerTriangularFromBottomRightLocalAttentionMask
        ),
        BlockDiagonalCausalMask = BlockDiagonalCausalMask,
    )
    monkeypatch.setattr(ad, "xformers", types.SimpleNamespace(attn_bias = attn_bias))
    monkeypatch.setattr(ad, "xformers_attention", _fake_xformers_attention)
    monkeypatch.setattr(ad, "XFORMERS_BLOCK_DIAG_CLS", BlockDiagonalCausalMask)
    monkeypatch.setattr(packing, "_XFormersBlockMask", BlockDiagonalCausalMask)
    monkeypatch.setattr(ad, "_compiling", lambda: False)


def _run(
    q_len,
    k_len,
    window,
    causal_mask = None,
    bsz = 2,
    heads = 4,
    dim = 16,
):
    g = torch.Generator().manual_seed(0)
    Q = torch.randn(bsz, heads, q_len, dim, generator = g)
    K = torch.randn(bsz, heads, k_len, dim, generator = g)
    V = torch.randn(bsz, heads, k_len, dim, generator = g)
    config = ad.AttentionConfig(backend = ad.XFORMERS, n_kv_heads = heads, n_groups = 1)
    context = ad.AttentionContext(
        bsz = bsz, q_len = q_len, kv_seq_len = k_len, n_heads = heads, head_dim = dim,
        requires_grad = True, seq_info = None, training = True, attention_mask = None,
        causal_mask = causal_mask, sliding_window = window,
    )  # fmt: skip
    out = ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)
    ref = torch.nn.functional.scaled_dot_product_attention(
        Q, K, V, attn_mask = _allowed(q_len, k_len, window)
    ).transpose(1, 2)
    return out.reshape(ref.shape), ref


@pytest.mark.parametrize("caller_mask", [False, True])
@pytest.mark.parametrize("q_len,window", [(32, 8), (17, 16)])
def test_square_prefill_keeps_the_window(stub_xformers, q_len, window, caller_mask):
    causal_mask = LowerTriangularMask() if caller_mask else None
    out, ref = _run(q_len, q_len, window, causal_mask)
    torch.testing.assert_close(out, ref, atol = 1e-5, rtol = 0)


@pytest.mark.parametrize("q_len,k_len", [(1, 24), (4, 24)])
def test_cached_suffix_keeps_the_window(stub_xformers, q_len, k_len):
    out, ref = _run(q_len, k_len, 8)
    torch.testing.assert_close(out, ref, atol = 1e-5, rtol = 0)


def test_no_window_keeps_the_plain_causal_bias(stub_xformers, monkeypatch):
    seen = []
    real = ad.build_xformers_block_causal_mask
    monkeypatch.setattr(
        ad,
        "build_xformers_block_causal_mask",
        lambda *a, **k: seen.append(type(k["base_mask"])) or real(*a, **k),
    )
    out, ref = _run(32, 32, None)
    torch.testing.assert_close(out, ref, atol = 1e-5, rtol = 0)
    assert seen == [LowerTriangularMask]
