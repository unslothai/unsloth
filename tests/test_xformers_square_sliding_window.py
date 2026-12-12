# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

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
    def __init__(
        self,
        seqlens,
        window = None,
    ):
        self.seqlens = list(seqlens)
        self.window = window

    @classmethod
    def from_seqlens(cls, seqlens):
        return cls(seqlens)

    def make_local_attention(self, window_size):
        return BlockDiagonalCausalMask(self.seqlens, window_size)

    def allowed(self, q_len, k_len):
        assert q_len == k_len == sum(self.seqlens)
        out = torch.zeros(q_len, k_len, dtype = torch.bool)
        start = 0
        for n in self.seqlens:
            out[start : start + n, start : start + n] = _allowed(n, n, self.window)
            start += n
        return out


_BACKWARD_OK = (
    type(None),
    LowerTriangularMask,
    LowerTriangularFromBottomRightMask,
    BlockDiagonalCausalMask,
)
_SEEN = []


def _fake_xformers_attention(
    Q,
    K,
    V,
    attn_bias = None,
    **kwargs,
):
    grad = torch.is_grad_enabled() and Q.requires_grad
    _SEEN.append((type(attn_bias), grad))
    if grad:
        assert type(attn_bias) in _BACKWARD_OK, f"{type(attn_bias).__name__} has no sm75 backward"
    if Q.dim() == 5:
        B, M, G, H, D = Q.shape
        out = _fake_xformers_attention(
            Q.reshape(B, M, G * H, D),
            K.reshape(B, K.shape[1], G * H, D),
            V.reshape(B, V.shape[1], G * H, D),
            attn_bias,
        )
        _SEEN.pop()
        return out.view(B, M, G, H, D)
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
    monkeypatch.setattr(ad, "_XFORMERS_SQUARE_LOCAL_CACHE", {}, raising = False)
    monkeypatch.setattr(packing, "_XFormersBlockMask", BlockDiagonalCausalMask)
    monkeypatch.setattr(ad, "_compiling", lambda: False)
    _SEEN.clear()


def _run(
    q_len,
    k_len,
    window,
    causal_mask = None,
    bsz = 2,
    heads = 4,
    kv_heads = 4,
    dim = 16,
    grad = True,
):
    g = torch.Generator().manual_seed(0)
    leaves = [
        torch.randn(bsz, n, h, dim, generator = g).requires_grad_(grad)
        for n, h in ((q_len, heads), (k_len, kv_heads), (k_len, kv_heads))
    ]
    Q, K, V = (t.transpose(1, 2) for t in leaves)
    groups = heads // kv_heads
    config = ad.AttentionConfig(backend = ad.XFORMERS, n_kv_heads = kv_heads, n_groups = groups)
    context = ad.AttentionContext(
        bsz = bsz, q_len = q_len, kv_seq_len = k_len, n_heads = heads, head_dim = dim,
        requires_grad = grad, seq_info = None, training = grad, attention_mask = None,
        causal_mask = causal_mask, sliding_window = window,
    )  # fmt: skip
    with torch.set_grad_enabled(grad):
        out = ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)
        ref = torch.nn.functional.scaled_dot_product_attention(
            Q,
            K.repeat_interleave(groups, 1),
            V.repeat_interleave(groups, 1),
            attn_mask = _allowed(q_len, k_len, window),
        ).transpose(1, 2)
        out = out.reshape(ref.shape)
    if grad:
        out.float().sum().backward()
    return out, ref


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("caller_mask", [False, True])
@pytest.mark.parametrize("q_len,window", [(32, 8), (17, 16)])
def test_square_prefill_keeps_the_window(stub_xformers, q_len, window, caller_mask, kv_heads, grad):
    causal_mask = LowerTriangularMask() if caller_mask else None
    out, ref = _run(q_len, q_len, window, causal_mask, kv_heads = kv_heads, grad = grad)
    torch.testing.assert_close(out, ref, atol = 1e-5, rtol = 0)


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("q_len,k_len,window", [(1, 24, 8), (4, 24, 8), (3, 11, 4)])
def test_cached_suffix_keeps_the_window(stub_xformers, q_len, k_len, window, grad):
    out, ref = _run(q_len, k_len, window, grad = grad)
    torch.testing.assert_close(out, ref, atol = 1e-5, rtol = 0)


def test_windowed_suffix_training_avoids_the_local_bias(stub_xformers):
    # The bottom-right local bias has no sm75 backward, so a grad-enabled call takes SDPA.
    _run(3, 11, 4, grad = True)
    assert _SEEN == []
    _run(3, 11, 4, grad = False)
    assert _SEEN == [(LowerTriangularFromBottomRightLocalAttentionMask, False)]


def test_no_window_keeps_the_plain_causal_bias(stub_xformers):
    out, ref = _run(32, 32, None)
    torch.testing.assert_close(out, ref, atol = 1e-5, rtol = 0)
    assert _SEEN == [(LowerTriangularMask, True)]


def test_packed_rows_keep_their_document_mask(stub_xformers, monkeypatch):
    seen = {}
    real = ad.build_xformers_block_causal_mask

    def spy(seq_info, **kwargs):
        seen["seq_info"] = seq_info
        return real(seq_info, **kwargs)

    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", spy)
    monkeypatch.setattr(
        ad,
        "_xformers_square_local_bias",
        lambda *a: pytest.fail("packed row took the per-row bias"),
    )
    lengths = torch.tensor([20, 12], dtype = torch.int32)
    seq_info = (lengths, torch.tensor([0, 20, 32], dtype = torch.int32), 20)
    config = ad.AttentionConfig(backend = ad.XFORMERS, n_kv_heads = 4, n_groups = 1)
    context = ad.AttentionContext(
        bsz = 1, q_len = 32, kv_seq_len = 32, n_heads = 4, head_dim = 16, requires_grad = False,
        seq_info = seq_info, training = False, attention_mask = None,
        causal_mask = LowerTriangularMask(), sliding_window = 8,
    )  # fmt: skip
    Q, K, V = (torch.randn(1, 4, 32, 16) for _ in range(3))
    ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)
    assert seen.get("seq_info") is seq_info
