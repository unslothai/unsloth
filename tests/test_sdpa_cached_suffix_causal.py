# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A multi-token suffix over a filled KV cache stays causal on the unmasked SDPA route.

Query i of a q_len suffix sits at position filled - q_len + i. SDPA's is_causal is top-left
aligned, so the route must build that mask itself (and shift any window mask by the same offset)
instead of letting earlier suffix queries read later suffix keys."""

from __future__ import annotations

import pytest
import torch

import unsloth  # noqa: F401
import unsloth.models.llama as llama_module
import unsloth.models.qwen3 as qwen3_module
import unsloth.utils.attention_dispatch as ad
from unsloth.utils.attention_dispatch import (
    SDPA,
    AttentionConfig,
    AttentionContext,
    run_attention,
)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim = -1)
    return torch.cat((-x2, x1), dim = -1)


def _rope_ref(
    Q,
    K,
    cos,
    sin,
    position_ids = None,
):
    pos = position_ids.reshape(Q.shape[0], -1)
    c = cos.squeeze()[pos][:, None].to(Q.dtype)
    s = sin.squeeze()[pos][:, None].to(Q.dtype)
    return Q * c + _rotate_half(Q) * s, K * c + _rotate_half(K) * s


def _rms_ref(layernorm, X, **_):
    var = X.float().pow(2).mean(-1, keepdim = True)
    return (X.float() * torch.rsqrt(var + layernorm.variance_epsilon)).to(
        X.dtype
    ) * layernorm.weight


def _rope_tables(head_dim, n = 64):
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype = torch.float64) / head_dim))
    freqs = torch.outer(torch.arange(n, dtype = torch.float64), inv)
    emb = torch.cat((freqs, freqs), dim = -1)
    return emb.cos(), emb.sin()


def _attention_module(arch, n_kv_heads):
    torch.manual_seed(0)
    if arch == "llama":
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaAttention as Attn

        cfg = LlamaConfig(
            hidden_size = 32,
            num_attention_heads = 4,
            num_key_value_heads = n_kv_heads,
            intermediate_size = 64,
            num_hidden_layers = 1,
            vocab_size = 32,
        )
        forward = llama_module.LlamaAttention_fast_forward
    else:
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as Attn

        cfg = Qwen3Config(
            hidden_size = 32,
            num_attention_heads = 4,
            num_key_value_heads = n_kv_heads,
            head_dim = 8,
            intermediate_size = 64,
            num_hidden_layers = 1,
            vocab_size = 32,
        )
        forward = qwen3_module.Qwen3Attention_fast_forward
    cfg._attn_implementation = "sdpa"
    attn = Attn(cfg, layer_idx = 0).double().eval()
    if not hasattr(attn, "num_key_value_groups"):
        attn.num_key_value_groups = cfg.num_attention_heads // n_kv_heads
    if not hasattr(attn, "head_dim"):
        attn.head_dim = cfg.hidden_size // cfg.num_attention_heads
    return attn, forward


@pytest.fixture
def cpu_kernels(monkeypatch):
    # The Triton RoPE / RMSNorm kernels need a GPU; the cache concat and dispatch are unchanged.
    monkeypatch.setattr(llama_module, "fast_rope_embedding", _rope_ref)
    monkeypatch.setattr(qwen3_module, "fast_rope_embedding", _rope_ref)
    monkeypatch.setattr(qwen3_module, "fast_rms_layernorm", _rms_ref)
    monkeypatch.setattr(qwen3_module._qk_norm_rope, "QK_NORM_ROPE_ENABLED", False)
    # Pin the unmasked route under test: no flash-attn or xformers takes the call instead.
    monkeypatch.setattr(llama_module, "select_attention_backend", lambda *a, **k: SDPA)
    monkeypatch.setattr(qwen3_module, "select_attention_backend", lambda *a, **k: SDPA)
    ad._WINDOW_MASK_CACHE.clear()
    yield
    ad._WINDOW_MASK_CACHE.clear()


@pytest.mark.parametrize("arch", ["llama", "qwen3"])
@pytest.mark.parametrize("n_kv_heads", [4, 2], ids = ["mha", "gqa"])
@pytest.mark.parametrize("split", [(3, 2), (1, 4), (4, 1), (2, 2, 1)])
def test_cached_suffix_matches_single_call(cpu_kernels, arch, n_kv_heads, split):
    attn, forward = _attention_module(arch, n_kv_heads)
    total = sum(split)
    torch.manual_seed(1)
    x = torch.randn(1, total, 32, dtype = torch.float64)
    cos, sin = _rope_tables(attn.head_dim)
    pos = torch.arange(total)[None]
    with torch.no_grad():
        full, _, _ = forward(
            attn, x, position_ids = pos, position_embeddings = (cos, sin), use_cache = True
        )
        cache, outs, start = None, [], 0
        for n in split:
            out, _, cache = forward(
                attn,
                x[:, start : start + n],
                position_ids = pos[:, start : start + n],
                past_key_value = cache,
                position_embeddings = (cos, sin),
                use_cache = True,
            )
            outs.append(out)
            start += n
    torch.testing.assert_close(torch.cat(outs, dim = 1), full, rtol = 0, atol = 1e-12)


def _ref_attention(
    Q,
    K,
    V,
    n_groups,
    q_offset,
    filled,
    window = None,
):
    K = K.repeat_interleave(n_groups, dim = 1)
    V = V.repeat_interleave(n_groups, dim = 1)
    q_len, k_len = Q.shape[-2], K.shape[-2]
    q_pos = torch.arange(q_offset, q_offset + q_len)[:, None]
    k_pos = torch.arange(k_len)[None, :]
    keep = (k_pos <= q_pos) & (k_pos < filled)
    if window is not None:
        keep &= k_pos > q_pos - window
    scores = (Q @ K.transpose(-1, -2)) / Q.shape[-1] ** 0.5
    scores = scores.masked_fill(~keep, float("-inf"))
    return (scores.softmax(-1) @ V).transpose(1, 2)


def _dispatch(
    Q,
    K,
    V,
    n_groups,
    filled,
    window = None,
    training = False,
):
    bsz, n_heads, q_len, head_dim = Q.shape
    config = AttentionConfig(backend = SDPA, n_kv_heads = n_heads // n_groups, n_groups = n_groups)
    context = AttentionContext(
        bsz = bsz,
        q_len = q_len,
        kv_seq_len = filled,
        n_heads = n_heads,
        head_dim = head_dim,
        requires_grad = Q.requires_grad,
        seq_info = None,
        training = training,
        attention_mask = None,
        causal_mask = None,
        sliding_window = window,
    )
    return run_attention(config = config, context = context, Q = Q, K = K, V = V)


def _qkv(
    q_len,
    k_len,
    n_groups,
    requires_grad = False,
):
    torch.manual_seed(2)
    n_heads, head_dim = 4, 8
    Q = torch.randn(1, n_heads, q_len, head_dim, dtype = torch.float64)
    K = torch.randn(1, n_heads // n_groups, k_len, head_dim, dtype = torch.float64)
    V = torch.randn(1, n_heads // n_groups, k_len, head_dim, dtype = torch.float64)
    return [t.requires_grad_(requires_grad) for t in (Q, K, V)]


@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize(
    "q_len, k_len, filled, window",
    [
        (2, 5, 5, None),  # cached suffix, no window
        (3, 8, 8, 4),  # cached suffix inside a sliding window
        (2, 8, 5, None),  # spare preallocated columns after the filled keys
        (2, 8, 6, 3),  # spare columns and a window: the band must follow the filled end
        (1, 8, 5, None),  # one-token decode over spare columns
        (1, 8, 6, 3),
        (2, 8, 2, None),  # prefill into a preallocated cache: offset 0, spare columns
        (1, 8, 1, None),  # first token into a preallocated cache
    ],
)
def test_dispatcher_places_queries_at_the_filled_end(n_groups, q_len, k_len, filled, window):
    ad._WINDOW_MASK_CACHE.clear()
    Q, K, V = _qkv(q_len, k_len, n_groups, requires_grad = True)
    out = _dispatch(Q, K, V, n_groups, filled, window, training = True)
    ref = _ref_attention(Q, K, V, n_groups, filled - q_len, filled, window)
    torch.testing.assert_close(out, ref, rtol = 0, atol = 1e-12)
    grads = torch.autograd.grad(out.sum(), (Q, K, V))
    ref_grads = torch.autograd.grad(ref.sum(), (Q, K, V))
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r, rtol = 0, atol = 1e-12)
    # Unwritten spare columns are never read.
    if filled < k_len:
        assert grads[1][..., filled:, :].abs().max().item() == 0.0
    ad._WINDOW_MASK_CACHE.clear()


def test_window_mask_cache_keys_on_the_offset():
    ad._WINDOW_MASK_CACHE.clear()
    cpu = torch.device("cpu")
    a = ad._windowed_causal_mask(2, 8, 3, cpu, 3)
    b = ad._windowed_causal_mask(2, 8, 3, cpu, 4)
    assert a is not b and not torch.equal(a, b)
    assert ad._windowed_causal_mask(2, 8, 3, cpu, 4) is b
    # The default offset is still the end of storage.
    assert torch.equal(
        ad._windowed_causal_mask(2, 8, 3, cpu), ad._windowed_causal_mask(2, 8, 3, cpu, 6)
    )
    ad._WINDOW_MASK_CACHE.clear()


@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize(
    "q_len, k_len, window, kwargs",
    [
        (6, 6, None, {"attn_mask": None, "is_causal": True}),  # square prefill: native causal
        (1, 6, None, {"attn_mask": None, "is_causal": False}),  # one-token decode: no mask
        (1, 6, 8, {"attn_mask": None, "is_causal": False}),  # decode inside the window
    ],
)
def test_hot_paths_build_no_mask(monkeypatch, n_groups, q_len, k_len, window, kwargs):
    calls = []
    real = ad._windowed_causal_mask

    def spy(*a, **k):
        calls.append(a)
        return real(*a, **k)

    seen = []
    real_sdpa = ad._inference_sdpa

    def sdpa_spy(*a, **k):
        seen.append({"attn_mask": k.get("attn_mask"), "is_causal": k.get("is_causal")})
        return real_sdpa(*a, **k)

    monkeypatch.setattr(ad, "_windowed_causal_mask", spy)
    monkeypatch.setattr(ad, "_inference_sdpa", sdpa_spy)
    Q, K, V = _qkv(q_len, k_len, n_groups)
    out = _dispatch(Q, K, V, n_groups, k_len, window)
    assert calls == []
    assert seen == [kwargs]
    ref = _ref_attention(Q, K, V, n_groups, k_len - q_len, k_len, window)
    torch.testing.assert_close(out, ref, rtol = 0, atol = 1e-12)
