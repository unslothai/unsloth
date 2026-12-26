# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""xformers and flash-attn have no fp16 / bf16 kernel for head_dim % 8 != 0 (tiny-Qwen2ForCausalLM: head_dim 2),
so run_attention must send those calls to SDPA instead of raising."""

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.utils import attention_dispatch as ad


def _run(
    monkeypatch,
    head_dim,
    q_len = 6,
    kv_seq_len = 6,
    backend = ad.XFORMERS,
):
    calls = []

    def fake_flash_attn_func(Q, K, V, **kwargs):
        calls.append("flash")
        if Q.shape[-1] % 8 != 0:
            raise RuntimeError("query head_size should be a multiple of 8")
        return torch.zeros_like(Q)

    def fake_xformers_attention(
        Q,
        K,
        V,
        attn_bias = None,
        **kwargs,
    ):
        calls.append("xformers")
        if Q.shape[-1] % 8 != 0:
            raise NotImplementedError("No operator found for `memory_efficient_attention_forward`")
        return torch.zeros_like(Q)

    monkeypatch.setattr(ad, "xformers_attention", fake_xformers_attention, raising = False)
    monkeypatch.setattr(ad, "flash_attn_func", fake_flash_attn_func, raising = False)
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: None, raising = False)
    torch.manual_seed(0)
    # bf16: an fp32 Q would take the fp32-model SDPA route on sm_100+ hosts regardless.
    Q = torch.randn(1, 4, q_len, head_dim, dtype = torch.bfloat16)
    K, V = (torch.randn(1, 4, kv_seq_len, head_dim, dtype = torch.bfloat16) for _ in range(2))
    config = ad.AttentionConfig(backend = backend, n_kv_heads = 4, n_groups = 1)
    context = ad.AttentionContext(
        bsz = 1,
        q_len = q_len,
        kv_seq_len = kv_seq_len,
        n_heads = 4,
        head_dim = head_dim,
        requires_grad = False,
        seq_info = None,
        attention_mask = None,
        causal_mask = None,
    )
    out = ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)
    return calls, out, (Q, K, V)


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_DENSE])
@pytest.mark.parametrize("q_len", [6, 1])
def test_unaligned_head_dim_runs_on_sdpa(monkeypatch, q_len, backend):
    calls, out, (Q, K, V) = _run(monkeypatch, head_dim = 2, q_len = q_len, backend = backend)
    assert calls == []
    ref = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal = q_len > 1)
    torch.testing.assert_close(out.reshape(1, q_len, 4, 2), ref.transpose(1, 2))


@pytest.mark.parametrize("backend, kernel", [(ad.XFORMERS, "xformers"), (ad.FLASH_DENSE, "flash")])
def test_aligned_head_dim_keeps_its_kernel(monkeypatch, backend, kernel):
    calls, _, _ = _run(monkeypatch, head_dim = 8, backend = backend)
    assert calls == [kernel]
