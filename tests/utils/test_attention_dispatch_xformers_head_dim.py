# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""xformers has no GPU kernel for head_dim % 8 != 0 (tiny-Qwen2ForCausalLM: head_dim 2), so run_attention
must send those calls to SDPA instead of raising. flash-attn pads such heads itself and keeps them."""

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.utils import attention_dispatch as ad

KERNELS = {ad.XFORMERS: "xformers", ad.FLASH_DENSE: "flash"}
# The kwargs LlamaAttention, MistralAttention and GraniteAttention pass.
CONFIGS = {
    "llama": dict(flash_dense_kwargs = {"causal": True}),
    "mistral": dict(flash_dense_kwargs = {"causal": True, "window_size": (-1, -1)}),
    "granite": dict(
        flash_dense_kwargs = {
            "causal": True,
            "softmax_scale": 0.5,
            "dropout_p": 0.0,
            "window_size": (6, 6),
        },
        sdpa_kwargs = {"scale": 0.5, "dropout_p": 0.0},
        xformers_kwargs = {"scale": 0.5, "p": 0.0},
    ),
}


def _run(
    monkeypatch,
    head_dim,
    q_len = 6,
    backend = ad.XFORMERS,
    causal_mask = None,
    dtype = torch.bfloat16,
    **config,
):
    calls = []

    def fake(name):
        def kernel(Q, *args, **kwargs):
            calls.append(name)
            multiple = 4 if Q.dtype == torch.float32 else 8
            if name == "xformers" and Q.shape[-1] % multiple != 0:
                raise NotImplementedError(f"query.shape[-1] % {multiple} != 0")
            return torch.zeros_like(Q)

        return kernel

    monkeypatch.setattr(ad, "xformers_attention", fake("xformers"), raising = False)
    monkeypatch.setattr(ad, "flash_attn_func", fake("flash"), raising = False)
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: None, raising = False)
    torch.manual_seed(0)
    # bf16: an fp32 Q would take the fp32-model SDPA route on sm_100+ hosts regardless.
    Q = torch.randn(1, 4, q_len, head_dim, dtype = dtype)
    K, V = (torch.randn(1, 4, 6, head_dim, dtype = dtype) for _ in range(2))
    context = ad.AttentionContext(
        bsz = 1,
        q_len = q_len,
        kv_seq_len = 6,
        n_heads = 4,
        head_dim = head_dim,
        requires_grad = False,
        seq_info = None,
        attention_mask = None,
        causal_mask = causal_mask,
    )
    config = ad.AttentionConfig(backend = backend, n_kv_heads = 4, n_groups = 1, **config)
    out = ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)
    return calls, out, (Q, K, V)


@pytest.mark.parametrize("family", CONFIGS)
@pytest.mark.parametrize("q_len", [6, 3, 1])  # prefill, more tokens on a KV cache, one-token decode
def test_unaligned_head_dim_runs_on_sdpa(monkeypatch, q_len, family):
    config = CONFIGS[family]
    calls, out, (Q, K, V) = _run(monkeypatch, head_dim = 2, q_len = q_len, **config)
    assert calls == []
    keep = torch.ones(q_len, 6, dtype = torch.bool).tril(6 - q_len)
    ref = torch.nn.functional.scaled_dot_product_attention(
        Q, K, V, attn_mask = keep, scale = config.get("sdpa_kwargs", {}).get("scale")
    )
    torch.testing.assert_close(out.reshape(1, q_len, 4, 2), ref.transpose(1, 2))


@pytest.mark.parametrize(
    "backend, head_dim",
    [(ad.XFORMERS, 8), (ad.XFORMERS, 128), (ad.FLASH_DENSE, 2), (ad.FLASH_DENSE, 8)],
)
@pytest.mark.parametrize("family", CONFIGS)
@pytest.mark.parametrize("q_len", [6, 3, 1])
def test_supported_head_dim_keeps_its_kernel(monkeypatch, q_len, family, backend, head_dim):
    calls, _, _ = _run(
        monkeypatch, head_dim = head_dim, q_len = q_len, backend = backend, **CONFIGS[family]
    )
    assert calls == [KERNELS[backend]]


@pytest.mark.parametrize(
    "case",
    [
        dict(xformers_kwargs = {"softcap": 50.0}),
        dict(xformers_kwargs = {"scale": 0.5}),
        dict(xformers_kwargs = {"p": 0.1}),
        dict(causal_mask = object()),
    ],
    ids = ["softcap", "scale", "dropout", "bias"],
)
def test_unaligned_head_dim_never_swaps_in_different_attention(monkeypatch, case):
    with pytest.raises(NotImplementedError):
        _run(monkeypatch, head_dim = 2, **case)


@pytest.mark.parametrize("rejects_fp32", [False, True])  # True: sm_100+ runs fp32 calls in bf16
@pytest.mark.parametrize("head_dim", [2, 12])
def test_fp32_keeps_xformers_for_multiples_of_four(monkeypatch, head_dim, rejects_fp32):
    monkeypatch.setattr(ad, "_xformers_rejects_fp32", lambda device: rejects_fp32)
    calls, _, _ = _run(monkeypatch, head_dim = head_dim, dtype = torch.float32)
    assert calls == (["xformers"] if head_dim == 12 and not rejects_fp32 else [])
