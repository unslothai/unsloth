# SPDX-License-Identifier: AGPL-3.0-only
"""ROCm: GQA SDPA calls that will backward get contiguous Q / K / V (AOTriton's flash backward is much
slower on strided views); no-grad calls and non-ROCm builds pass the views through unchanged."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.utils import attention_dispatch as ad


def _views(requires_grad):
    # [bsz, T, H, D] -> [bsz, H, T, D] transposes, as the models build them.
    Q = torch.randn(1, 6, 4, 8, requires_grad = requires_grad).transpose(1, 2)
    K = torch.randn(1, 6, 2, 8, requires_grad = requires_grad).transpose(1, 2)
    V = torch.randn(1, 6, 2, 8, requires_grad = requires_grad).transpose(1, 2)
    return Q, K, V


def _spy(monkeypatch):
    seen = []
    real = ad.F.scaled_dot_product_attention

    def spy(q, k, v, *args, **kwargs):
        seen.append(([t.is_contiguous() for t in (q, k, v)], bool(kwargs.get("enable_gqa"))))
        return real(q, k, v, *args, **kwargs)

    monkeypatch.setattr(ad.F, "scaled_dot_product_attention", spy)
    return seen


def _dense(Q, K, V):
    context = ad.AttentionContext(
        bsz = 1,
        q_len = 6,
        kv_seq_len = 6,
        n_heads = 4,
        head_dim = 8,
        requires_grad = Q.requires_grad,
        seq_info = None,
        attention_mask = None,
        causal_mask = None,
    )
    config = ad.AttentionConfig(backend = ad.SDPA, n_kv_heads = 2, n_groups = 2)
    return ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)


@pytest.mark.parametrize("rocm", [True, False])
@pytest.mark.parametrize(
    "requires_grad, grad_enabled", [(True, True), (True, False), (False, True)]
)
def test_dense_gqa_copies_only_rocm_training(monkeypatch, rocm, requires_grad, grad_enabled):
    if not ad.SDPA_HAS_GQA:
        pytest.skip("torch without enable_gqa")
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", rocm)
    seen = _spy(monkeypatch)
    Q, K, V = _views(requires_grad)
    with torch.set_grad_enabled(grad_enabled):
        out = _dense(Q, K, V)
    assert seen and all(gqa for _, gqa in seen)
    want = rocm and requires_grad and grad_enabled
    assert all(contig == [want] * 3 for contig, _ in seen), seen
    # Same numbers either way.
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", not rocm)
    with torch.set_grad_enabled(grad_enabled):
        assert torch.equal(_dense(Q, K, V), out)


@pytest.mark.parametrize("rocm", [True, False])
@pytest.mark.parametrize("grad_enabled", [True, False])
def test_packed_segments_copy_only_rocm_training(monkeypatch, rocm, grad_enabled):
    if not ad.SDPA_HAS_GQA:
        pytest.skip("torch without enable_gqa")
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", rocm)
    seen = _spy(monkeypatch)
    Q, K, V = _views(True)
    with torch.set_grad_enabled(grad_enabled):
        out = ad._sdpa_packed_segments(
            Q,
            K,
            V,
            (3, 3),
            n_groups = 2,
            is_causal = True,
            sliding_window = None,
            sdpa_kwargs = {},
            training = True,
        )
    assert out is not None and seen
    want = rocm and grad_enabled
    assert all(contig == [want] * 3 for contig, _ in seen), seen


def test_helper_is_identity_off_rocm(monkeypatch):
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", False)
    Q, K, V = _views(True)
    assert all(a is b for a, b in zip(ad._rocm_training_contiguous(Q, K, V), (Q, K, V)))
