# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
import torch.nn.functional as F
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

ad = pytest.importorskip("unsloth.utils.attention_dispatch")

if ad._CUDNN_FIRST_BACKENDS is None:
    pytest.skip(
        "this torch has no SDPBackend.CUDNN_ATTENTION, so the no-flash cuDNN route cannot exist",
        allow_module_level = True,
    )


class _CudaLooking(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _qkv(
    q_len = 6,
    n_heads = 4,
    n_kv = 2,
    head_dim = 8,
    dtype = torch.bfloat16,
):
    q = torch.randn(1, n_heads, q_len, head_dim, dtype = dtype).as_subclass(_CudaLooking)
    k = torch.randn(1, n_kv, q_len, head_dim, dtype = dtype).as_subclass(_CudaLooking)
    v = torch.randn(1, n_kv, q_len, head_dim, dtype = dtype).as_subclass(_CudaLooking)
    return q, k, v


def _record(
    monkeypatch,
    devices = frozenset({None}),
    probe = True,
):
    seen = []
    order = getattr(torch._C, "_get_sdp_priority_order", lambda: ())

    def fake_sdpa(q, k, v, **kwargs):
        seen.append(
            {
                "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "order": tuple(order()),
                "q_len": q.shape[-2],
                "kwargs": kwargs,
            }
        )
        return torch.zeros_like(q)

    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_TRAINING", devices)
    monkeypatch.setattr(ad, "_NO_CUDNN_TRAINING", frozenset())
    monkeypatch.setattr(ad, "_no_flash_cudnn_ok", lambda *a, **k: probe)
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_MIN_WORK", 0)
    return seen


def test_causal_training_call_runs_cudnn_first(monkeypatch):
    seen = _record(monkeypatch)
    q, k, v = _qkv(q_len = 6)
    out = ad._training_sdpa(q, k, v, is_causal = True, enable_gqa = True)
    assert out.shape[-2] == 6
    (call,) = seen
    # Only the priority order changes: cuDNN ahead of mem-efficient, the enabled set untouched.
    assert call["cudnn"] and call["flash"] and call["efficient"]
    order = call["order"]
    SDPBackend = torch.nn.attention.SDPBackend
    assert order.index(int(SDPBackend.CUDNN_ATTENTION)) < order.index(
        int(SDPBackend.EFFICIENT_ATTENTION)
    )
    assert call["q_len"] % ad._CUDNN_LENGTH_BUCKET == 0
    assert torch.backends.cuda.flash_sdp_enabled()


def test_aligned_static_length_is_not_padded(monkeypatch):
    seen = _record(monkeypatch)
    n = ad._CUDNN_LENGTH_BUCKET
    q, k, v = _qkv(q_len = n)
    out = ad._training_sdpa(q, k, v, is_causal = True)
    assert out.shape[-2] == n and seen[0]["q_len"] == n and seen[0]["cudnn"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"is_causal": False},
        {"is_causal": True, "dropout_p": 0.1},
        {"attn_mask": torch.ones(1, 1, 6, 6, dtype = torch.bool)},
    ],
)
def test_other_calls_unchanged(monkeypatch, kwargs):
    seen = _record(monkeypatch)
    q, k, v = _qkv(q_len = 6)
    ad._training_sdpa(q, k, v, **kwargs)
    assert seen[0]["q_len"] == 6 and seen[0]["flash"]


def test_fp32_and_failed_probe_and_other_devices_unchanged(monkeypatch):
    seen = _record(monkeypatch, probe = False)
    ad._training_sdpa(*_qkv(), is_causal = True)
    seen2 = _record(monkeypatch, devices = frozenset({3}))
    ad._training_sdpa(*_qkv(), is_causal = True)
    seen3 = _record(monkeypatch)
    ad._training_sdpa(*_qkv(dtype = torch.float32), is_causal = True)
    for s in (seen, seen2, seen3):
        assert s[0]["q_len"] == 6 and s[0]["flash"]


def test_device_set_gates(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ad, "_visible_capabilities", lambda: ((12, 0), (7, 5), (8, 9), (10, 0)))
    monkeypatch.setattr(ad, "_NO_CUDNN_TRAINING", frozenset({3}))
    monkeypatch.setattr(ad, "_sdpa_kernel_takes_priority", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("UNSLOTH_SDPA_NO_FLASH_CUDNN", raising = False)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    assert ad._no_flash_cudnn_training_devices() == frozenset({0, 2})
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    assert ad._no_flash_cudnn_training_devices() == frozenset()
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    monkeypatch.setenv("UNSLOTH_SDPA_NO_FLASH_CUDNN", "0")
    assert ad._no_flash_cudnn_training_devices() == frozenset()
    monkeypatch.delenv("UNSLOTH_SDPA_NO_FLASH_CUDNN")
    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert ad._no_flash_cudnn_training_devices() == frozenset()


@pytest.mark.skipif(not has_real_cuda(), reason = "the probe runs a real cuDNN forward and backward")
def test_probe_on_gpu():
    dev = str(torch.device("cuda", torch.cuda.current_device()))
    ok = ad._no_flash_cudnn_ok_eager(dev, torch.bfloat16, 128, 8, 2, True)
    assert isinstance(ok, bool)


def test_packed_segment_calls_keep_their_kernel(monkeypatch):
    seen = _record(monkeypatch)
    q, k, v = _qkv(q_len = 6)
    lengths = (2, 4)
    out = ad._sdpa_packed_segments(
        q,
        k,
        v,
        lengths,
        n_groups = 2,
        is_causal = True,
        sliding_window = None,
        sdpa_kwargs = {},
        training = True,
    )
    assert out is not None and len(seen) == 2
    assert all(s["flash"] and s["q_len"] in lengths for s in seen)


@pytest.mark.parametrize(
    "backends",
    [
        [torch.nn.attention.SDPBackend.MATH],
        [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION, torch.nn.attention.SDPBackend.MATH],
    ],
)
def test_caller_policy_without_cudnn_is_kept(monkeypatch, backends):
    seen = _record(monkeypatch)
    with torch.nn.attention.sdpa_kernel(backends):
        ad._training_sdpa(*_qkv(), is_causal = True)
    assert seen[0]["q_len"] == 6 and not seen[0]["cudnn"]


def test_caller_disabled_fallback_stays_disabled(monkeypatch):
    seen = _record(monkeypatch)
    SDPBackend = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]):
        ad._training_sdpa(*_qkv(), is_causal = True)
    assert seen[0]["cudnn"] and seen[0]["efficient"] is False


def test_priority_order_is_restored_exactly(monkeypatch):
    if not hasattr(torch._C, "_get_sdp_priority_order"):
        pytest.skip("this torch has no SDPA priority order to restore")
    seen = _record(monkeypatch)
    before = list(torch._C._get_sdp_priority_order())
    torch.backends.cuda.enable_flash_sdp(False)
    try:
        ad._training_sdpa(*_qkv(), is_causal = True)
    finally:
        torch.backends.cuda.enable_flash_sdp(True)
    assert seen[0]["cudnn"]
    assert list(torch._C._get_sdp_priority_order()) == before


def test_small_calls_keep_their_kernel(monkeypatch):
    # Below the work threshold cuDNN's per-call cost loses to mem-efficient.
    seen = _record(monkeypatch)
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_MIN_WORK", 1 << 25)
    ad._training_sdpa(*_qkv(q_len = 6), is_causal = True)
    assert seen[0]["q_len"] == 6 and seen[0]["flash"]


def test_probe_restores_priority_order(monkeypatch):
    # On CPU the probe stops at the backend check; on CUDA it runs the real forward and backward.
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_OK", {})
    torch.backends.cuda.enable_flash_sdp(False)
    try:
        before = list(torch._C._get_sdp_priority_order())
        dev = (
            str(torch.device("cuda", torch.cuda.current_device()))
            if torch.cuda.is_available()
            else "cpu"
        )
        ad._no_flash_cudnn_ok_eager(dev, torch.bfloat16, 128, 8, 2, True)
        assert list(torch._C._get_sdp_priority_order()) == before
    finally:
        torch.backends.cuda.enable_flash_sdp(True)
