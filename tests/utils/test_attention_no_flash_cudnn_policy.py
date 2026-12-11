# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The no-flash cuDNN route reads the caller's SDPA policy before probing, never writes the caller's
enabled backends (eager or compiled), and falls back to the caller's order when cuDNN raises."""

import pytest
import torch
import torch.nn.functional as F

ad = pytest.importorskip("unsloth.utils.attention_dispatch")

if ad._CUDNN_FIRST_BACKENDS is None or not hasattr(torch._C, "_get_sdp_priority_order"):
    pytest.skip(
        reason = "this torch has no cuDNN SDPA backend or SDPA priority order API",
        allow_module_level = True,
    )

SDPBackend = torch.nn.attention.SDPBackend
sdpa_kernel = torch.nn.attention.sdpa_kernel
CUDNN = int(SDPBackend.CUDNN_ATTENTION)
EFFICIENT = int(SDPBackend.EFFICIENT_ATTENTION)
_REAL_SDPA = F.scaled_dot_product_attention


class _CudaLooking(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _qkv(
    q_len = 6,
    cuda_looking = True,
    dtype = torch.bfloat16,
):
    qkv = [torch.randn(1, 2, q_len, 8, dtype = dtype) for _ in range(3)]
    return [x.as_subclass(_CudaLooking) for x in qkv] if cuda_looking else qkv


def _state():
    cuda = torch.backends.cuda
    return (
        cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
        tuple(torch._C._get_sdp_priority_order()),
    )


def _cudnn_first(order):
    return order.index(CUDNN) < order.index(EFFICIENT)


@pytest.fixture
def route(monkeypatch):
    """Eager route on a CUDA-looking CPU tensor; records each SDPA call's policy and each probe."""
    seen, probes = [], []

    def fake_sdpa(q, k, v, **kwargs):
        seen.append(_state())
        return torch.zeros_like(q)

    def fake_probe(*args):
        probes.append(_state())
        return True

    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_TRAINING", frozenset({None}))
    monkeypatch.setattr(ad, "_NO_CUDNN_TRAINING", frozenset())
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_MIN_WORK", 0)
    monkeypatch.setattr(ad, "_no_flash_cudnn_ok", fake_probe)
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_FAILED", set(), raising = False)
    return seen, probes


@pytest.mark.parametrize(
    "backends",
    [
        [SDPBackend.MATH],
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
        [SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
    ],
)
def test_policy_read_before_probe(route, backends):
    seen, probes = route
    with sdpa_kernel(backends):
        before = _state()
        ad._training_sdpa(*_qkv(), is_causal = True)
        after = _state()
    assert probes == []
    assert seen == [before] and after == before


def test_default_policy_runs_cudnn_first_and_restores(route):
    seen, probes = route
    before = _state()
    ad._training_sdpa(*_qkv(), is_causal = True)
    assert len(probes) == 1 and len(seen) == 1
    assert _cudnn_first(seen[0][-1]) and seen[0][:4] == before[:4]
    assert _state() == before


def test_explicit_priority_order_wins(route):
    seen, probes = route
    with sdpa_kernel(
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
        set_priority = True,
    ):
        before = _state()
        ad._training_sdpa(*_qkv(), is_causal = True)
        assert _state() == before
    assert probes == [] and seen == [before]


def test_cudnn_failure_falls_back_and_is_remembered(monkeypatch, route):
    seen, _ = route
    calls = []

    def rejecting_sdpa(q, k, v, **kwargs):
        calls.append(tuple(torch._C._get_sdp_priority_order()))
        if _cudnn_first(calls[-1]):
            raise RuntimeError("cuDNN Frontend error: no valid execution plan")
        return torch.zeros_like(q)

    monkeypatch.setattr(F, "scaled_dot_product_attention", rejecting_sdpa)
    before = _state()
    out = ad._training_sdpa(*_qkv(q_len = 300), is_causal = True)
    assert out.shape[-2] == 300
    assert len(calls) == 2 and not _cudnn_first(calls[1]) and _state() == before
    # Same shape class: straight to the caller's order. Another class still tries cuDNN first.
    ad._training_sdpa(*_qkv(q_len = 290), is_causal = True)
    assert len(calls) == 3 and not _cudnn_first(calls[2])
    ad._training_sdpa(*_qkv(q_len = 600), is_causal = True)
    assert len(calls) == 5 and _cudnn_first(calls[3])


def test_failure_in_both_orders_still_raises(monkeypatch, route):
    def broken_sdpa(q, k, v, **kwargs):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(F, "scaled_dot_product_attention", broken_sdpa)
    before = _state()
    with pytest.raises(RuntimeError, match = "shape mismatch"):
        ad._training_sdpa(*_qkv(), is_causal = True)
    assert _state() == before


def test_probe_oom_is_retried(monkeypatch):
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_OK", {})
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_OOMS", {}, raising = False)
    key = ("cpu", torch.bfloat16, 8, 2, 2, False)
    oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    real_randn = torch.randn
    attempts = []

    def randn(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise oom("injected")
        return real_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", randn)
    assert ad._no_flash_cudnn_ok_eager(*key) is False
    assert key not in ad._NO_FLASH_CUDNN_OK
    ad._no_flash_cudnn_ok_eager(*key)
    assert len(attempts) > 1


# Compiled: Dynamo graphs replay; the caller's policy at run time must still decide.


def _compiled_recorder(monkeypatch):
    seen = []

    @torch._dynamo.allow_in_graph
    def recording_sdpa(q, k, v, **kwargs):
        seen.append(_state())
        return _REAL_SDPA(q, k, v, **kwargs)

    def eligible(
        Q,
        K,
        V,
        attn_mask = None,
        dropout_p = 0.0,
        is_causal = False,
        **kwargs,
    ):
        return is_causal and Q.shape[-2] >= 128

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording_sdpa)
    monkeypatch.setattr(ad, "_NO_CUDNN_TRAINING", frozenset())
    monkeypatch.setattr(ad, "_no_flash_cudnn_applies", eligible)
    return seen


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled_replay_keeps_caller_policy(monkeypatch, backend):
    seen = _compiled_recorder(monkeypatch)
    torch._dynamo.reset()
    fn = torch.compile(
        lambda q, k, v: ad._training_sdpa(q, k, v, is_causal = True),
        backend = backend,
        fullgraph = True,
    )
    qkv = _qkv(q_len = 200, cuda_looking = False, dtype = torch.float32)
    expected = _REAL_SDPA(*qkv, is_causal = True)
    try:
        before = _state()
        torch.testing.assert_close(fn(*qkv), expected)
        assert _state() == before
        if backend == "eager":
            assert _cudnn_first(seen[-1][-1]) and seen[-1][:4] == before[:4]
        for backends in ([SDPBackend.MATH], [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            with sdpa_kernel(backends):
                inside = _state()
                n = len(seen)
                torch.testing.assert_close(fn(*qkv), expected)
                assert _state() == inside
                if backend == "eager":
                    assert seen[n:] == [inside]
        assert _state() == before
    finally:
        torch._dynamo.reset()


def test_failed_trace_restores_order(monkeypatch):
    _compiled_recorder(monkeypatch)

    @torch._dynamo.allow_in_graph
    def failing_sdpa(q, k, v, **kwargs):
        raise RuntimeError("trace-time failure")

    monkeypatch.setattr(F, "scaled_dot_product_attention", failing_sdpa)
    torch._dynamo.reset()
    fn = torch.compile(
        lambda q, k, v: ad._training_sdpa(q, k, v, is_causal = True),
        backend = "eager",
        fullgraph = True,
    )
    before = _state()
    try:
        with pytest.raises(Exception, match = "trace-time failure"):
            fn(*_qkv(q_len = 256, cuda_looking = False, dtype = torch.float32))
        assert _state() == before
    finally:
        torch._C._set_sdp_priority_order(list(before[-1]))
        torch._dynamo.reset()


def test_globally_disabled_backend_keeps_route_after_priority_scope(route):
    # sdpa_kernel(set_priority = True) exits with globally disabled backends moved last.
    seen, probes = route
    start = _state()
    torch.backends.cuda.enable_flash_sdp(False)
    try:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority = True):
            pass
        before = _state()
        assert before[-1] != start[-1]
        ad._training_sdpa(*_qkv(), is_causal = True)
        assert len(probes) == 1 and _cudnn_first(seen[0][-1]) and seen[0][:4] == before[:4]
        assert _state() == before
    finally:
        torch.backends.cuda.enable_flash_sdp(start[0])
        torch._C._set_sdp_priority_order(list(start[-1]))
