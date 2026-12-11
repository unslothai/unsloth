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


def test_globally_disabled_backend_after_priority_scope_keeps_callers_order(route):
    # sdpa_kernel(set_priority = True) exits with globally disabled backends moved last. That order is
    # also what an explicit set_priority list in torch's stock order leaves, so the caller's order wins.
    seen, probes = route
    start = _state()
    torch.backends.cuda.enable_flash_sdp(False)
    try:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority = True):
            pass
        before = _state()
        assert before[-1] != start[-1]
        ad._training_sdpa(*_qkv(), is_causal = True)
        assert probes == [] and seen == [before]
        assert _state() == before
    finally:
        torch.backends.cuda.enable_flash_sdp(start[0])
        torch._C._set_sdp_priority_order(list(start[-1]))


def test_explicit_priority_in_stock_order_wins(route):
    seen, probes = route
    with sdpa_kernel(
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION],
        set_priority = True,
    ):
        before = _state()
        ad._training_sdpa(*_qkv(), is_causal = True)
        assert _state() == before
    assert probes == [] and seen == [before]


def test_default_order_is_torchs_not_the_import_time_one():
    # Imported inside a caller's explicit scope: that order must not become "the default".
    import importlib.util
    import sys

    stock = _state()[-1]
    name = "unsloth.utils._attention_dispatch_import_in_scope"
    spec = importlib.util.spec_from_file_location(name, ad.__file__)
    fresh = importlib.util.module_from_spec(spec)
    sys.modules[name] = fresh
    try:
        with sdpa_kernel(
            [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
            set_priority = True,
        ):
            spec.loader.exec_module(fresh)
            inside = fresh._cudnn_first_orders()
        assert fresh._DEFAULT_SDP_ORDER == stock
        assert inside is None
        assert fresh._cudnn_first_orders() is not None
    finally:
        sys.modules.pop(name, None)
        torch._C._set_sdp_priority_order(list(stock))


def test_default_order_on_torch_before_2_9():
    # torch 2.6 to 2.8 fill a 5-slot order with 4 backends, so their stock order is [1, 2, 0, 3, 0].
    import importlib.util
    import sys

    stock = _state()[-1]
    legacy = [
        int(SDPBackend.FLASH_ATTENTION),
        int(SDPBackend.EFFICIENT_ATTENTION),
        int(SDPBackend.MATH),
        int(SDPBackend.CUDNN_ATTENTION),
        int(SDPBackend.MATH),
    ]
    name = "unsloth.utils._attention_dispatch_legacy_order"
    spec = importlib.util.spec_from_file_location(name, ad.__file__)
    fresh = importlib.util.module_from_spec(spec)
    sys.modules[name] = fresh
    try:
        torch._C._set_sdp_priority_order(legacy)
        spec.loader.exec_module(fresh)
        assert fresh._DEFAULT_SDP_ORDER == tuple(legacy)
        orders = fresh._cudnn_first_orders()
        assert orders is not None and orders[0] == legacy
        assert orders[1].index(int(SDPBackend.CUDNN_ATTENTION)) < orders[1].index(
            int(SDPBackend.EFFICIENT_ATTENTION)
        )
    finally:
        sys.modules.pop(name, None)
        torch._C._set_sdp_priority_order(list(stock))


def test_cudnn_oom_is_not_remembered_and_retry_excludes_cudnn(monkeypatch, route):
    seen, _ = route
    oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    calls, fail = [], [oom("CUDA out of memory. Tried to allocate 2.00 GiB")]

    def oom_sdpa(q, k, v, **kwargs):
        calls.append(_state())
        if fail and _cudnn_first(calls[-1][-1]):
            raise fail.pop()
        return torch.zeros_like(q)

    monkeypatch.setattr(F, "scaled_dot_product_attention", oom_sdpa)
    before = _state()
    ad._training_sdpa(*_qkv(q_len = 300), is_causal = True)
    # The retry runs without cuDNN, then the caller's flags come back.
    assert len(calls) == 2 and calls[1][3] is False and calls[1][:3] == before[:3]
    assert _state() == before and not ad._NO_FLASH_CUDNN_FAILED
    ad._training_sdpa(*_qkv(q_len = 300), is_causal = True)
    assert len(calls) == 3 and _cudnn_first(calls[2][-1])


def test_cudnn_only_caller_keeps_cudnn_on_retry():
    sdpa_calls = []

    def fake(*args, **kwargs):
        sdpa_calls.append(_state())

    orig = ad.scaled_dot_product_attention
    ad.scaled_dot_product_attention = fake
    try:
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            inside = _state()
            ad._cudnn_free_retry()
    finally:
        ad.scaled_dot_product_attention = orig
    assert sdpa_calls == [inside]


def test_compiled_gate_does_not_bake_policy_and_settles_probe(monkeypatch, route):
    # Traced, the policy is read by the graph node at run time; the probe must give a final answer.
    seen, probes = route
    asked = []

    def probe(*args):
        asked.append(args)
        return True

    monkeypatch.setattr(ad, "_no_flash_cudnn_ok", probe)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with sdpa_kernel([SDPBackend.MATH]):
        assert ad._no_flash_cudnn_applies(*_qkv(), is_causal = True)
    assert len(asked) == 1 and asked[0][-1] is True


def test_probe_settles_through_transient_ooms(monkeypatch):
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_OK", {})
    monkeypatch.setattr(ad, "_NO_FLASH_CUDNN_OOMS", {})
    key = ("cpu", torch.bfloat16, 8, 2, 2, False)
    attempts = []

    def eager(*k):
        # First attempt: a transient out-of-memory decline, nothing cached.
        attempts.append(k)
        if len(attempts) == 1:
            return False
        ad._NO_FLASH_CUDNN_OK[tuple(k)] = True
        return True

    monkeypatch.setattr(ad, "_no_flash_cudnn_ok_eager", eager)
    assert ad._no_flash_cudnn_ok_settled(*key, True) is True and len(attempts) == 2
    attempts.clear()
    ad._NO_FLASH_CUDNN_OK.clear()
    assert ad._no_flash_cudnn_ok_settled(*key, False) is False and len(attempts) == 1


def test_compiled_node_declining_policy_is_not_padded(monkeypatch):
    seen = []

    @torch._dynamo.allow_in_graph
    def recording_sdpa(q, k, v, **kwargs):
        seen.append(q.shape[-2])
        return _REAL_SDPA(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording_sdpa)
    monkeypatch.setattr(ad, "_NO_CUDNN_TRAINING", frozenset())
    monkeypatch.setattr(
        ad, "_no_flash_cudnn_applies", lambda Q, *a, is_causal = False, **k: is_causal
    )
    torch._dynamo.reset()
    fn = torch.compile(
        lambda q, k, v: ad._training_sdpa(q, k, v, is_causal = True),
        backend = "eager",
        fullgraph = True,
    )
    qkv = _qkv(q_len = 129, cuda_looking = False, dtype = torch.float32)
    try:
        fn(*qkv)
        assert seen[-1] % 128 == 0
        with sdpa_kernel([SDPBackend.MATH]):
            torch.testing.assert_close(fn(*qkv), _REAL_SDPA(*qkv, is_causal = True))
        assert seen[-1] == 129
    finally:
        torch._dynamo.reset()


def test_compiled_node_declining_policy_keeps_cudnn_length_buckets(monkeypatch):
    # A cuDNN-only caller declines cuDNN-first, but its pick is still cuDNN: the buckets stay.
    bucketed, plain = [], []
    monkeypatch.setattr(ad, "_cudnn_length_bucket_applies", lambda *a, **k: True)
    monkeypatch.setattr(ad, "_cudnn_length_bucketed_sdpa", lambda *a, **k: bucketed.append(1))
    monkeypatch.setattr(ad, "scaled_dot_product_attention", lambda *a, **k: plain.append(1))
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        assert ad._cudnn_first_orders() is None
        ad._cudnn_first_graph_node(*_qkv(q_len = 129), is_causal = True)
    assert bucketed == [1] and plain == []
