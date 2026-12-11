# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import threading
import time

import pytest

torch = pytest.importorskip("torch")


class _Clock:
    """Stands in for the backoff clock and timer so the tests do not depend on how long a forward takes."""

    def __init__(self):
        self.now = 1000.0
        self.timers = []

    def monotonic(self):
        return self.now

    def timer(self, delay, fn):
        clock = self

        class _Timer:
            daemon = False

            def start(self):
                clock.timers.append((delay, fn))

        return _Timer()

    def elapse(self):
        """Let the newest backoff run out and fire its timer."""
        delay, fn = self.timers[-1]
        self.now += delay
        fn()


def _setup(
    monkeypatch,
    loader,
    offline = False,
    private = False,
):
    from unsloth.kernels import fp8

    if getattr(fp8, "FP8GroupedLinear", None) is None:
        pytest.skip("this transformers has no FP8GroupedLinear")
    import transformers.integrations.finegrained_fp8 as ff8
    import transformers.integrations.hub_kernels as hk

    if not hasattr(ff8, "lazy_load_kernel"):
        pytest.skip("this transformers loads no Hub kernel for grouped fp8")
    monkeypatch.setattr(hk, "is_kernels_available", lambda: True)
    reached = []
    if private:
        # The 5.9 / 5.10.x layout: no public wrapper, the grouped forward calls the private loader.
        monkeypatch.delattr(ff8, "load_finegrained_fp8_kernel", raising = False)
        monkeypatch.setattr(ff8, "_load_finegrained_fp8_kernel", loader, raising = False)

        def _upstream(layer, x):
            ff8._load_finegrained_fp8_kernel()
            reached.append(1)
            return x * 2

    else:
        monkeypatch.setattr(ff8, "load_finegrained_fp8_kernel", loader, raising = False)

        def _upstream(layer, x):
            reached.append(1)
            return x * 2

    monkeypatch.setattr(fp8, "_fp8_grouped_forward_orig", _upstream)
    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *a, **k: False)
    monkeypatch.setattr(fp8, "_fp8_hub_offline", lambda: offline, raising = False)
    monkeypatch.setattr(fp8, "_FP8_GROUPED_EVAL_KERNEL_OK", None, raising = False)
    monkeypatch.setattr(fp8, "_FP8_GROUPED_EVAL_KERNEL_FAILURES", 0, raising = False)
    monkeypatch.setattr(fp8, "_FP8_GROUPED_EVAL_KERNEL_RETRY_AT", 0.0, raising = False)
    clock = _Clock()
    monkeypatch.setattr(fp8, "_fp8_monotonic", clock.monotonic, raising = False)
    monkeypatch.setattr(fp8, "_fp8_timer", clock.timer, raising = False)
    torch._dynamo.reset()
    return fp8, reached, clock


def _layer(
    fp8,
    n_groups = 2,
    out_per = 256,
    hidden = 256,
    bs = 128,
):
    torch.manual_seed(0)
    layer = fp8.FP8GroupedLinear(hidden, n_groups * out_per, n_groups, block_size = (bs, bs))
    with torch.no_grad():
        layer.weight.copy_((torch.randn(n_groups * out_per, hidden) * 0.3).to(torch.float8_e4m3fn))
        layer.weight_scale_inv.copy_(torch.rand(n_groups * out_per // bs, hidden // bs) + 0.5)
    layer.eval()
    w = fp8._blockwise_weight_dequant_any_shape(
        layer.weight, layer.weight_scale_inv, [bs, bs], torch.float32
    ).view(n_groups, out_per, hidden)
    return layer, w


def _flaky(failures, exc = ConnectionResetError):
    calls = []

    def loader():
        calls.append(1)
        if len(calls) <= failures:
            raise exc("Connection reset by peer")
        return object()

    return loader, calls


def _dequant(x, w):
    return torch.einsum("bgi,goi->bgo", x, w)


@pytest.mark.parametrize("compiled", [False, True])
def test_transient_load_failure_retries_after_backoff(monkeypatch, compiled):
    loader, calls = _flaky(1)
    fp8, reached, clock = _setup(monkeypatch, loader)
    layer, w = _layer(fp8)
    x = torch.randn(3, 2, 256)
    fwd = (
        torch.compile(lambda t: fp8._fp8_grouped_forward(layer, t), backend = "eager", fullgraph = True)
        if compiled
        else (lambda t: fp8._fp8_grouped_forward(layer, t))
    )
    with torch.no_grad():
        out = fwd(x)
        torch.testing.assert_close(out, _dequant(x, w), rtol = 1e-4, atol = 1e-4)
        assert not reached
        # Still backing off: no second Hub attempt.
        fwd(x)
        assert len(calls) == 1
        assert clock.timers, "a transient Hub failure scheduled no retry"
        clock.elapse()
        out = fwd(x)
    assert len(calls) == 2, f"expected one retry after the backoff, got {len(calls)} load attempts"
    assert reached, "a transient Hub failure kept grouped eval on the dequant path for good"
    torch.testing.assert_close(out, x * 2)


def test_transient_failures_stop_after_max_attempts(monkeypatch):
    loader, calls = _flaky(10**9, TimeoutError)
    fp8, reached, clock = _setup(monkeypatch, loader)
    layer, _ = _layer(fp8)
    x = torch.randn(3, 2, 256)
    for _ in range(fp8._FP8_GROUPED_EVAL_KERNEL_MAX_FAILURES + 2):
        fp8._fp8_grouped_forward(layer, x)
        if clock.timers:
            clock.elapse()
    delays = [d for d, _ in clock.timers]
    assert delays == sorted(delays) and len(set(delays)) == len(delays), delays
    assert len(calls) == fp8._FP8_GROUPED_EVAL_KERNEL_MAX_FAILURES
    assert fp8._FP8_GROUPED_EVAL_KERNEL_OK is False
    assert not reached


@pytest.mark.parametrize(
    "exc, offline",
    [(ImportError, False), (ValueError, True)],
)
def test_permanent_load_failure_is_not_retried(monkeypatch, exc, offline):
    loader, calls = _flaky(10**9, exc)
    fp8, reached, clock = _setup(monkeypatch, loader, offline = offline)
    layer, w = _layer(fp8)
    x = torch.randn(3, 2, 256)
    for _ in range(3):
        out = fp8._fp8_grouped_forward(layer, x)
        clock.now += 10**6
    torch.testing.assert_close(out, _dequant(x, w), rtol = 1e-4, atol = 1e-4)
    assert len(calls) == 1 and fp8._FP8_GROUPED_EVAL_KERNEL_OK is False and not reached
    assert not clock.timers


@pytest.mark.parametrize("compiled", [False, True])
def test_private_loader_offline_uses_the_dequant_path(monkeypatch, compiled):
    def loader():
        raise ValueError(
            "finegrained-fp8 is not in the local cache and the Hub is in offline mode."
        )

    fp8, reached, clock = _setup(monkeypatch, loader, offline = True, private = True)
    layer, w = _layer(fp8)
    x = torch.randn(3, 2, 256)
    fwd = (
        torch.compile(lambda t: fp8._fp8_grouped_forward(layer, t), backend = "eager", fullgraph = True)
        if compiled
        else (lambda t: fp8._fp8_grouped_forward(layer, t))
    )
    with torch.no_grad():
        out = fwd(x)
    torch.testing.assert_close(out, _dequant(x, w), rtol = 1e-4, atol = 1e-4)
    assert not reached


def test_private_loader_success_keeps_the_upstream_path(monkeypatch):
    fp8, reached, clock = _setup(monkeypatch, lambda: object(), private = True)
    layer, _ = _layer(fp8)
    x = torch.randn(3, 2, 256)
    torch.testing.assert_close(fp8._fp8_grouped_forward(layer, x), x * 2)
    assert reached


def test_concurrent_probe_success_is_not_overwritten(monkeypatch):
    first_started, second_started = threading.Event(), threading.Event()
    calls = []

    def loader():
        calls.append(1)
        if len(calls) == 1:
            first_started.set()
            # Give a racing second caller time to enter the loader too.
            second_started.wait(1.0)
            return object()
        second_started.set()
        time.sleep(0.2)
        raise TimeoutError("read timed out")

    fp8, _, _ = _setup(monkeypatch, loader)
    results = []

    def run():
        results.append(fp8._fp8_grouped_eval_kernel_ready())

    t1 = threading.Thread(target = run)
    t1.start()
    first_started.wait(1.0)
    t2 = threading.Thread(target = run)
    t2.start()
    t1.join()
    t2.join()
    assert (
        fp8._FP8_GROUPED_EVAL_KERNEL_OK is True
    ), "a failed concurrent probe overwrote the loaded kernel"
    assert results == [True, True]


def test_oom_in_the_loader_propagates(monkeypatch):
    oom = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError

    def loader():
        raise oom("CUDA out of memory")

    fp8, reached, clock = _setup(monkeypatch, loader)
    layer, _ = _layer(fp8)
    with pytest.raises(oom):
        fp8._fp8_grouped_forward(layer, torch.randn(3, 2, 256))
    assert fp8._FP8_GROUPED_EVAL_KERNEL_OK is None
    assert not reached
