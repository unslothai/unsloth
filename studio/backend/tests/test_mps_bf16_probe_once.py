# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The MPS bfloat16 probe runs one Metal op per process, never one per status poll: concurrent MPS ops from two threads
crash the process (issue #22537, pytorch/pytorch#197805)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from core.inference import diffusion_device as dd


class _FakeMpsTorch:
    bfloat16 = "bf16"
    float32 = "fp32"
    backends = SimpleNamespace(mps = SimpleNamespace(is_available = lambda: True))
    mps = SimpleNamespace()

    def __init__(
        self,
        *,
        raises = False,
        finite = True,
    ):
        self.raises = raises
        self.finite = finite
        self.ones_calls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self._guard = threading.Lock()

    def ones(self, n, *, dtype, device):
        assert device == "mps"
        with self._guard:
            self.ones_calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(0.05)
            if self.raises:
                self.raises -= 1
                raise RuntimeError("MPS does not support bfloat16 before macOS 14")
            return _Tensor()
        finally:
            with self._guard:
                self.in_flight -= 1

    def isfinite(self, _):
        return SimpleNamespace(all = lambda: SimpleNamespace(item = lambda: self.finite))


class _Tensor:
    def __add__(self, other):
        return self

    def float(self):
        return self


@pytest.fixture(autouse = True)
def _fresh_probe(monkeypatch):
    monkeypatch.setattr(dd, "_mps_bf16_probe", None, raising = False)


def _hammer(call, n = 8):
    barrier = threading.Barrier(n)
    results = []

    def worker():
        barrier.wait()
        results.append(call())

    threads = [threading.Thread(target = worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def test_concurrent_status_resolves_run_one_probe(monkeypatch):
    """The reported path: status polls on worker threads each resolve the MPS target."""
    monkeypatch.delenv(dd.MPS_HIGH_WATERMARK_ENV, raising = False)
    fake = _FakeMpsTorch()
    targets = _hammer(lambda: dd._mps_or_cpu_target(fake))
    assert [(t.device, t.dtype) for t in targets] == [("mps", "bf16")] * 8
    assert fake.ones_calls == 1
    assert fake.max_in_flight == 1
    assert dd._mps_supports_bfloat16(fake) is True
    assert fake.ones_calls == 1


def test_unsupported_answer_is_kept_without_reprobing():
    fake = _FakeMpsTorch(finite = False)
    assert _hammer(lambda: dd._mps_supports_bfloat16(fake)) == [False] * 8
    assert dd._mps_supports_bfloat16(fake) is False
    assert fake.ones_calls == 1


def test_failed_probe_is_retried_on_next_call():
    fake = _FakeMpsTorch(raises = 1)
    assert dd._mps_supports_bfloat16(fake) is False
    assert fake.max_in_flight == 1
    assert dd._mps_supports_bfloat16(fake) is True
    assert dd._mps_supports_bfloat16(fake) is True
    assert fake.ones_calls == 2


def test_repeated_exceptions_do_not_poison_the_probe():
    fake = _FakeMpsTorch(raises = 2)
    assert dd._mps_supports_bfloat16(fake) is False
    assert dd._mps_supports_bfloat16(fake) is False
    assert dd._mps_supports_bfloat16(fake) is True
    assert dd._mps_supports_bfloat16(fake) is True
    assert fake.ones_calls == 3
