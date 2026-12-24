# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The background cast cache write must not sync the device while another thread records a CUDA graph: a device
sync during a capture invalidates it (the first render ran eager, the cache was never written). CPU only."""

from __future__ import annotations

import threading
import time

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_cast_cache as CC  # noqa: E402
from core.inference import diffusion_cuda_graph as CG  # noqa: E402


class _Stream:
    def __init__(self, device = None):
        self.device = device

    def synchronize(self):
        pass


class _DeviceTensor:
    device = torch.device("cuda", 0)

    def to(
        self,
        where,
        non_blocking = False,
    ):
        return torch.zeros(1)


@pytest.fixture
def reader(monkeypatch):
    import contextlib

    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: _DeviceTensor())
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    r = CC._Reader(object(), lambda: None)
    monkeypatch.setattr(r, "_kept_copy", lambda ref, name: None)
    return r


def _set_depth(value: int) -> None:
    with CG._CAPTURE_IDLE:
        CG._CAPTURE_DEPTH = value
        CG._CAPTURE_IDLE.notify_all()


def test_device_sync_waits_for_another_threads_capture(reader, monkeypatch):
    syncs: list = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device = None: syncs.append(CG._CAPTURE_DEPTH)
    )
    out: dict = {}
    _set_depth(1)  # another thread is recording
    try:
        worker = threading.Thread(
            target = lambda: out.setdefault("t", reader.tensor("w")), daemon = True
        )
        worker.start()
        time.sleep(0.3)
        assert syncs == [], "the reader synchronized the device under another thread's capture"
        assert "t" not in out
    finally:
        _set_depth(0)
    worker.join(5)
    assert not worker.is_alive()
    assert syncs == [0]
    assert out["t"].device.type == "cpu"


def test_capture_waits_for_the_readers_sync(reader, monkeypatch):
    seen: list = []

    def sync(device = None):
        with CG._CAPTURE_IDLE:
            seen.append(CG._OUTSIDE_JOBS)

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    before = CG._OUTSIDE_JOBS
    assert reader.tensor("w").device.type == "cpu"
    assert seen == [before + 1]
    assert CG._OUTSIDE_JOBS == before


def test_host_tensors_never_sync(monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device = None: pytest.fail("synced for a host tensor")
    )
    host = torch.ones(3)
    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: host)
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    r = CC._Reader(object(), lambda: None)
    assert r.tensor("w").data_ptr() == host.data_ptr()
