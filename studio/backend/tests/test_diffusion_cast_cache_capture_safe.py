# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The background cast cache write never synchronizes the device while another thread records a CUDA graph.

The write starts right after the load, so it runs beside the first render, which records the denoiser's graph. Its
reader synchronized the tensor's device before each host copy; a device-wide sync while a stream on that device is
capturing fails ("operation not permitted when stream is capturing") and invalidates the capture, so the render lost
its graph ("capture failed ... this load runs eager"; bf16 Z-Image on an RTX 5090, twice in a row). The side-stream
copy itself is safe beside a capture; only the device sync must wait it out, as the native cache writer's does. CPU only: a fake device tensor and a fake capture depth."""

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
    """While the reader syncs, captures are held off (its sync is counted as outside work)."""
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
