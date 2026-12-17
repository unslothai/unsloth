# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The cast cache write never copies an MPS tensor while a render encodes.

A load from fp32 shards (Z-Image-Turbo's transformer) writes its bf16 cast cache on a background thread after publish,
beside the first renders. On CUDA the copies run on a side stream. On MPS every thread shares one Metal command queue,
so a ``tensor.to("cpu")`` encoded from the write thread while the request thread encodes the render aborted the server
(``_status < MTLCommandBufferStatusCommitted`` / ``A command encoder is already encoding to this command buffer``).
CPU only: a fake MPS queue that counts two threads encoding at once, and threads for the render and the write."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_cast_cache as CC  # noqa: E402


class _MetalQueue:
    """One command queue shared by every thread; ``overlaps`` counts encodes that met another thread's."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active: set = set()
        self.overlaps = 0

    @contextlib.contextmanager
    def encode(self, seconds: float = 0.0):
        me = threading.get_ident()
        with self._lock:
            if self.active - {me}:
                self.overlaps += 1
            self.active.add(me)
        try:
            time.sleep(seconds)
            yield
        finally:
            with self._lock:
                self.active.discard(me)


class _MpsTensor:
    def __init__(self, queue: _MetalQueue, log: list) -> None:
        self.device = torch.device("mps")
        self.queue = queue
        self.log = log

    def to(
        self,
        where,
        non_blocking = False,
    ):
        with self.queue.encode(0.005):
            self.log.append(time.monotonic())
        return torch.zeros(1)


class _CudaTensor:
    def __init__(self) -> None:
        self.device = torch.device("cuda", 0)

    def to(
        self,
        where,
        non_blocking = False,
    ):
        return torch.zeros(1)


def _reader(monkeypatch, tensors: dict, **kwargs):
    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: tensors[name])
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    reader = CC._Reader(object(), lambda: None, **kwargs)
    monkeypatch.setattr(reader, "_kept_copy", lambda ref, name: None)
    return reader


class _Render:
    """The request thread: holds the generation lock and keeps an encoder open until ``finish``."""

    def __init__(self, lock: threading.Lock, queue: _MetalQueue) -> None:
        self.lock = lock
        self.queue = queue
        self.started = threading.Event()
        self.finish = threading.Event()
        self.ended_at = None
        self.thread = threading.Thread(target = self._run, daemon = True)

    def _run(self) -> None:
        with self.lock:
            with self.queue.encode():
                self.started.set()
                self.finish.wait(5.0)
            self.ended_at = time.monotonic()

    def __enter__(self):
        self.thread.start()
        assert self.started.wait(5.0)
        return self

    def __exit__(self, *exc):
        self.finish.set()
        self.thread.join(5.0)


def _read_in_thread(reader, name: str) -> tuple[threading.Thread, list]:
    out: list = []

    def run() -> None:
        try:
            out.append(reader.tensor(name))
        except Exception as exc:  # noqa: BLE001
            out.append(exc)

    thread = threading.Thread(target = run, daemon = True)
    thread.start()
    return thread, out


def _image_backend_turn(
    lock,
    wait = None,
    give_up = None,
):
    """What the image backend hands the write (``render_turn`` over its generation lock); None before the fix."""
    make = getattr(CC, "render_turn", None)
    return None if make is None else make(lock, wait = wait, give_up = give_up)


def test_control_unserialised_read_meets_the_render(monkeypatch):
    # The model reproduces the defect: a read with no turn encodes while the render's encoder is open.
    queue, log = _MetalQueue(), []
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)})
    with _Render(threading.Lock(), queue):
        thread, out = _read_in_thread(reader, "w")
        thread.join(5.0)
    assert out and not isinstance(out[0], Exception)
    assert queue.overlaps == 1


def test_mps_read_waits_for_the_render(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    turn = _image_backend_turn(lock)
    reader = _reader(
        monkeypatch, {"w": _MpsTensor(queue, log)}, **({"device_turn": turn} if turn else {})
    )
    with _Render(lock, queue) as render:
        thread, out = _read_in_thread(reader, "w")
        time.sleep(0.2)
    thread.join(5.0)
    assert out and not isinstance(out[0], Exception), out
    assert queue.overlaps == 0, "the cast cache write encoded an MPS copy while the render encoded"
    assert log and render.ended_at is not None and log[0] >= render.ended_at
    assert not lock.locked()


def test_mps_read_yields_to_a_queued_request(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    queued = threading.Event()
    queued.set()
    turn = CC.render_turn(lock, wait = queued.is_set)
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)}, device_turn = turn)
    thread, out = _read_in_thread(reader, "w")
    time.sleep(0.2)
    # the lock is free, but a request waits for its slot: the write does not take the device first
    assert not out and not log
    queued.clear()
    thread.join(5.0)
    assert out and not isinstance(out[0], Exception)
    assert not lock.locked()


def test_mps_read_gives_up_on_a_teardown_holding_the_lock(monkeypatch):
    # An unload holds the generation lock while it waits (up to 10 min) for background writes: the read must stop.
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    teardown = threading.Event()
    turn = CC.render_turn(lock, give_up = teardown.is_set)
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)}, device_turn = turn)
    lock.acquire()
    try:
        thread, out = _read_in_thread(reader, "w")
        time.sleep(0.1)
        assert not out
        teardown.set()
        thread.join(2.0)
        assert not thread.is_alive()
        assert out and isinstance(out[0], RuntimeError)
        assert not log
    finally:
        lock.release()


def test_mps_read_stops_on_cancel_while_waiting(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    cancelled = threading.Event()

    def check() -> None:
        if cancelled.is_set():
            raise RuntimeError("cast cache write cancelled")

    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: _MpsTensor(queue, log))
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    reader = CC._Reader(object(), check, device_turn = CC.render_turn(lock))
    monkeypatch.setattr(reader, "_kept_copy", lambda ref, name: None)
    lock.acquire()
    try:
        thread, out = _read_in_thread(reader, "w")
        cancelled.set()
        thread.join(2.0)
        assert out and isinstance(out[0], RuntimeError) and not log
    finally:
        lock.release()


def test_cpu_and_cuda_reads_never_take_the_turn(monkeypatch):
    def refuse(check):
        raise AssertionError("the MPS turn ran for a non-MPS tensor")

    monkeypatch.setattr(torch.cuda, "Stream", lambda device = None: types_stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    cpu = torch.ones(2)
    reader = _reader(monkeypatch, {"c": cpu, "g": _CudaTensor()}, device_turn = refuse)
    assert reader.tensor("c").data_ptr() == cpu.data_ptr()
    assert reader.tensor("g").device.type == "cpu"


def types_stream():
    class _Stream:
        def synchronize(self):
            pass

    return _Stream()


def test_cast_writes_hand_the_turn_to_the_reader(monkeypatch):
    seen: list = []

    def fake_save(
        cand,
        module,
        *,
        logger = None,
        check = None,
        device_turn = None,
    ):
        seen.append(device_turn)
        return None

    class _Cand:
        key = "k"
        component = "transformer"

    class _Pipe:
        transformer = object()

    monkeypatch.setattr(CC, "save", fake_save)
    sentinel = object()
    pipe = _Pipe()
    writes = CC.CastWrites(pipe, [_Cand()], None, sentinel)
    assert writes.start()
    assert writes.wait(5.0)
    assert seen == [sentinel]


def test_image_backend_passes_a_render_turn():
    import inspect

    from core.inference import diffusion

    src = inspect.getsource(diffusion)
    call = src[src.index("pending_cast_write = defer_writes(") :][:600]
    assert "device_turn = render_turn(" in call
    assert "self._generate_lock" in call
